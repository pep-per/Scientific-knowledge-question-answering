import gc
import json
import re
from pathlib import Path
from typing import Dict, List, Sequence

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from rag_shared import should_skip_search, write_jsonl


def _clean_line(value: str) -> str:
    value = value.strip()
    value = re.sub(r"^[-*\d.\s]+", "", value).strip()
    return value.strip('"').strip("'").strip()


def parse_hyde_qe_output(text: str, qe_count: int) -> Dict:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:text|json)?", "", cleaned).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()

    hyde = ""
    expanded_queries: List[str] = []
    fallback_lines: List[str] = []

    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        hyde_match = re.match(r"^(?:HYDE|HYPOTHETICAL_DOCUMENT)\s*[:|-]\s*(.+)$", line, re.I)
        qe_match = re.match(r"^(?:QE|QUERY|Q)\s*\d+\s*[:.)-]\s*(.+)$", line, re.I)
        num_match = re.match(r"^\d+\s*[:.)-]\s*(.+)$", line)

        if hyde_match:
            hyde = _clean_line(hyde_match.group(1))
        elif qe_match:
            expanded_queries.append(_clean_line(qe_match.group(1)))
        elif num_match:
            expanded_queries.append(_clean_line(num_match.group(1)))
        else:
            fallback_lines.append(_clean_line(line))

    if not hyde and fallback_lines:
        hyde = fallback_lines[0]
        fallback_lines = fallback_lines[1:]
    if len(expanded_queries) < qe_count and fallback_lines:
        expanded_queries.extend(fallback_lines)

    deduped = []
    seen = set()
    for query in expanded_queries:
        normalized = query.replace(" ", "")
        if query and normalized not in seen:
            seen.add(normalized)
            deduped.append(query)

    return {
        "hyde_query": hyde,
        "expanded_queries": deduped[:qe_count],
        "raw_output": text,
    }


def build_hyde_qe_prompt(tokenizer: AutoTokenizer, query: str, qe_count: int) -> str:
    prompt = (
        "검색 후보 확장을 위한 한국어 검색 입력을 만들어라.\n"
        "답변하지 말고 아래 라인 형식만 출력하라.\n"
        "HYDE는 이 질문에 답하는 과학 상식 문서처럼 1~2문장으로 작성한다.\n"
        "QE는 원 query와 다른 표현, 동의어, 한국어/영어 용어, 구어체 표현을 섞어 작성한다.\n"
        "각 QE는 짧은 검색 query여야 하며 서로 중복되면 안 된다.\n\n"
        "출력 형식:\n"
        "HYDE: ...\n"
        + "\n".join(f"QE{i}: ..." for i in range(1, qe_count + 1))
        + f"\n\n원 query: {query}"
    )
    messages = [
        {"role": "system", "content": "너는 한국어 과학 상식 검색 query 확장기다."},
        {"role": "user", "content": prompt},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


class QwenHydeQeGenerator:
    def __init__(
        self,
        model_name: str,
        max_length: int,
        max_new_tokens: int,
        use_flash_attention: bool,
    ) -> None:
        print(f"hyde_qe_model_name = {model_name}")
        print("hyde_qe_backend = transformers")
        self.model_name = model_name
        self.max_length = max_length
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        model_kwargs = {}
        if torch.cuda.is_available():
            model_kwargs["torch_dtype"] = torch.float16
            self.input_device = torch.device("cuda:0")
            if torch.cuda.device_count() > 1:
                model_kwargs["device_map"] = "auto"
        else:
            self.input_device = torch.device("cpu")

        if use_flash_attention:
            model_kwargs["attn_implementation"] = "flash_attention_2"

        self.model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
        if "device_map" not in model_kwargs:
            self.model.to(self.input_device)
        self.model.eval()

    def generate_many(self, queries: Sequence[str], qe_count: int) -> List[Dict]:
        rows = []
        for query in tqdm(queries, desc="HyDE/QE 생성"):
            prompt = build_hyde_qe_prompt(self.tokenizer, query, qe_count)
            encoded = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_length,
            )
            encoded = {key: value.to(self.input_device) for key, value in encoded.items()}

            with torch.no_grad():
                generated = self.model.generate(
                    **encoded,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )

            new_tokens = generated[0, encoded["input_ids"].shape[1] :]
            content = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            rows.append(parse_hyde_qe_output(content, qe_count))

            if self.input_device.type == "cuda":
                torch.cuda.empty_cache()

        return rows


class QwenVllmHydeQeGenerator:
    def __init__(
        self,
        model_name: str,
        max_length: int,
        max_new_tokens: int,
        dtype: str,
        tensor_parallel_size: int,
        gpu_memory_utilization: float,
        max_num_seqs: int,
    ) -> None:
        try:
            from vllm import LLM, SamplingParams
        except ImportError as exc:
            raise ImportError(
                "HyDE/QE backend 'vllm'을 쓰려면 vLLM이 설치되어 있어야 합니다. "
                "현재 환경에서는 --hyde-qe-backend transformers를 사용하세요."
            ) from exc

        print(f"hyde_qe_model_name = {model_name}")
        print("hyde_qe_backend = vllm")
        self.model_name = model_name
        self.max_length = max_length
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        self.llm = LLM(
            model=model_name,
            dtype=dtype,
            max_model_len=max_length,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            max_num_seqs=max_num_seqs,
            trust_remote_code=True,
        )
        self.sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=max_new_tokens,
        )

    def generate_many(self, queries: Sequence[str], qe_count: int) -> List[Dict]:
        prompts = [build_hyde_qe_prompt(self.tokenizer, query, qe_count) for query in queries]
        outputs = self.llm.generate(prompts, self.sampling_params)
        return [
            parse_hyde_qe_output(output.outputs[0].text.strip(), qe_count)
            for output in outputs
        ]


def _cache_matches(rows: Sequence[Dict], eval_rows: Sequence[Dict]) -> bool:
    return [row.get("eval_id") for row in rows] == [row.get("eval_id") for row in eval_rows]


def load_hyde_qe_cache(path: Path, eval_rows: Sequence[Dict]) -> List[Dict] | None:
    if not path.exists():
        return None
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if not _cache_matches(rows, eval_rows):
        print(f"HyDE/QE cache eval_id mismatch; ignoring: {path}")
        return None
    print(f"기존 HyDE/QE cache 사용: {path}")
    return rows


def build_hyde_qe_queries(
    eval_rows: Sequence[Dict],
    standalone_queries: Sequence[str],
    model_name: str,
    qe_count: int,
    max_length: int,
    max_new_tokens: int,
    use_flash_attention: bool,
    cache_path: Path,
    recompute: bool,
    backend: str,
    search_all: bool,
    vllm_dtype: str = "float16",
    vllm_tensor_parallel_size: int = 1,
    vllm_gpu_memory_utilization: float = 0.90,
    vllm_max_num_seqs: int = 16,
) -> List[Dict]:
    if not recompute:
        cached_rows = load_hyde_qe_cache(cache_path, eval_rows)
        if cached_rows is not None:
            return cached_rows

    rows = [
        {
            "eval_id": eval_row["eval_id"],
            "standalone_query": standalone_query,
            "hyde_query": "",
            "expanded_queries": [],
            "raw_output": "",
        }
        for eval_row, standalone_query in zip(eval_rows, standalone_queries)
    ]
    jobs = [
        (idx, query)
        for idx, query in enumerate(standalone_queries)
        if search_all or not should_skip_search(query)
    ]

    if backend == "transformers":
        generator = QwenHydeQeGenerator(
            model_name=model_name,
            max_length=max_length,
            max_new_tokens=max_new_tokens,
            use_flash_attention=use_flash_attention,
        )
    elif backend == "vllm":
        generator = QwenVllmHydeQeGenerator(
            model_name=model_name,
            max_length=max_length,
            max_new_tokens=max_new_tokens,
            dtype=vllm_dtype,
            tensor_parallel_size=vllm_tensor_parallel_size,
            gpu_memory_utilization=vllm_gpu_memory_utilization,
            max_num_seqs=vllm_max_num_seqs,
        )
    else:
        raise ValueError(f"Unsupported HyDE/QE backend: {backend}")

    generated = generator.generate_many([query for _, query in jobs], qe_count=qe_count)
    for (idx, _), generated_row in zip(jobs, generated):
        rows[idx].update(generated_row)

    write_jsonl(cache_path, rows)
    print(f"HyDE/QE cache 저장: {cache_path}")

    del generator
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows
