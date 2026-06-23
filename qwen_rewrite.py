import gc
import json
import re
from pathlib import Path
from typing import Dict, List, Sequence

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from rag_shared import fallback_standalone_query, write_jsonl


def should_rewrite_with_llm(messages: Sequence[Dict], rewrite_only_multi_turn: bool) -> bool:
    if not rewrite_only_multi_turn:
        return True
    user_turns = [msg for msg in messages if msg.get("role") == "user"]
    return len(user_turns) > 1


def parse_json_object(text: str) -> Dict:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?", "", cleaned).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


class QwenStandaloneRewriter:
    def __init__(
        self,
        model_name: str,
        max_length: int,
        max_new_tokens: int,
        use_flash_attention: bool,
    ) -> None:
        print(f"qwen_rewrite_model_name = {model_name}")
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

    def _chat_prompt(self, messages: Sequence[Dict]) -> str:
        return build_qwen_rewrite_prompt(self.tokenizer, messages)

    def rewrite(self, messages: Sequence[Dict]) -> str:
        fallback_query = fallback_standalone_query(messages)
        prompt = self._chat_prompt(messages)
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
        try:
            rewritten = parse_json_object(content).get("standalone_query", "").strip()
            return rewritten or fallback_query
        except Exception as exc:
            print(f"Qwen query rewrite failed; using fallback query: {type(exc).__name__}: {exc}")
            print(f"raw rewrite output: {content[:200]}")
            return fallback_query

    def rewrite_many(self, rows: Sequence[Dict]) -> List[str]:
        return [self.rewrite(row["msg"]) for row in tqdm(rows, desc="Qwen standalone_query 생성")]


class QwenVllmStandaloneRewriter:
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
                "qwen rewrite backend 'vllm'을 쓰려면 vLLM이 설치되어 있어야 합니다. "
                "현재 환경에서 vLLM 설치가 어렵다면 --qwen-rewrite-backend transformers를 사용하세요."
            ) from exc

        print(f"qwen_rewrite_model_name = {model_name}")
        print("qwen_rewrite_backend = vllm")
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

    def rewrite_many(self, rows: Sequence[Dict]) -> List[str]:
        prompts = [build_qwen_rewrite_prompt(self.tokenizer, row["msg"]) for row in rows]
        fallback_queries = [fallback_standalone_query(row["msg"]) for row in rows]
        outputs = self.llm.generate(prompts, self.sampling_params)

        rewritten_queries: List[str] = []
        for output, fallback_query in zip(outputs, fallback_queries):
            content = output.outputs[0].text.strip()
            try:
                rewritten = parse_json_object(content).get("standalone_query", "").strip()
                rewritten_queries.append(rewritten or fallback_query)
            except Exception as exc:
                print(f"Qwen vLLM query rewrite failed; using fallback query: {type(exc).__name__}: {exc}")
                print(f"raw rewrite output: {content[:200]}")
                rewritten_queries.append(fallback_query)
        return rewritten_queries


def build_qwen_rewrite_prompt(tokenizer: AutoTokenizer, messages: Sequence[Dict]) -> str:
    prompt = (
        "다음 대화에서 검색엔진에 넣을 standalone_query만 만들어라.\n"
        "규칙:\n"
        "- 검색 필요 여부를 판단하지 마라.\n"
        "- 답변하지 마라.\n"
        "- 원래 질문의 핵심 명사, 고유명사, 과학/상식 용어를 보존하라.\n"
        "- 영문 고유명사와 코드/수식/단위는 임의로 번역하지 말고 보존하라.\n"
        "- 이전 문맥이 필요한 지시어(그 이유, 이렇게, 여기 등)는 구체적인 대상으로 바꿔라.\n"
        "- standalone_query는 한국어 검색에 자연스러운 한 문장 또는 짧은 구로 작성하라.\n"
        "- JSON만 출력하라. 형식: {\"standalone_query\": \"...\"}\n\n"
        f"대화:\n{json.dumps(list(messages), ensure_ascii=False)}"
    )
    chat_messages = [
        {"role": "system", "content": "너는 한국어 검색 쿼리 재작성기다."},
        {"role": "user", "content": prompt},
    ]

    try:
        # Qwen3 계열에서는 thinking을 끄는 편이 JSON-only 출력 안정성에 유리했습니다.
        return tokenizer.apply_chat_template(
            chat_messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            chat_messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def rewrite_cache_matches(rows: Sequence[Dict], eval_rows: Sequence[Dict]) -> bool:
    return [row.get("eval_id") for row in rows] == [row.get("eval_id") for row in eval_rows]


def load_rewrite_cache(path: Path, eval_rows: Sequence[Dict]) -> List[str] | None:
    if not path.exists():
        return None
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if not rewrite_cache_matches(rows, eval_rows):
        print(f"rewrite cache eval_id mismatch; ignoring: {path}")
        return None
    print(f"기존 Qwen rewrite cache 사용: {path}")
    return [row["standalone_query"] for row in rows]


def write_rewrite_cache(path: Path, eval_rows: Sequence[Dict], standalone_queries: Sequence[str]) -> None:
    rows = [
        {
            "eval_id": eval_row["eval_id"],
            "standalone_query": standalone_query,
        }
        for eval_row, standalone_query in zip(eval_rows, standalone_queries)
    ]
    write_jsonl(path, rows)


def build_qwen_rewritten_queries(
    eval_rows: Sequence[Dict],
    model_name: str,
    max_length: int,
    max_new_tokens: int,
    use_flash_attention: bool,
    rewrite_only_multi_turn: bool,
    cache_path: Path,
    recompute: bool,
    backend: str = "transformers",
    vllm_dtype: str = "float16",
    vllm_tensor_parallel_size: int = 1,
    vllm_gpu_memory_utilization: float = 0.90,
    vllm_max_num_seqs: int = 16,
) -> List[str]:
    if not recompute:
        cached_queries = load_rewrite_cache(cache_path, eval_rows)
        if cached_queries is not None:
            return cached_queries

    rewrite_jobs = []
    standalone_queries = [fallback_standalone_query(row["msg"]) for row in eval_rows]
    for idx, row in enumerate(eval_rows):
        messages = row["msg"]
        if should_rewrite_with_llm(messages, rewrite_only_multi_turn):
            rewrite_jobs.append((idx, row))

    if backend == "transformers":
        rewriter = QwenStandaloneRewriter(
            model_name=model_name,
            max_length=max_length,
            max_new_tokens=max_new_tokens,
            use_flash_attention=use_flash_attention,
        )
    elif backend == "vllm":
        rewriter = QwenVllmStandaloneRewriter(
            model_name=model_name,
            max_length=max_length,
            max_new_tokens=max_new_tokens,
            dtype=vllm_dtype,
            tensor_parallel_size=vllm_tensor_parallel_size,
            gpu_memory_utilization=vllm_gpu_memory_utilization,
            max_num_seqs=vllm_max_num_seqs,
        )
    else:
        raise ValueError(f"Unsupported qwen rewrite backend: {backend}")

    if rewrite_jobs:
        rewritten = rewriter.rewrite_many([row for _, row in rewrite_jobs])
        for (idx, _), standalone_query in zip(rewrite_jobs, rewritten):
            standalone_queries[idx] = standalone_query

    write_rewrite_cache(cache_path, eval_rows, standalone_queries)
    print(f"Qwen rewrite cache 저장: {cache_path}")

    del rewriter
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return standalone_queries
