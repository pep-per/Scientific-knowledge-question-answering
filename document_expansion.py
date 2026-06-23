import gc
import hashlib
import json
import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from dense_retrieval import top_indices
from qwen_rewrite import parse_json_object
from rag_shared import should_skip_search, write_jsonl


EXPANSION_TYPES = {
    "question",
    "keyword",
    "term_variant",
    "paraphrase",
    "colloquial_question",
    "term_variant_view",
    "paraphrase_view",
    "qa_bridge_view",
}

LINE_EXPANSION_TYPE_LIMITS = {
    "term_variant_view": 1,
    "paraphrase_view": 1,
    "qa_bridge_view": 1,
}

BAD_EXPANSION_PATTERNS = (
    "이 문서가 답할 수",
    "문서가 답할 수",
    "질문을 생성",
    "질문 생성",
    "생성하라",
    "생성하세요",
    "검색에 더 잘",
    "검색용 문서",
    "보조 텍스트",
    "출력 형식",
    "규칙:",
    "BEGIN_EXPANSIONS",
    "END_EXPANSIONS",
)


def content_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def normalize_expansion_type(value: str) -> str:
    value = (value or "").strip()
    return value if value in EXPANSION_TYPES else "paraphrase"


def normalize_expansions(
    raw_expansions: Sequence[Dict],
    max_items: int,
    max_chars: int,
) -> List[Dict]:
    expansions: List[Dict] = []
    seen = set()

    for item in raw_expansions:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text", "")).strip()
        text = " ".join(text.split())
        if len(text) < 2:
            continue
        if is_low_quality_expansion(text):
            continue
        if len(text) > max_chars:
            text = text[:max_chars].rstrip()

        key = text.lower()
        if key in seen:
            continue
        seen.add(key)

        expansions.append(
            {
                "type": normalize_expansion_type(str(item.get("type", ""))),
                "text": text,
            }
        )
        if len(expansions) >= max_items:
            break

    return expansions


def is_low_quality_expansion(text: str) -> bool:
    normalized = " ".join(text.strip().split())
    if not normalized:
        return True
    if normalized in {".", "..", "...", "-", "–"}:
        return True
    if len(normalized) < 2:
        return True
    if any(pattern in normalized for pattern in BAD_EXPANSION_PATTERNS):
        return True
    return False


def strip_json_fence(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?", "", cleaned).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()
    return cleaned


def extract_expansion_objects_fallback(content: str, max_items: int, max_chars: int) -> List[Dict]:
    """Recover expansion objects from JSON-like text with broken string quoting.

    Qwen sometimes produces almost-valid JSON, but a generated text field can contain
    unescaped quotes. Strict json.loads then fails with errors such as
    "Expecting ',' delimiter". This fallback scans each object-like chunk and takes
    the last quote before the closing brace as the end of the text field.
    """
    cleaned = strip_json_fence(content)
    object_chunks = re.findall(r"\{[^{}]*\"type\"[^{}]*\"text\"[^{}]*\}", cleaned, flags=re.DOTALL)
    recovered = []

    for chunk in object_chunks:
        type_match = re.search(r'"type"\s*:\s*"([^"]+)"', chunk)
        text_key_match = re.search(r'"text"\s*:\s*"', chunk)
        if not type_match or not text_key_match:
            continue

        text_start = text_key_match.end()
        text_end = chunk.rfind('"')
        if text_end <= text_start:
            continue

        recovered.append(
            {
                "type": type_match.group(1),
                "text": chunk[text_start:text_end],
            }
        )

    return normalize_expansions(recovered, max_items=max_items, max_chars=max_chars)


def extract_expansion_lines(content: str, max_items: int, max_chars: int) -> List[Dict]:
    """Parse non-JSON expansion output.

    The preferred generation format is one synthetic view per line:

        term_variant_view | ...
        paraphrase_view | ...
        qa_bridge_view | ...

    Python owns JSON serialization after this point. This avoids losing an entire
    document when the model emits an unescaped quote inside generated text.
    """
    cleaned = strip_json_fence(content)
    if "BEGIN_EXPANSIONS" in cleaned:
        cleaned = cleaned.split("BEGIN_EXPANSIONS", 1)[1]
    if "END_EXPANSIONS" in cleaned:
        cleaned = cleaned.split("END_EXPANSIONS", 1)[0]

    raw_expansions = []
    type_counts = {expansion_type: 0 for expansion_type in LINE_EXPANSION_TYPE_LIMITS}
    allowed_types = "|".join(re.escape(expansion_type) for expansion_type in LINE_EXPANSION_TYPE_LIMITS)
    line_pattern = re.compile(
        r"^\s*(?:[-*]\s*)?(?:\d+[.)]\s*)?"
        rf"({allowed_types})"
        r"\s*(?:\||:|\t| - )\s*(.+?)\s*$",
        flags=re.IGNORECASE,
    )

    for line in cleaned.splitlines():
        line = line.strip()
        if not line or line in {"```", "[", "]", "{", "}"}:
            continue
        match = line_pattern.match(line)
        if not match:
            continue
        expansion_type, text = match.groups()
        expansion_type = expansion_type.lower()
        if type_counts[expansion_type] >= LINE_EXPANSION_TYPE_LIMITS[expansion_type]:
            continue
        type_counts[expansion_type] += 1
        raw_expansions.append(
            {
                "type": expansion_type,
                "text": text.strip().strip('"').strip("'").strip(),
            }
        )

    return normalize_expansions(raw_expansions, max_items=max_items, max_chars=max_chars)


def parse_expansion_output(content: str, max_items: int, max_chars: int) -> Tuple[List[Dict], str]:
    line_expansions = extract_expansion_lines(
        content,
        max_items=max_items,
        max_chars=max_chars,
    )
    if line_expansions:
        return line_expansions, "ok_line"

    try:
        parsed = parse_json_object(content)
    except Exception as exc:
        recovered = extract_expansion_objects_fallback(
            content,
            max_items=max_items,
            max_chars=max_chars,
        )
        if recovered:
            print(
                "document expansion JSON parse failed; "
                f"recovered {len(recovered)} expansions with fallback parser: "
                f"{type(exc).__name__}: {exc}"
            )
            return recovered, f"recovered_after_parse_error:{type(exc).__name__}"

        print(f"document expansion parse failed; using empty expansions: {type(exc).__name__}: {exc}")
        print(f"raw expansion output: {content[:200]}")
        return [], f"parse_error:{type(exc).__name__}"

    raw_expansions = parsed.get("expansions", [])
    if not isinstance(raw_expansions, list):
        return [], "invalid_expansions"
    expansions = normalize_expansions(raw_expansions, max_items=max_items, max_chars=max_chars)
    return expansions, "ok" if expansions else "empty"


def build_document_expansion_prompt(
    tokenizer: AutoTokenizer,
    doc_id: str,
    content: str,
    max_items: int,
) -> str:
    prompt = (
        "과학 상식 문서의 검색용 synthetic view 3개를 작성하라.\n"
        "- 문서에 없는 사실, 용어, 약어, 고유명사는 만들지 마라.\n"
        "- 고유명사, 수식, 수치, 정식 법칙명은 보존하라.\n"
        "- 일반 과학 용어는 의미가 같으면 한국어/영어, 쉬운 말, 전문 용어, 동의어, 구어체, 상위·하위 개념으로 바꿔라.\n"
        "- 원문 문장을 통째로 복사하지 말고 각 view를 2~3문장으로 써라.\n"
        "- 단어 나열, 제목, 설명문, Markdown, JSON은 쓰지 마라.\n"
        "- 정확히 3줄만 출력하고, 각 줄은 type | text 형식으로 써라.\n"
        "- term_variant_view: 핵심 개념의 표현 변형 중심.\n"
        "- paraphrase_view: 원문 사실의 다른 설명 흐름 중심.\n"
        "- qa_bridge_view: 자연어 질문 1개와 답/근거 중심.\n"
        "- 허용 type: term_variant_view, paraphrase_view, qa_bridge_view.\n\n"
        f"doc_id: {doc_id}\n"
        f"content:\n{content}"
    )
    chat_messages = [
        {
            "role": "system",
            "content": (
                "너는 한국어 RAG 검색용 expansion 작성기다. "
                "JSON을 쓰지 말고 요청된 줄 형식만 출력한다."
            ),
        },
        {"role": "user", "content": prompt},
    ]

    try:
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


class QwenDocumentExpander:
    def __init__(
        self,
        model_name: str,
        max_length: int,
        max_new_tokens: int,
        use_flash_attention: bool,
    ) -> None:
        print(f"document_expansion_model_name = {model_name}")
        print("document_expansion_backend = transformers")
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

    def expand_one(
        self,
        doc_id: str,
        content: str,
        max_items: int,
        max_chars: int,
    ) -> Dict:
        prompt = build_document_expansion_prompt(
            tokenizer=self.tokenizer,
            doc_id=doc_id,
            content=content,
            max_items=max_items,
        )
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
        content_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        expansions, status = parse_expansion_output(content_text, max_items=max_items, max_chars=max_chars)
        return {
            "expansions": expansions,
            "status": status,
            "raw_output": content_text,
        }

    def expand_many(
        self,
        jobs: Sequence[Tuple[int, str, str]],
        max_items: int,
        max_chars: int,
        batch_size: int,
    ) -> Dict[int, Dict]:
        del batch_size  # transformers backend는 OOM 방지를 위해 문서별 순차 생성합니다.
        results: Dict[int, List[Dict]] = {}
        for doc_index, doc_id, content in tqdm(jobs, desc="Qwen document expansion 생성"):
            results[doc_index] = self.expand_one(
                doc_id=doc_id,
                content=content,
                max_items=max_items,
                max_chars=max_chars,
            )
        return results


class QwenVllmDocumentExpander:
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
                "document expansion backend 'vllm'을 쓰려면 vLLM이 설치되어 있어야 합니다. "
                "현재 환경에서는 --document-expansion-backend transformers를 사용하세요."
            ) from exc

        print(f"document_expansion_model_name = {model_name}")
        print("document_expansion_backend = vllm")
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

    def expand_many(
        self,
        jobs: Sequence[Tuple[int, str, str]],
        max_items: int,
        max_chars: int,
        batch_size: int,
    ) -> Dict[int, Dict]:
        results: Dict[int, Dict] = {}
        for start in tqdm(range(0, len(jobs), batch_size), desc="Qwen vLLM document expansion 생성"):
            batch = jobs[start : start + batch_size]
            prompts = [
                build_document_expansion_prompt(
                    tokenizer=self.tokenizer,
                    doc_id=doc_id,
                    content=content,
                    max_items=max_items,
                )
                for _, doc_id, content in batch
            ]
            outputs = self.llm.generate(prompts, self.sampling_params)
            for (doc_index, _, _), output in zip(batch, outputs):
                content_text = output.outputs[0].text.strip()
                expansions, status = parse_expansion_output(
                    content_text,
                    max_items=max_items,
                    max_chars=max_chars,
                )
                results[doc_index] = {
                    "expansions": expansions,
                    "status": status,
                    "raw_output": content_text,
                }
        return results


def load_expansion_cache(
    path: Path,
    doc_ids: Sequence[str],
    doc_contents: Sequence[str],
    retry_empty: bool,
) -> Dict[int, List[Dict]]:
    if not path.exists():
        return {}

    by_doc_id: Dict[str, Dict] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                by_doc_id[row.get("doc_id")] = row

    cache: Dict[int, List[Dict]] = {}
    for idx, (doc_id, content) in enumerate(zip(doc_ids, doc_contents)):
        row = by_doc_id.get(doc_id)
        if not row:
            continue
        if row.get("content_sha1") != content_hash(content):
            continue
        raw_expansions = row.get("expansions", [])
        if retry_empty and not raw_expansions:
            continue
        expansions = normalize_expansions(
            raw_expansions,
            max_items=10_000,
            max_chars=10_000,
        )
        cache[idx] = expansions

    print(f"document expansion cache 로딩: {path} ({len(cache):,} docs)")
    return cache


def write_expansion_cache(
    path: Path,
    doc_ids: Sequence[str],
    doc_contents: Sequence[str],
    expansion_by_doc_index: Dict[int, List[Dict]],
    status_by_doc_index: Dict[int, str] | None = None,
    raw_output_by_doc_index: Dict[int, str] | None = None,
    include_raw_output: bool = False,
) -> None:
    previous_by_doc_id: Dict[str, Dict] = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    previous_by_doc_id[row.get("doc_id")] = row

    rows = []
    for doc_index in sorted(expansion_by_doc_index):
        doc_id = doc_ids[doc_index]
        previous = previous_by_doc_id.get(doc_id, {})
        row = {
            "doc_index": doc_index,
            "doc_id": doc_id,
            "content_sha1": content_hash(doc_contents[doc_index]),
            "status": (status_by_doc_index or {}).get(
                doc_index,
                previous.get("status", "ok"),
            ),
            "expansions": expansion_by_doc_index[doc_index],
        }
        if include_raw_output:
            row["raw_output"] = (raw_output_by_doc_index or {}).get(
                doc_index,
                previous.get("raw_output", ""),
            )
        rows.append(row)
    write_jsonl(path, rows)
    print(f"document expansion cache 저장: {path} ({len(rows):,} docs)")


def build_qwen_document_expansions(
    doc_ids: Sequence[str],
    doc_contents: Sequence[str],
    model_name: str,
    max_length: int,
    max_new_tokens: int,
    max_items: int,
    max_chars: int,
    cache_path: Path,
    recompute: bool,
    max_docs: int | None,
    backend: str,
    batch_size: int,
    use_flash_attention: bool,
    vllm_dtype: str,
    vllm_tensor_parallel_size: int,
    vllm_gpu_memory_utilization: float,
    vllm_max_num_seqs: int,
    retry_empty: bool = False,
    include_raw_output: bool = False,
    skip_generation: bool = False,
) -> Dict[int, List[Dict]]:
    target_count = len(doc_ids) if max_docs is None else min(max_docs, len(doc_ids))
    target_indices = list(range(target_count))
    expansion_by_doc_index: Dict[int, List[Dict]] = {}
    status_by_doc_index: Dict[int, str] = {}
    raw_output_by_doc_index: Dict[int, str] = {}

    if not recompute:
        expansion_by_doc_index.update(
            load_expansion_cache(
                cache_path,
                doc_ids,
                doc_contents,
                retry_empty=retry_empty,
            )
        )
    else:
        print("document expansion cache를 무시하고 다시 생성합니다.")

    missing_jobs = [
        (idx, doc_ids[idx], doc_contents[idx])
        for idx in target_indices
        if idx not in expansion_by_doc_index
    ]

    if missing_jobs and skip_generation:
        missing_indices = [idx for idx, _, _ in missing_jobs]
        raise ValueError(
            "expansion cache is missing required docs and generation is disabled: "
            f"{missing_indices[:20]} "
            f"(total {len(missing_indices)})"
        )

    if missing_jobs:
        if backend == "transformers":
            expander = QwenDocumentExpander(
                model_name=model_name,
                max_length=max_length,
                max_new_tokens=max_new_tokens,
                use_flash_attention=use_flash_attention,
            )
        elif backend == "vllm":
            expander = QwenVllmDocumentExpander(
                model_name=model_name,
                max_length=max_length,
                max_new_tokens=max_new_tokens,
                dtype=vllm_dtype,
                tensor_parallel_size=vllm_tensor_parallel_size,
                gpu_memory_utilization=vllm_gpu_memory_utilization,
                max_num_seqs=vllm_max_num_seqs,
            )
        else:
            raise ValueError(f"Unsupported document expansion backend: {backend}")

        generated = expander.expand_many(
            missing_jobs,
            max_items=max_items,
            max_chars=max_chars,
            batch_size=batch_size,
        )
        for doc_index, result in generated.items():
            expansion_by_doc_index[doc_index] = result["expansions"]
            status_by_doc_index[doc_index] = result.get("status", "ok")
            raw_output_by_doc_index[doc_index] = result.get("raw_output", "")
        write_expansion_cache(
            cache_path,
            doc_ids,
            doc_contents,
            expansion_by_doc_index,
            status_by_doc_index=status_by_doc_index,
            raw_output_by_doc_index=raw_output_by_doc_index,
            include_raw_output=include_raw_output,
        )

        del expander
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        print("document expansion cache가 target docs를 모두 포함합니다.")

    return {
        idx: expansion_by_doc_index.get(idx, [])
        for idx in target_indices
    }


def format_expansion_text(expansion_type: str, text: str) -> str:
    labels = {
        "question": "질문",
        "keyword": "핵심어",
        "term_variant": "용어 변형",
        "paraphrase": "요약 표현",
        "colloquial_question": "구어체 질문",
        "term_variant_view": "용어 변형 view",
        "paraphrase_view": "재서술 view",
        "qa_bridge_view": "질문-답변 view",
    }
    label = labels.get(expansion_type, "보조 표현")
    return f"{label}: {text}"


def build_expanded_corpus(
    doc_ids: Sequence[str],
    doc_contents: Sequence[str],
    expansion_by_doc_index: Dict[int, List[Dict]],
    include_original: bool,
) -> Tuple[List[str], List[Dict]]:
    expanded_texts: List[str] = []
    expanded_items: List[Dict] = []

    for doc_index, (doc_id, content) in enumerate(zip(doc_ids, doc_contents)):
        if include_original:
            expanded_items.append(
                {
                    "doc_index": doc_index,
                    "doc_id": doc_id,
                    "match_type": "original",
                    "matched_text": content,
                }
            )
            expanded_texts.append(content)

        for expansion_index, expansion in enumerate(expansion_by_doc_index.get(doc_index, []), start=1):
            expansion_type = expansion["type"]
            text = format_expansion_text(expansion_type, expansion["text"])
            expanded_items.append(
                {
                    "doc_index": doc_index,
                    "doc_id": doc_id,
                    "match_type": expansion_type,
                    "matched_text": text,
                    "expansion_index": expansion_index,
                }
            )
            expanded_texts.append(text)

    print(
        "expanded retrieval corpus: "
        f"{len(doc_ids):,} docs -> {len(expanded_texts):,} searchable texts"
    )
    return expanded_texts, expanded_items


def build_expanded_dense_candidates(
    eval_rows: Sequence[Dict],
    standalone_queries: Sequence[str],
    query_embeddings: np.ndarray,
    expanded_embeddings: np.ndarray,
    expanded_items: Sequence[Dict],
    candidate_n: int,
    search_all: bool,
    raw_candidate_multiplier: int,
) -> Tuple[List[List[Dict]], np.ndarray]:
    if query_embeddings.shape[1] != expanded_embeddings.shape[1]:
        raise ValueError(
            "query/expanded document embedding dimension mismatch: "
            f"query={query_embeddings.shape}, expanded={expanded_embeddings.shape}. "
            "확장 문서 임베딩 캐시가 다른 모델이나 pooling으로 만들어졌을 수 있습니다."
        )
    if expanded_embeddings.shape[0] != len(expanded_items):
        raise ValueError(
            "expanded document embedding count mismatch: "
            f"embeddings={expanded_embeddings.shape[0]}, items={len(expanded_items)}. "
            "부분 expansion과 전체 expansion이 같은 캐시를 공유했을 수 있습니다. "
            "--recompute-doc-embeddings를 붙이거나 doc-embeddings-path를 바꾸세요."
        )

    similarities = query_embeddings @ expanded_embeddings.T
    all_candidates: List[List[Dict]] = []
    total_expanded = expanded_embeddings.shape[0]

    for query_idx, (eval_row, standalone_query) in enumerate(
        tqdm(zip(eval_rows, standalone_queries), total=len(eval_rows), desc="expanded dense 후보 생성")
    ):
        if not search_all and should_skip_search(standalone_query):
            all_candidates.append([])
            continue

        scores = similarities[query_idx]
        fetch_n = min(total_expanded, max(candidate_n, candidate_n * raw_candidate_multiplier))
        collapsed: Dict[int, Dict] = {}

        while True:
            sorted_expanded_indices = top_indices(scores, fetch_n)
            collapsed.clear()
            for expanded_rank, expanded_index in enumerate(sorted_expanded_indices, start=1):
                item = expanded_items[int(expanded_index)]
                doc_index = int(item["doc_index"])
                if doc_index in collapsed:
                    continue
                collapsed[doc_index] = {
                    "doc_index": doc_index,
                    "dense_score": float(scores[expanded_index]),
                    "dense_rank": len(collapsed) + 1,
                    "expanded_rank": expanded_rank,
                    "match_type": item.get("match_type", "original"),
                    "matched_text": item.get("matched_text", ""),
                }
                if len(collapsed) >= candidate_n:
                    break

            if len(collapsed) >= candidate_n or fetch_n == total_expanded:
                break
            fetch_n = min(total_expanded, fetch_n * 2)

        all_candidates.append(list(collapsed.values()))

    return all_candidates, similarities


def build_original_expansion_union_candidates(
    eval_rows: Sequence[Dict],
    standalone_queries: Sequence[str],
    doc_contents: Sequence[str],
    query_embeddings: np.ndarray,
    doc_embeddings: np.ndarray,
    expansion_embeddings: np.ndarray,
    expansion_items: Sequence[Dict],
    original_candidate_n: int,
    expansion_candidate_n: int,
    search_all: bool,
    raw_candidate_multiplier: int,
) -> List[List[Dict]]:
    """Build candidates by preserving original top-N and adding expansion top-N.

    The previous expanded-corpus retrieval allowed synthetic expansion texts to
    replace strong original-document candidates. This function keeps the original
    dense top-N untouched, then unions a small number of expansion hits by
    original doc_index.
    """
    if query_embeddings.shape[1] != doc_embeddings.shape[1]:
        raise ValueError(
            "query/original document embedding dimension mismatch: "
            f"query={query_embeddings.shape}, doc={doc_embeddings.shape}."
        )
    if query_embeddings.shape[1] != expansion_embeddings.shape[1]:
        raise ValueError(
            "query/expansion embedding dimension mismatch: "
            f"query={query_embeddings.shape}, expansion={expansion_embeddings.shape}."
        )
    if doc_embeddings.shape[0] != len(doc_contents):
        raise ValueError(
            "original document embedding count mismatch: "
            f"embeddings={doc_embeddings.shape[0]}, docs={len(doc_contents)}."
        )
    if expansion_embeddings.shape[0] != len(expansion_items):
        raise ValueError(
            "expansion embedding count mismatch: "
            f"embeddings={expansion_embeddings.shape[0]}, items={len(expansion_items)}."
        )

    original_similarities = query_embeddings @ doc_embeddings.T
    expansion_similarities = query_embeddings @ expansion_embeddings.T
    total_expansions = expansion_embeddings.shape[0]
    all_candidates: List[List[Dict]] = []

    for query_idx, (eval_row, standalone_query) in enumerate(
        tqdm(
            zip(eval_rows, standalone_queries),
            total=len(eval_rows),
            desc="original+expansion union 후보 생성",
        )
    ):
        if not search_all and should_skip_search(standalone_query):
            all_candidates.append([])
            continue

        collapsed: Dict[int, Dict] = {}
        original_scores = original_similarities[query_idx]
        original_indices = top_indices(original_scores, original_candidate_n)

        for original_rank, doc_index in enumerate(original_indices, start=1):
            doc_index = int(doc_index)
            score = float(original_scores[doc_index])
            collapsed[doc_index] = {
                "doc_index": doc_index,
                "dense_score": score,
                "dense_rank": original_rank,
                "candidate_source": "original",
                "original_dense_score": score,
                "original_dense_rank": original_rank,
                "expansion_dense_score": None,
                "expansion_dense_rank": None,
                "expanded_rank": None,
                "match_type": "original",
                "matched_text": doc_contents[doc_index],
            }

        if expansion_candidate_n <= 0 or total_expansions == 0:
            all_candidates.append(list(collapsed.values()))
            continue

        expansion_scores = expansion_similarities[query_idx]
        fetch_n = min(
            total_expansions,
            max(expansion_candidate_n, expansion_candidate_n * raw_candidate_multiplier),
        )
        expansion_collapsed: Dict[int, Dict] = {}

        while True:
            sorted_expansion_indices = top_indices(expansion_scores, fetch_n)
            expansion_collapsed.clear()
            for expanded_rank, expansion_index in enumerate(sorted_expansion_indices, start=1):
                item = expansion_items[int(expansion_index)]
                doc_index = int(item["doc_index"])
                if doc_index in expansion_collapsed:
                    continue
                expansion_dense_rank = len(expansion_collapsed) + 1
                expansion_collapsed[doc_index] = {
                    "doc_index": doc_index,
                    "dense_score": float(expansion_scores[expansion_index]),
                    "dense_rank": original_candidate_n + expansion_dense_rank,
                    "candidate_source": "expansion",
                    "original_dense_score": None,
                    "original_dense_rank": None,
                    "expansion_dense_score": float(expansion_scores[expansion_index]),
                    "expansion_dense_rank": expansion_dense_rank,
                    "expanded_rank": expanded_rank,
                    "match_type": item.get("match_type", "expansion"),
                    "matched_text": item.get("matched_text", ""),
                }
                if len(expansion_collapsed) >= expansion_candidate_n:
                    break

            if len(expansion_collapsed) >= expansion_candidate_n or fetch_n == total_expansions:
                break
            fetch_n = min(total_expansions, fetch_n * 2)

        for doc_index, expansion_candidate in expansion_collapsed.items():
            if doc_index in collapsed:
                collapsed[doc_index].update(
                    {
                        "candidate_source": "original+expansion",
                        "expansion_dense_score": expansion_candidate["expansion_dense_score"],
                        "expansion_dense_rank": expansion_candidate["expansion_dense_rank"],
                        "expanded_rank": expansion_candidate["expanded_rank"],
                        "match_type": expansion_candidate["match_type"],
                        "matched_text": expansion_candidate["matched_text"],
                    }
                )
            else:
                collapsed[doc_index] = expansion_candidate

        all_candidates.append(list(collapsed.values()))

    return all_candidates
