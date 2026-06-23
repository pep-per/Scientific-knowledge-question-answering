import csv
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from dense_retrieval import top_indices
from rag_shared import should_skip_search


def format_instruction(instruction: str, query: str, doc: str) -> str:
    return f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}"


class QwenReranker:
    def __init__(
        self,
        model_name: str,
        max_length: int,
        use_flash_attention: bool,
    ) -> None:
        print(f"reranker_model_name = {model_name}")
        self.model_name = model_name
        self.max_length = max_length
        self.task_description = "사용자 쿼리가 주어지면 쿼리에 답하는 관련 구절을 검색하세요."
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")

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

        self.token_false_id = self._single_token_id("no")
        self.token_true_id = self._single_token_id("yes")

        # Qwen3-Reranker는 마지막 토큰의 yes/no 확률로 relevance score를 만듭니다.
        prefix = (
            "<|im_start|>system\n"
            "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
            'Note that the answer can only be "yes" or "no".'
            "<|im_end|>\n<|im_start|>user\n"
        )
        suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        self.prefix_tokens = self.tokenizer.encode(prefix, add_special_tokens=False)
        self.suffix_tokens = self.tokenizer.encode(suffix, add_special_tokens=False)

    def _single_token_id(self, token: str) -> int:
        token_id = self.tokenizer.convert_tokens_to_ids(token)
        if token_id is not None and token_id != self.tokenizer.unk_token_id:
            return token_id

        token_ids = self.tokenizer.encode(token, add_special_tokens=False)
        if not token_ids:
            raise ValueError(f"Cannot encode reranker token: {token}")
        return token_ids[-1]

    def process_inputs(self, pairs: Sequence[str]) -> Dict[str, torch.Tensor]:
        pair_max_length = self.max_length - len(self.prefix_tokens) - len(self.suffix_tokens)
        if pair_max_length <= 0:
            raise ValueError(
                "reranker max_length is too small for Qwen chat prefix/suffix: "
                f"max_length={self.max_length}"
            )

        encoded = self.tokenizer(
            list(pairs),
            padding=False,
            truncation="longest_first",
            return_attention_mask=True,
            max_length=pair_max_length,
        )
        for i in range(len(encoded["input_ids"])):
            encoded["input_ids"][i] = (
                self.prefix_tokens + encoded["input_ids"][i] + self.suffix_tokens
            )
            encoded["attention_mask"][i] = (
                [1] * len(self.prefix_tokens)
                + encoded["attention_mask"][i]
                + [1] * len(self.suffix_tokens)
            )

        batch = self.tokenizer.pad(encoded, padding=True, return_tensors="pt")
        return {key: value.to(self.input_device) for key, value in batch.items()}

    def compute_scores(self, inputs: Dict[str, torch.Tensor]) -> List[float]:
        with torch.no_grad():
            logits = self.model(**inputs).logits[:, -1, :]
            false_logits = logits[:, self.token_false_id]
            true_logits = logits[:, self.token_true_id]
            yes_no_logits = torch.stack([false_logits, true_logits], dim=1)
            return F.softmax(yes_no_logits, dim=1)[:, 1].float().cpu().tolist()

    def rerank_documents(self, query: str, docs: Sequence[str], batch_size: int) -> List[float]:
        pairs = [format_instruction(self.task_description, query, doc) for doc in docs]
        scores: List[float] = []

        for start in tqdm(range(0, len(pairs), batch_size), desc="rerank", leave=False):
            batch_pairs = pairs[start : start + batch_size]
            scores.extend(self.compute_scores(self.process_inputs(batch_pairs)))
            if self.input_device.type == "cuda":
                torch.cuda.empty_cache()

        return scores


def build_dense_candidates(
    eval_rows: Sequence[Dict],
    standalone_queries: Sequence[str],
    query_embeddings: np.ndarray,
    doc_embeddings: np.ndarray,
    candidate_n: int,
    search_all: bool,
) -> Tuple[List[List[Dict]], np.ndarray]:
    if query_embeddings.shape[1] != doc_embeddings.shape[1]:
        raise ValueError(
            "query/document embedding dimension mismatch: "
            f"query={query_embeddings.shape}, doc={doc_embeddings.shape}. "
            "문서 임베딩 캐시가 다른 모델로 만들어졌을 수 있습니다. "
            "--recompute-doc-embeddings를 붙이거나 모델별 doc-embeddings-path를 사용하세요."
        )

    similarities = query_embeddings @ doc_embeddings.T
    all_candidates: List[List[Dict]] = []

    for query_idx, (eval_row, standalone_query) in enumerate(
        tqdm(zip(eval_rows, standalone_queries), total=len(eval_rows), desc="dense 후보 생성")
    ):
        if not search_all and should_skip_search(standalone_query):
            all_candidates.append([])
            continue

        sorted_indices = top_indices(similarities[query_idx], candidate_n)
        candidates = [
            {
                "doc_index": int(doc_index),
                "dense_score": float(similarities[query_idx, doc_index]),
                "dense_rank": dense_rank,
            }
            for dense_rank, doc_index in enumerate(sorted_indices, start=1)
        ]
        all_candidates.append(candidates)

    return all_candidates, similarities


def build_reranked_outputs(
    eval_rows: Sequence[Dict],
    standalone_queries: Sequence[str],
    doc_ids: Sequence[str],
    doc_contents: Sequence[str],
    candidates_by_query: Sequence[Sequence[Dict]],
    reranker: QwenReranker,
    top_k: int,
    voting_n: int,
    score_n: int,
    batch_size: int,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    submission_rows, score_rows, voting_rows = [], [], []

    for eval_row, standalone_query, candidates in tqdm(
        zip(eval_rows, standalone_queries, candidates_by_query),
        total=len(eval_rows),
        desc="reranker 결과 생성",
    ):
        eval_id = eval_row["eval_id"]
        if not candidates:
            submission_rows.append(
                {
                    "eval_id": eval_id,
                    "standalone_query": standalone_query,
                    "topk": [],
                    "answer": "일상 대화로 판단되어 검색을 수행하지 않았습니다.",
                    "references": [],
                }
            )
            continue

        candidate_docs = [doc_contents[item["doc_index"]] for item in candidates]
        rerank_scores = reranker.rerank_documents(
            query=standalone_query,
            docs=candidate_docs,
            batch_size=batch_size,
        )

        reranked = []
        for item, rerank_score in zip(candidates, rerank_scores):
            doc_index = item["doc_index"]
            reranked.append(
                {
                    "doc_index": doc_index,
                    "doc_id": doc_ids[doc_index],
                    "content": doc_contents[doc_index],
                    "score": float(rerank_score),
                    "dense_score": item["dense_score"],
                    "dense_rank": item["dense_rank"],
                    "expanded_rank": item.get("expanded_rank"),
                    "match_type": item.get("match_type"),
                    "matched_text": item.get("matched_text"),
                }
            )

        # reranker score 동점은 원래 dense rank로 안정적으로 tie-break합니다.
        reranked.sort(key=lambda item: (-item["score"], item["dense_rank"]))

        top_items = reranked[:top_k]
        submission_rows.append(
            {
                "eval_id": eval_id,
                "standalone_query": standalone_query,
                "topk": [item["doc_id"] for item in top_items],
                "answer": top_items[0]["content"] if top_items else "",
                "references": [
                    {
                        "score": item["score"],
                        "dense_score": item["dense_score"],
                        "dense_rank": item["dense_rank"],
                        "expanded_rank": item.get("expanded_rank"),
                        "match_type": item.get("match_type"),
                        "matched_text": item.get("matched_text"),
                        "content": item["content"],
                    }
                    for item in top_items
                ],
            }
        )

        for rank, item in enumerate(reranked[:score_n], start=1):
            score_rows.append(
                {
                    "eval_id": eval_id,
                    "query": standalone_query,
                    "doc_id": item["doc_id"],
                    "score": item["score"],
                    "rerank_score": item["score"],
                    "dense_score": item["dense_score"],
                    "dense_rank": item["dense_rank"],
                    "expanded_rank": item.get("expanded_rank"),
                    "match_type": item.get("match_type"),
                    "matched_text": item.get("matched_text"),
                    "rank": rank,
                }
            )

        for rank, item in enumerate(reranked[:voting_n], start=1):
            voting_rows.append(
                {
                    "eval_id": eval_id,
                    "item_id": item["doc_id"],
                    "rank": rank,
                    "cosine_similarity": item["score"],
                    "rerank_score": item["score"],
                    "dense_score": item["dense_score"],
                    "dense_rank": item["dense_rank"],
                    "expanded_rank": item.get("expanded_rank"),
                    "match_type": item.get("match_type"),
                    "matched_text": item.get("matched_text"),
                }
            )

    return submission_rows, score_rows, voting_rows


def write_rerank_scores_csv(path: Path, rows: Sequence[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "eval_id",
        "query",
        "doc_id",
        "score",
        "rerank_score",
        "dense_score",
        "dense_rank",
        "expanded_rank",
        "match_type",
        "matched_text",
        "rank",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
