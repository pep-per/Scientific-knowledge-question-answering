import csv
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer


class BgeReranker:
    def __init__(
        self,
        model_name: str,
        max_length: int,
        use_fp16: bool,
    ) -> None:
        print(f"bge_reranker_model_name = {model_name}")
        print("bge_reranker_backend = transformers")
        self.model_name = model_name
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        model_kwargs = {}
        if torch.cuda.is_available():
            self.input_device = torch.device("cuda:0")
            if use_fp16:
                model_kwargs["torch_dtype"] = torch.float16
        else:
            self.input_device = torch.device("cpu")

        self.model = AutoModelForSequenceClassification.from_pretrained(model_name, **model_kwargs)
        self.model.to(self.input_device)
        self.model.eval()

    def rerank_documents(self, query: str, docs: Sequence[str], batch_size: int) -> List[float]:
        pairs = [[query, doc] for doc in docs]
        scores: List[float] = []

        for start in tqdm(range(0, len(pairs), batch_size), desc="BGE rerank", leave=False):
            batch_pairs = pairs[start : start + batch_size]
            encoded = self.tokenizer(
                batch_pairs,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(self.input_device) for key, value in encoded.items()}

            with torch.no_grad():
                logits = self.model(**encoded, return_dict=True).logits.view(-1)
                scores.extend(logits.float().cpu().tolist())

            if self.input_device.type == "cuda":
                torch.cuda.empty_cache()

        return scores


class BgeLlmReranker:
    def __init__(
        self,
        model_name: str,
        max_length: int,
        use_fp16: bool,
    ) -> None:
        print(f"bge_llm_reranker_model_name = {model_name}")
        print("bge_llm_reranker_backend = transformers")
        self.model_name = model_name
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        model_kwargs = {}
        if torch.cuda.is_available():
            self.input_device = torch.device("cuda:0")
            if use_fp16:
                model_kwargs["torch_dtype"] = torch.float16
        else:
            self.input_device = torch.device("cpu")

        self.model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
        self.model.to(self.input_device)
        self.model.eval()

        self.prompt = (
            "Given a query A and a passage B, determine whether the passage contains "
            "an answer to the query by providing a prediction of either 'Yes' or 'No'."
        )
        self.sep = "\n"
        self.prompt_inputs = self.tokenizer(
            self.prompt,
            return_tensors=None,
            add_special_tokens=False,
        )["input_ids"]
        self.sep_inputs = self.tokenizer(
            self.sep,
            return_tensors=None,
            add_special_tokens=False,
        )["input_ids"]
        self.yes_token_id = self.tokenizer("Yes", add_special_tokens=False)["input_ids"][0]

    def _build_inputs(self, pairs: Sequence[Sequence[str]]) -> Dict[str, torch.Tensor]:
        inputs = []
        for query, passage in pairs:
            query_inputs = self.tokenizer(
                f"A: {query}",
                return_tensors=None,
                add_special_tokens=False,
                max_length=self.max_length * 3 // 4,
                truncation=True,
            )
            passage_inputs = self.tokenizer(
                f"B: {passage}",
                return_tensors=None,
                add_special_tokens=False,
                max_length=self.max_length,
                truncation=True,
            )
            item = self.tokenizer.prepare_for_model(
                [self.tokenizer.bos_token_id] + query_inputs["input_ids"],
                self.sep_inputs + passage_inputs["input_ids"],
                truncation="only_second",
                max_length=self.max_length,
                padding=False,
                return_attention_mask=False,
                return_token_type_ids=False,
                add_special_tokens=False,
            )
            item["input_ids"] = item["input_ids"] + self.sep_inputs + self.prompt_inputs
            item["attention_mask"] = [1] * len(item["input_ids"])
            inputs.append(item)

        padded = self.tokenizer.pad(
            inputs,
            padding=True,
            max_length=self.max_length + len(self.sep_inputs) + len(self.prompt_inputs),
            pad_to_multiple_of=8,
            return_tensors="pt",
        )
        return {key: value.to(self.input_device) for key, value in padded.items()}

    def rerank_documents(self, query: str, docs: Sequence[str], batch_size: int) -> List[float]:
        pairs = [[query, doc] for doc in docs]
        scores: List[float] = []

        for start in tqdm(range(0, len(pairs), batch_size), desc="BGE LLM rerank", leave=False):
            batch_pairs = pairs[start : start + batch_size]
            encoded = self._build_inputs(batch_pairs)

            with torch.no_grad():
                logits = self.model(**encoded, return_dict=True).logits[:, -1, self.yes_token_id]
                scores.extend(logits.float().cpu().tolist())

            if self.input_device.type == "cuda":
                torch.cuda.empty_cache()

        return scores


class VllmBgeReranker:
    def __init__(
        self,
        model_name: str,
        max_length: int,
        dtype: str,
        gpu_memory_utilization: float,
    ) -> None:
        try:
            from vllm import LLM
        except ImportError as exc:
            raise ImportError(
                "BGE reranker backend 'vllm'을 쓰려면 vLLM이 설치되어 있어야 합니다. "
                "현재 환경에서는 --bge-reranker-backend transformers를 사용하세요."
            ) from exc

        print(f"bge_reranker_model_name = {model_name}")
        print("bge_reranker_backend = vllm")
        self.model_name = model_name
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.llm = LLM(
            model=model_name,
            runner="pooling",
            dtype=dtype,
            max_model_len=max_length,
            gpu_memory_utilization=gpu_memory_utilization,
            trust_remote_code=True,
        )

    def _tokenized_pair_prompts(self, query: str, docs: Sequence[str]) -> List[Dict]:
        pairs = [[query, doc] for doc in docs]
        encoded = self.tokenizer(
            pairs,
            padding=False,
            truncation=True,
            max_length=self.max_length,
            return_attention_mask=False,
        )

        prompts = []
        token_type_ids = encoded.get("token_type_ids")
        for idx, input_ids in enumerate(encoded["input_ids"]):
            prompt = {"prompt_token_ids": input_ids}
            if token_type_ids is not None:
                prompt["token_type_ids"] = token_type_ids[idx]
            prompts.append(prompt)
        return prompts

    @staticmethod
    def _extract_score(output) -> float:
        outputs = output.outputs
        if hasattr(outputs, "data"):
            data = outputs.data
            if hasattr(data, "detach"):
                values = data.detach().cpu().float().view(-1).tolist()
            else:
                values = np.asarray(data, dtype=np.float32).reshape(-1).tolist()
            return float(values[-1])

        if hasattr(outputs, "probs"):
            probs = outputs.probs
            if hasattr(probs, "detach"):
                values = probs.detach().cpu().float().view(-1).tolist()
            else:
                values = np.asarray(probs, dtype=np.float32).reshape(-1).tolist()
            return float(values[-1])

        raise TypeError(f"Unsupported vLLM BGE reranker output type: {type(outputs)!r}")

    def rerank_documents(self, query: str, docs: Sequence[str], batch_size: int) -> List[float]:
        scores: List[float] = []
        for start in tqdm(range(0, len(docs), batch_size), desc="BGE vLLM rerank", leave=False):
            batch_docs = docs[start : start + batch_size]
            prompts = self._tokenized_pair_prompts(query, batch_docs)
            try:
                outputs = self.llm.encode(prompts, pooling_task="classify")
            except TypeError:
                outputs = self.llm.classify(prompts)
            scores.extend(self._extract_score(output) for output in outputs)
        return scores


def build_bge_reranked_outputs(
    eval_rows: Sequence[Dict],
    standalone_queries: Sequence[str],
    doc_ids: Sequence[str],
    doc_contents: Sequence[str],
    candidates_by_query: Sequence[Sequence[Dict]],
    reranker: BgeReranker | BgeLlmReranker | VllmBgeReranker,
    top_k: int,
    voting_n: int,
    score_n: int,
    batch_size: int,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    submission_rows, score_rows, voting_rows = [], [], []

    for eval_row, standalone_query, candidates in tqdm(
        zip(eval_rows, standalone_queries, candidates_by_query),
        total=len(eval_rows),
        desc="BGE reranker 결과 생성",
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

        candidate_docs = [
            item.get("rerank_text") or doc_contents[item["doc_index"]]
            for item in candidates
        ]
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
                    "candidate_source": item.get("candidate_source"),
                    "original_dense_score": item.get("original_dense_score"),
                    "original_dense_rank": item.get("original_dense_rank"),
                    "expansion_dense_score": item.get("expansion_dense_score"),
                    "expansion_dense_rank": item.get("expansion_dense_rank"),
                    "expanded_rank": item.get("expanded_rank"),
                    "sparse_score": item.get("sparse_score"),
                    "sparse_rank": item.get("sparse_rank"),
                    "hybrid_candidate_score": item.get("hybrid_candidate_score"),
                    "hybrid_dense_norm": item.get("hybrid_dense_norm"),
                    "hybrid_sparse_norm": item.get("hybrid_sparse_norm"),
                    "match_type": item.get("match_type"),
                    "matched_text": item.get("matched_text"),
                    "rerank_text_source": item.get("rerank_text_source", "original_content"),
                    "rerank_text_chars": len(item.get("rerank_text") or doc_contents[doc_index]),
                }
            )

        # BGE reranker score 동점은 dense rank로 안정적으로 tie-break합니다.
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
                        "bge_rerank_score": item["score"],
                        "dense_score": item["dense_score"],
                        "dense_rank": item["dense_rank"],
                        "candidate_source": item.get("candidate_source"),
                        "original_dense_score": item.get("original_dense_score"),
                        "original_dense_rank": item.get("original_dense_rank"),
                        "expansion_dense_score": item.get("expansion_dense_score"),
                        "expansion_dense_rank": item.get("expansion_dense_rank"),
                        "expanded_rank": item.get("expanded_rank"),
                        "sparse_score": item.get("sparse_score"),
                        "sparse_rank": item.get("sparse_rank"),
                        "hybrid_candidate_score": item.get("hybrid_candidate_score"),
                        "hybrid_dense_norm": item.get("hybrid_dense_norm"),
                        "hybrid_sparse_norm": item.get("hybrid_sparse_norm"),
                        "match_type": item.get("match_type"),
                        "matched_text": item.get("matched_text"),
                        "rerank_text_source": item.get("rerank_text_source"),
                        "rerank_text_chars": item.get("rerank_text_chars"),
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
                    "bge_rerank_score": item["score"],
                    "dense_score": item["dense_score"],
                    "dense_rank": item["dense_rank"],
                    "candidate_source": item.get("candidate_source"),
                    "original_dense_score": item.get("original_dense_score"),
                    "original_dense_rank": item.get("original_dense_rank"),
                    "expansion_dense_score": item.get("expansion_dense_score"),
                    "expansion_dense_rank": item.get("expansion_dense_rank"),
                    "expanded_rank": item.get("expanded_rank"),
                    "sparse_score": item.get("sparse_score"),
                    "sparse_rank": item.get("sparse_rank"),
                    "hybrid_candidate_score": item.get("hybrid_candidate_score"),
                    "hybrid_dense_norm": item.get("hybrid_dense_norm"),
                    "hybrid_sparse_norm": item.get("hybrid_sparse_norm"),
                    "match_type": item.get("match_type"),
                    "matched_text": item.get("matched_text"),
                    "rerank_text_source": item.get("rerank_text_source"),
                    "rerank_text_chars": item.get("rerank_text_chars"),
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
                    "bge_rerank_score": item["score"],
                    "dense_score": item["dense_score"],
                    "dense_rank": item["dense_rank"],
                    "candidate_source": item.get("candidate_source"),
                    "original_dense_score": item.get("original_dense_score"),
                    "original_dense_rank": item.get("original_dense_rank"),
                    "expansion_dense_score": item.get("expansion_dense_score"),
                    "expansion_dense_rank": item.get("expansion_dense_rank"),
                    "expanded_rank": item.get("expanded_rank"),
                    "sparse_score": item.get("sparse_score"),
                    "sparse_rank": item.get("sparse_rank"),
                    "hybrid_candidate_score": item.get("hybrid_candidate_score"),
                    "hybrid_dense_norm": item.get("hybrid_dense_norm"),
                    "hybrid_sparse_norm": item.get("hybrid_sparse_norm"),
                    "match_type": item.get("match_type"),
                    "matched_text": item.get("matched_text"),
                    "rerank_text_source": item.get("rerank_text_source"),
                    "rerank_text_chars": item.get("rerank_text_chars"),
                }
            )

    return submission_rows, score_rows, voting_rows


def write_bge_rerank_scores_csv(path: Path, rows: Sequence[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "eval_id",
        "query",
        "doc_id",
        "score",
        "bge_rerank_score",
        "dense_score",
        "dense_rank",
        "candidate_source",
        "original_dense_score",
        "original_dense_rank",
        "expansion_dense_score",
        "expansion_dense_rank",
        "expanded_rank",
        "sparse_score",
        "sparse_rank",
        "hybrid_candidate_score",
        "hybrid_dense_norm",
        "hybrid_sparse_norm",
        "match_type",
        "matched_text",
        "rerank_text_source",
        "rerank_text_chars",
        "rank",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
