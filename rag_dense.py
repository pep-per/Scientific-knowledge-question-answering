import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"


def str_to_bool(value: str) -> bool:
    return value.lower() in {"1", "true", "yes", "y"}


def safe_model_name(model_name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in model_name).strip("_").lower()


def load_documents(path: Path) -> Tuple[List[str], List[str]]:
    doc_ids, doc_contents = [], []
    with path.open("r", encoding="utf-8") as f:
        for line in tqdm(f, desc="문서 로딩"):
            doc = json.loads(line)
            doc_ids.append(doc.get("docid") or doc.get("doc_id"))
            doc_contents.append(doc["content"])
    return doc_ids, doc_contents


def load_eval(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def extract_standalone_query(messages: Sequence[Dict]) -> str:
    user_messages = [msg["content"] for msg in messages if msg.get("role") == "user"]
    # LLM 없이 멀티턴을 처리하는 최소 전략입니다.
    # 마지막 발화가 "그 이유"처럼 모호해도 이전 user 발화를 붙이면 dense 검색 쿼리로는 꽤 견딥니다.
    return " ".join(user_messages).strip()


def should_skip_search(query: str) -> bool:
    normalized = query.replace(" ", "")
    for mark in ["?", "!", ".", ",", "…", "~"]:
        normalized = normalized.replace(mark, "")
    casual_patterns = [
        "안녕",
        "반가",
        "고마",
        "기분이좋",
        "즐거웠",
        "신나",
        "우울",
        "힘드",
        "너는누구",
        "너는뭐",
        "너뭘잘해",
        "너잘하는게",
        "똑똑",
        "모르는것",
        "그만얘기",
    ]
    casual_exact = {
        "요새너무힘들다",
        "요새너무힘드네",
        "너무힘들다",
        "힘들다",
        "힘드네",
    }
    # 검색 제외는 과감하게 넓히지 않습니다.
    # 과학 질문을 topk=[]로 만드는 실수가 MAP에 더 치명적이라 확실한 잡담만 제외합니다.
    return normalized in casual_exact or any(pattern in normalized for pattern in casual_patterns)


def last_token_pool(last_hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]

    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[
        torch.arange(batch_size, device=last_hidden_states.device),
        sequence_lengths,
    ]


def get_detailed_instruct(task: str, query: str) -> str:
    return f"Instruct: {task}\nQuery: {query}"


class DenseRetriever:
    def __init__(self, model_name: str, max_length: int, use_flash_attention: bool):
        self.model_name = model_name
        self.max_length = max_length
        self.task_description = "사용자 쿼리가 주어지면 쿼리에 답하는 관련 구절을 검색하세요."

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")

        model_kwargs = {}
        if torch.cuda.is_available():
            model_kwargs["torch_dtype"] = torch.float16
            if torch.cuda.device_count() > 1:
                model_kwargs["device_map"] = "auto"
                self.input_device = torch.device("cuda:0")
            else:
                self.input_device = torch.device("cuda:0")
        else:
            self.input_device = torch.device("cpu")

        if use_flash_attention:
            model_kwargs["attn_implementation"] = "flash_attention_2"

        self.model = AutoModel.from_pretrained(model_name, **model_kwargs)
        if "device_map" not in model_kwargs:
            self.model.to(self.input_device)
        self.model.eval()

    def encode_texts(self, texts: Sequence[str], batch_size: int, desc: str) -> np.ndarray:
        embeddings = []
        batches = [texts[i : i + batch_size] for i in range(0, len(texts), batch_size)]

        for batch in tqdm(batches, desc=desc):
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(self.input_device) for key, value in encoded.items()}

            with torch.no_grad():
                outputs = self.model(**encoded)
                pooled = last_token_pool(outputs.last_hidden_state, encoded["attention_mask"])
                # cosine similarity를 바로 dot product로 계산하기 위해 미리 L2 normalize합니다.
                pooled = F.normalize(pooled, p=2, dim=1)
                embeddings.append(pooled.cpu().float().numpy())

            if self.input_device.type == "cuda":
                torch.cuda.empty_cache()

        return np.vstack(embeddings)

    def encode_queries(self, queries: Sequence[str], batch_size: int) -> np.ndarray:
        formatted_queries = [
            get_detailed_instruct(self.task_description, query)
            for query in queries
        ]
        return self.encode_texts(formatted_queries, batch_size=batch_size, desc="쿼리 임베딩")

    def encode_documents(self, documents: Sequence[str], batch_size: int) -> np.ndarray:
        return self.encode_texts(documents, batch_size=batch_size, desc="문서 임베딩")


def load_or_build_doc_embeddings(
    retriever: DenseRetriever,
    doc_contents: Sequence[str],
    cache_path: Path,
    batch_size: int,
    recompute: bool,
) -> np.ndarray:
    if cache_path.exists() and not recompute:
        print(f"기존 문서 임베딩 사용: {cache_path}")
        return np.load(cache_path)

    print("문서 임베딩 새로 계산")
    doc_embeddings = retriever.encode_documents(doc_contents, batch_size=batch_size)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, doc_embeddings)
    print(f"문서 임베딩 저장: {cache_path}")
    return doc_embeddings


def top_indices(scores: np.ndarray, n: int) -> np.ndarray:
    n = min(n, len(scores))
    candidate_indices = np.argpartition(-scores, n - 1)[:n]
    return candidate_indices[np.argsort(-scores[candidate_indices])]


def write_jsonl(path: Path, rows: Sequence[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_scores_csv(path: Path, rows: Sequence[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["eval_id", "query", "doc_id", "score", "rank"])
        writer.writeheader()
        writer.writerows(rows)


def build_outputs(
    eval_rows: Sequence[Dict],
    doc_ids: Sequence[str],
    doc_contents: Sequence[str],
    query_embeddings: np.ndarray,
    doc_embeddings: np.ndarray,
    top_k: int,
    voting_n: int,
    score_n: int,
    search_all: bool,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    submission_rows, score_rows, voting_rows = [], [], []
    doc_id_to_content = dict(zip(doc_ids, doc_contents))
    if query_embeddings.shape[1] != doc_embeddings.shape[1]:
        raise ValueError(
            "query/document embedding dimension mismatch: "
            f"query={query_embeddings.shape}, doc={doc_embeddings.shape}. "
            "문서 임베딩 캐시가 다른 모델로 만들어졌을 수 있습니다. "
            "--recompute-doc-embeddings를 붙이거나 모델별 doc-embeddings-path를 사용하세요."
        )
    similarities = query_embeddings @ doc_embeddings.T

    for query_idx, eval_row in enumerate(tqdm(eval_rows, desc="결과 생성")):
        eval_id = eval_row["eval_id"]
        standalone_query = extract_standalone_query(eval_row["msg"])

        if not search_all and should_skip_search(standalone_query):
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

        sorted_indices = top_indices(similarities[query_idx], max(top_k, voting_n, score_n))
        top_k_indices = sorted_indices[:top_k]

        topk = [doc_ids[i] for i in top_k_indices]
        references = [
            {
                "score": float(similarities[query_idx, i]),
                "content": doc_id_to_content[doc_ids[i]],
            }
            for i in top_k_indices
        ]
        submission_rows.append(
            {
                "eval_id": eval_id,
                "standalone_query": standalone_query,
                "topk": topk,
                # 생성 LLM 없이 돌리는 dense 실험이므로 answer는 top1 문서 내용으로 채웁니다.
                "answer": references[0]["content"] if references else "",
                "references": references,
            }
        )

        for rank, doc_index in enumerate(sorted_indices[:score_n], start=1):
            score_rows.append(
                {
                    "eval_id": eval_id,
                    "query": standalone_query,
                    "doc_id": doc_ids[doc_index],
                    "score": float(similarities[query_idx, doc_index]),
                    "rank": rank,
                }
            )

        for rank, doc_index in enumerate(sorted_indices[:voting_n], start=1):
            voting_rows.append(
                {
                    "eval_id": eval_id,
                    "item_id": doc_ids[doc_index],
                    "rank": rank,
                    "cosine_similarity": float(similarities[query_idx, doc_index]),
                }
            )

    return submission_rows, score_rows, voting_rows


def parse_args() -> argparse.Namespace:
    default_model = os.getenv("DENSE_MODEL", "Qwen/Qwen3-Embedding-8B")
    parser = argparse.ArgumentParser(description="Dense bi-encoder RAG submission generator")
    parser.add_argument("--model-name", default=default_model)
    parser.add_argument("--documents-path", type=Path, default=DATA_DIR / "documents.jsonl")
    parser.add_argument("--eval-path", type=Path, default=DATA_DIR / "eval.jsonl")
    parser.add_argument("--output-path", type=Path, default=BASE_DIR / "results/dense_submission.jsonl")
    parser.add_argument("--scores-path", type=Path, default=BASE_DIR / "results/dense_scores.csv")
    parser.add_argument("--doc-embeddings-path", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=int(os.getenv("TOP_K", "3")))
    parser.add_argument("--voting-n", type=int, default=int(os.getenv("VOTING_N", "500")))
    parser.add_argument("--score-n", type=int, default=int(os.getenv("SCORE_N", "10")))
    parser.add_argument("--batch-size", type=int, default=int(os.getenv("DENSE_BATCH_SIZE", "16")))
    parser.add_argument("--max-length", type=int, default=int(os.getenv("DENSE_MAX_LENGTH", "8192")))
    parser.add_argument("--recompute-doc-embeddings", action="store_true")
    parser.add_argument("--use-flash-attention", action="store_true")
    parser.add_argument(
        "--search-all",
        action="store_true",
        help="일반대화 필터를 끄고 모든 eval row에 대해 검색합니다.",
    )
    args = parser.parse_args()
    if args.doc_embeddings_path is None:
        # 문서 임베딩은 query rewrite 여부와 무관하지만, 임베딩 모델이 바뀌면 차원/공간이 달라집니다.
        # CLI에서 --model-name을 바꿔도 캐시 경로가 같은 모델명으로 따라가도록 parse 이후에 결정합니다.
        args.doc_embeddings_path = BASE_DIR / f"results/doc_embeddings_{safe_model_name(args.model_name)}.npy"
    return args


def main() -> None:
    args = parse_args()
    args.output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"model_name = {args.model_name}")
    print(f"documents_path = {args.documents_path}")
    print(f"eval_path = {args.eval_path}")
    print(f"output_path = {args.output_path}")

    doc_ids, doc_contents = load_documents(args.documents_path)
    eval_rows = load_eval(args.eval_path)
    queries = [extract_standalone_query(row["msg"]) for row in eval_rows]

    retriever = DenseRetriever(
        model_name=args.model_name,
        max_length=args.max_length,
        use_flash_attention=args.use_flash_attention,
    )
    doc_embeddings = load_or_build_doc_embeddings(
        retriever=retriever,
        doc_contents=doc_contents,
        cache_path=args.doc_embeddings_path,
        batch_size=args.batch_size,
        recompute=args.recompute_doc_embeddings,
    )
    query_embeddings = retriever.encode_queries(queries, batch_size=args.batch_size)

    submission_rows, score_rows, voting_rows = build_outputs(
        eval_rows=eval_rows,
        doc_ids=doc_ids,
        doc_contents=doc_contents,
        query_embeddings=query_embeddings,
        doc_embeddings=doc_embeddings,
        top_k=args.top_k,
        voting_n=args.voting_n,
        score_n=args.score_n,
        search_all=args.search_all,
    )

    voting_path = args.output_path.with_name(args.output_path.stem + "_voting.jsonl")
    write_jsonl(args.output_path, submission_rows)
    write_scores_csv(args.scores_path, score_rows)
    write_jsonl(voting_path, voting_rows)

    print(f"제출 파일: {args.output_path} ({len(submission_rows):,} rows)")
    print(f"점수 확인 파일: {args.scores_path} ({len(score_rows):,} rows)")
    print(f"voting 파일: {voting_path} ({len(voting_rows):,} rows)")


if __name__ == "__main__":
    main()
