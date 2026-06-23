import argparse
import gc
import os
from pathlib import Path

import torch

from dense_retrieval import DenseRetriever, load_or_build_doc_embeddings
from qwen_rerank import (
    QwenReranker,
    build_dense_candidates,
    build_reranked_outputs,
    write_rerank_scores_csv,
)
from rag_shared import (
    BASE_DIR,
    DATA_DIR,
    load_documents,
    load_eval,
    safe_model_name,
    write_jsonl,
)
from upstage_rewrite import build_rewritten_queries


def parse_args() -> argparse.Namespace:
    dense_model = os.getenv("DENSE_MODEL", "Qwen/Qwen3-Embedding-8B")
    reranker_model = os.getenv("RERANKER_MODEL", "Qwen/Qwen3-Reranker-8B")

    parser = argparse.ArgumentParser(
        description="Dense retrieval + Upstage query rewrite + Qwen reranker"
    )
    parser.add_argument("--model-name", default=dense_model)
    parser.add_argument("--reranker-model-name", default=reranker_model)
    parser.add_argument("--documents-path", type=Path, default=DATA_DIR / "documents.jsonl")
    parser.add_argument("--eval-path", type=Path, default=DATA_DIR / "eval.jsonl")
    parser.add_argument(
        "--output-path",
        type=Path,
        default=BASE_DIR / "results/dense_upstage_rewrite_rerank_submission.jsonl",
    )
    parser.add_argument(
        "--scores-path",
        type=Path,
        default=BASE_DIR / "results/dense_upstage_rewrite_rerank_scores.csv",
    )
    parser.add_argument("--doc-embeddings-path", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=int(os.getenv("TOP_K", "3")))
    parser.add_argument("--candidate-n", type=int, default=int(os.getenv("RERANK_CANDIDATE_N", "100")))
    parser.add_argument("--voting-n", type=int, default=int(os.getenv("RERANK_VOTING_N", "100")))
    parser.add_argument("--score-n", type=int, default=int(os.getenv("RERANK_SCORE_N", "100")))
    parser.add_argument("--dense-batch-size", type=int, default=int(os.getenv("DENSE_BATCH_SIZE", "16")))
    parser.add_argument("--reranker-batch-size", type=int, default=int(os.getenv("RERANKER_BATCH_SIZE", "4")))
    parser.add_argument("--dense-max-length", type=int, default=int(os.getenv("DENSE_MAX_LENGTH", "8192")))
    parser.add_argument("--reranker-max-length", type=int, default=int(os.getenv("RERANKER_MAX_LENGTH", "8192")))
    parser.add_argument("--recompute-doc-embeddings", action="store_true")
    parser.add_argument("--use-flash-attention", action="store_true")
    parser.add_argument("--reranker-use-flash-attention", action="store_true")
    parser.add_argument(
        "--search-all",
        action="store_true",
        help="일반대화 필터를 끄고 모든 eval row에 대해 dense 검색과 rerank를 수행합니다.",
    )

    args = parser.parse_args()
    if args.candidate_n < args.top_k:
        raise ValueError("--candidate-n must be greater than or equal to --top-k")
    if args.doc_embeddings_path is None:
        args.doc_embeddings_path = BASE_DIR / f"results/doc_embeddings_{safe_model_name(args.model_name)}.npy"
    return args


def main() -> None:
    args = parse_args()
    args.output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"dense_model_name = {args.model_name}")
    print(f"reranker_model_name = {args.reranker_model_name}")
    print(f"documents_path = {args.documents_path}")
    print(f"eval_path = {args.eval_path}")
    print(f"output_path = {args.output_path}")
    print(f"candidate_n = {args.candidate_n}")

    doc_ids, doc_contents = load_documents(args.documents_path)
    eval_rows = load_eval(args.eval_path)
    standalone_queries = build_rewritten_queries(eval_rows)

    dense_retriever = DenseRetriever(
        model_name=args.model_name,
        max_length=args.dense_max_length,
        use_flash_attention=args.use_flash_attention,
    )
    doc_embeddings = load_or_build_doc_embeddings(
        retriever=dense_retriever,
        doc_contents=doc_contents,
        cache_path=args.doc_embeddings_path,
        batch_size=args.dense_batch_size,
        recompute=args.recompute_doc_embeddings,
    )
    query_embeddings = dense_retriever.encode_queries(
        standalone_queries,
        batch_size=args.dense_batch_size,
    )
    candidates_by_query, _ = build_dense_candidates(
        eval_rows=eval_rows,
        standalone_queries=standalone_queries,
        query_embeddings=query_embeddings,
        doc_embeddings=doc_embeddings,
        candidate_n=args.candidate_n,
        search_all=args.search_all,
    )

    # 8B dense model과 8B reranker가 동시에 GPU 메모리를 차지하지 않도록 순차 로딩합니다.
    del dense_retriever, doc_embeddings, query_embeddings
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    reranker = QwenReranker(
        model_name=args.reranker_model_name,
        max_length=args.reranker_max_length,
        use_flash_attention=args.reranker_use_flash_attention,
    )
    submission_rows, score_rows, voting_rows = build_reranked_outputs(
        eval_rows=eval_rows,
        standalone_queries=standalone_queries,
        doc_ids=doc_ids,
        doc_contents=doc_contents,
        candidates_by_query=candidates_by_query,
        reranker=reranker,
        top_k=args.top_k,
        voting_n=min(args.voting_n, args.candidate_n),
        score_n=min(args.score_n, args.candidate_n),
        batch_size=args.reranker_batch_size,
    )

    voting_path = args.output_path.with_name(args.output_path.stem + "_voting.jsonl")
    write_jsonl(args.output_path, submission_rows)
    write_rerank_scores_csv(args.scores_path, score_rows)
    write_jsonl(voting_path, voting_rows)

    print(f"제출 파일: {args.output_path} ({len(submission_rows):,} rows)")
    print(f"점수 확인 파일: {args.scores_path} ({len(score_rows):,} rows)")
    print(f"voting 파일: {voting_path} ({len(voting_rows):,} rows)")


if __name__ == "__main__":
    main()
