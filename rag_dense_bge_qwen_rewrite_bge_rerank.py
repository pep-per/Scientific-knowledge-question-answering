import argparse
import gc
from pathlib import Path

import torch

from bge_rerank import (
    BgeReranker,
    VllmBgeReranker,
    build_bge_reranked_outputs,
    write_bge_rerank_scores_csv,
)
from bge_retrieval import BgeDenseRetriever
from dense_retrieval import load_or_build_doc_embeddings
from qwen_rerank import build_dense_candidates
from qwen_rewrite import build_qwen_rewritten_queries
from rag_shared import (
    BASE_DIR,
    DATA_DIR,
    load_documents,
    load_eval,
    safe_model_name,
    write_jsonl,
)


def parse_args() -> argparse.Namespace:
    embedding_model = "BAAI/bge-m3"
    rewrite_model = "Qwen/Qwen3-8B"
    reranker_model = "BAAI/bge-reranker-v2-m3"

    parser = argparse.ArgumentParser(
        description="BGE dense retrieval + Qwen query rewrite + BGE reranker"
    )
    parser.add_argument("--model-name", default=embedding_model)
    parser.add_argument("--qwen-rewrite-model-name", default=rewrite_model)
    parser.add_argument("--reranker-model-name", default=reranker_model)
    parser.add_argument("--documents-path", type=Path, default=DATA_DIR / "documents.jsonl")
    parser.add_argument("--eval-path", type=Path, default=DATA_DIR / "eval.jsonl")
    parser.add_argument(
        "--output-path",
        type=Path,
        default=BASE_DIR / "results/dense_bge_qwen_rewrite_bge_rerank_submission.jsonl",
    )
    parser.add_argument(
        "--scores-path",
        type=Path,
        default=BASE_DIR / "results/dense_bge_qwen_rewrite_bge_rerank_scores.csv",
    )
    parser.add_argument("--doc-embeddings-path", type=Path, default=None)
    parser.add_argument("--rewrite-cache-path", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--candidate-n", type=int, default=100)
    parser.add_argument("--voting-n", type=int, default=100)
    parser.add_argument("--score-n", type=int, default=100)
    parser.add_argument("--dense-batch-size", type=int, default=16)
    parser.add_argument("--reranker-batch-size", type=int, default=16)
    parser.add_argument("--dense-max-length", type=int, default=8192)
    parser.add_argument("--qwen-rewrite-max-length", type=int, default=4096)
    parser.add_argument("--qwen-rewrite-max-new-tokens", type=int, default=96)
    parser.add_argument("--reranker-max-length", type=int, default=1024)
    parser.add_argument(
        "--pooling",
        choices=["cls", "mean"],
        default="cls",
        help="BGE dense vector pooling 방식입니다. BGE-M3 기본 실험은 cls를 사용합니다.",
    )
    parser.add_argument(
        "--query-instruction",
        default="",
        help="BGE query 앞에 붙일 instruction입니다. BGE-M3 기본 실험은 빈 문자열을 사용합니다.",
    )
    parser.add_argument(
        "--qwen-rewrite-backend",
        choices=["transformers", "vllm"],
        default="transformers",
        help="Qwen standalone query 생성 백엔드입니다.",
    )
    parser.add_argument("--qwen-rewrite-vllm-dtype", default="float16")
    parser.add_argument("--qwen-rewrite-vllm-tensor-parallel-size", type=int, default=1)
    parser.add_argument("--qwen-rewrite-vllm-gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument(
        "--bge-reranker-backend",
        choices=["transformers", "vllm"],
        default="transformers",
        help="BGE reranker 실행 백엔드입니다. vLLM backend는 vLLM pooling/classify 지원 환경에서만 동작합니다.",
    )
    parser.add_argument("--bge-reranker-vllm-dtype", default="float16")
    parser.add_argument("--bge-reranker-vllm-gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--rewrite-all", action="store_true")
    parser.add_argument("--recompute-rewrite", action="store_true")
    parser.add_argument("--recompute-doc-embeddings", action="store_true")
    parser.add_argument("--qwen-rewrite-use-flash-attention", action="store_true")
    parser.add_argument("--use-flash-attention", action="store_true")
    parser.add_argument("--bge-reranker-no-fp16", action="store_true")
    parser.add_argument(
        "--search-all",
        action="store_true",
        help="일반대화 필터를 끄고 모든 eval row에 대해 dense 검색과 rerank를 수행합니다.",
    )

    args = parser.parse_args()
    if args.candidate_n < args.top_k:
        raise ValueError("--candidate-n must be greater than or equal to --top-k")
    if args.doc_embeddings_path is None:
        cache_name = f"doc_embeddings_{safe_model_name(args.model_name)}_{args.pooling}.npy"
        args.doc_embeddings_path = BASE_DIR / "results" / cache_name
    if args.rewrite_cache_path is None:
        scope = "all" if args.rewrite_all else "multiturn"
        backend_suffix = "" if args.qwen_rewrite_backend == "transformers" else f"_{args.qwen_rewrite_backend}"
        args.rewrite_cache_path = (
            BASE_DIR
            / f"results/qwen_rewrite_queries_{safe_model_name(args.qwen_rewrite_model_name)}_{scope}{backend_suffix}.jsonl"
        )
    return args


def main() -> None:
    args = parse_args()
    args.output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"bge_embedding_model_name = {args.model_name}")
    print(f"qwen_rewrite_model_name = {args.qwen_rewrite_model_name}")
    print(f"bge_reranker_model_name = {args.reranker_model_name}")
    print(f"documents_path = {args.documents_path}")
    print(f"eval_path = {args.eval_path}")
    print(f"output_path = {args.output_path}")
    print(f"candidate_n = {args.candidate_n}")
    print(f"pooling = {args.pooling}")
    print(f"rewrite_scope = {'all' if args.rewrite_all else 'multi-turn only'}")
    print(f"qwen_rewrite_backend = {args.qwen_rewrite_backend}")
    print(f"bge_reranker_backend = {args.bge_reranker_backend}")

    doc_ids, doc_contents = load_documents(args.documents_path)
    eval_rows = load_eval(args.eval_path)
    standalone_queries = build_qwen_rewritten_queries(
        eval_rows=eval_rows,
        model_name=args.qwen_rewrite_model_name,
        max_length=args.qwen_rewrite_max_length,
        max_new_tokens=args.qwen_rewrite_max_new_tokens,
        use_flash_attention=args.qwen_rewrite_use_flash_attention,
        rewrite_only_multi_turn=not args.rewrite_all,
        cache_path=args.rewrite_cache_path,
        recompute=args.recompute_rewrite,
        backend=args.qwen_rewrite_backend,
        vllm_dtype=args.qwen_rewrite_vllm_dtype,
        vllm_tensor_parallel_size=args.qwen_rewrite_vllm_tensor_parallel_size,
        vllm_gpu_memory_utilization=args.qwen_rewrite_vllm_gpu_memory_utilization,
    )

    dense_retriever = BgeDenseRetriever(
        model_name=args.model_name,
        max_length=args.dense_max_length,
        pooling=args.pooling,
        query_instruction=args.query_instruction,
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

    del dense_retriever, doc_embeddings, query_embeddings
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if args.bge_reranker_backend == "transformers":
        reranker = BgeReranker(
            model_name=args.reranker_model_name,
            max_length=args.reranker_max_length,
            use_fp16=not args.bge_reranker_no_fp16,
        )
    else:
        reranker = VllmBgeReranker(
            model_name=args.reranker_model_name,
            max_length=args.reranker_max_length,
            dtype=args.bge_reranker_vllm_dtype,
            gpu_memory_utilization=args.bge_reranker_vllm_gpu_memory_utilization,
        )

    submission_rows, score_rows, voting_rows = build_bge_reranked_outputs(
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
    write_bge_rerank_scores_csv(args.scores_path, score_rows)
    write_jsonl(voting_path, voting_rows)

    print(f"제출 파일: {args.output_path} ({len(submission_rows):,} rows)")
    print(f"점수 확인 파일: {args.scores_path} ({len(score_rows):,} rows)")
    print(f"voting 파일: {voting_path} ({len(voting_rows):,} rows)")


if __name__ == "__main__":
    main()
