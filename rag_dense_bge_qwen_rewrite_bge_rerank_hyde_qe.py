import argparse
import gc
from pathlib import Path

import numpy as np
import torch

from bge_rerank import (
    BgeReranker,
    VllmBgeReranker,
    build_bge_reranked_outputs,
    write_bge_rerank_scores_csv,
)
from bge_retrieval import BgeDenseRetriever
from dense_retrieval import load_or_build_doc_embeddings
from hyde_qe import build_hyde_qe_queries
from query_expansion_retrieval import (
    build_original_expansion_union_candidates,
    flatten_expansion_queries,
)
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
    hyde_qe_model = "Qwen/Qwen3-8B"
    reranker_model = "BAAI/bge-reranker-v2-m3"

    parser = argparse.ArgumentParser(
        description="E1 + HyDE/QE query-side union + BGE reranker"
    )
    parser.add_argument("--model-name", default=embedding_model)
    parser.add_argument("--qwen-rewrite-model-name", default=rewrite_model)
    parser.add_argument("--hyde-qe-model-name", default=hyde_qe_model)
    parser.add_argument("--reranker-model-name", default=reranker_model)
    parser.add_argument("--documents-path", type=Path, default=DATA_DIR / "documents.jsonl")
    parser.add_argument("--eval-path", type=Path, default=DATA_DIR / "eval.jsonl")
    parser.add_argument(
        "--output-path",
        type=Path,
        default=BASE_DIR / "results/dense_bge_qwen_rewrite_bge_rerank_hyde_qe_union_submission.jsonl",
    )
    parser.add_argument(
        "--scores-path",
        type=Path,
        default=BASE_DIR / "results/dense_bge_qwen_rewrite_bge_rerank_hyde_qe_union_scores.csv",
    )
    parser.add_argument("--doc-embeddings-path", type=Path, default=None)
    parser.add_argument("--rewrite-cache-path", type=Path, default=None)
    parser.add_argument("--hyde-qe-cache-path", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--original-candidate-n", type=int, default=100)
    parser.add_argument("--expansion-candidate-n", type=int, default=20)
    parser.add_argument("--max-candidates", type=int, default=220)
    parser.add_argument("--voting-n", type=int, default=100)
    parser.add_argument("--score-n", type=int, default=100)
    parser.add_argument("--qe-count", type=int, default=5)
    parser.add_argument("--dense-batch-size", type=int, default=16)
    parser.add_argument("--reranker-batch-size", type=int, default=16)
    parser.add_argument("--dense-max-length", type=int, default=8192)
    parser.add_argument("--qwen-rewrite-max-length", type=int, default=4096)
    parser.add_argument("--qwen-rewrite-max-new-tokens", type=int, default=96)
    parser.add_argument("--hyde-qe-max-length", type=int, default=4096)
    parser.add_argument("--hyde-qe-max-new-tokens", type=int, default=256)
    parser.add_argument("--reranker-max-length", type=int, default=1024)
    parser.add_argument("--pooling", choices=["cls", "mean"], default="cls")
    parser.add_argument("--query-instruction", default="")
    parser.add_argument("--qwen-rewrite-backend", choices=["transformers", "vllm"], default="transformers")
    parser.add_argument("--hyde-qe-backend", choices=["transformers", "vllm"], default="transformers")
    parser.add_argument("--bge-reranker-backend", choices=["transformers", "vllm"], default="transformers")
    parser.add_argument("--qwen-rewrite-vllm-dtype", default="float16")
    parser.add_argument("--qwen-rewrite-vllm-tensor-parallel-size", type=int, default=1)
    parser.add_argument("--qwen-rewrite-vllm-gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--hyde-qe-vllm-dtype", default="float16")
    parser.add_argument("--hyde-qe-vllm-tensor-parallel-size", type=int, default=1)
    parser.add_argument("--hyde-qe-vllm-gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--hyde-qe-vllm-max-num-seqs", type=int, default=16)
    parser.add_argument("--bge-reranker-vllm-dtype", default="float16")
    parser.add_argument("--bge-reranker-vllm-gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--rewrite-all", action="store_true")
    parser.add_argument("--recompute-rewrite", action="store_true")
    parser.add_argument("--recompute-hyde-qe", action="store_true")
    parser.add_argument("--recompute-doc-embeddings", action="store_true")
    parser.add_argument("--qwen-rewrite-use-flash-attention", action="store_true")
    parser.add_argument("--hyde-qe-use-flash-attention", action="store_true")
    parser.add_argument("--use-flash-attention", action="store_true")
    parser.add_argument("--bge-reranker-no-fp16", action="store_true")
    parser.add_argument("--search-all", action="store_true")

    args = parser.parse_args()
    if args.doc_embeddings_path is None:
        cache_name = f"doc_embeddings_{safe_model_name(args.model_name)}_{args.pooling}.npy"
        args.doc_embeddings_path = BASE_DIR / "results" / cache_name
    if args.rewrite_cache_path is None:
        scope = "all" if args.rewrite_all else "multiturn"
        suffix = "" if args.qwen_rewrite_backend == "transformers" else f"_{args.qwen_rewrite_backend}"
        args.rewrite_cache_path = (
            BASE_DIR
            / f"results/qwen_rewrite_queries_{safe_model_name(args.qwen_rewrite_model_name)}_{scope}{suffix}.jsonl"
        )
    if args.hyde_qe_cache_path is None:
        scope = "allrows" if args.search_all else "searchrows"
        suffix = "" if args.hyde_qe_backend == "transformers" else f"_{args.hyde_qe_backend}"
        args.hyde_qe_cache_path = (
            BASE_DIR
            / f"results/hyde_qe_queries_{safe_model_name(args.hyde_qe_model_name)}_qe{args.qe_count}_{scope}{suffix}.jsonl"
        )
    return args


def main() -> None:
    args = parse_args()
    args.output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"bge_embedding_model_name = {args.model_name}")
    print(f"qwen_rewrite_model_name = {args.qwen_rewrite_model_name}")
    print(f"hyde_qe_model_name = {args.hyde_qe_model_name}")
    print(f"bge_reranker_model_name = {args.reranker_model_name}")
    print(f"output_path = {args.output_path}")
    print(f"original_candidate_n = {args.original_candidate_n}")
    print(f"expansion_candidate_n = {args.expansion_candidate_n}")
    print(f"max_candidates = {args.max_candidates}")
    print(f"qe_count = {args.qe_count}")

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
    hyde_qe_rows = build_hyde_qe_queries(
        eval_rows=eval_rows,
        standalone_queries=standalone_queries,
        model_name=args.hyde_qe_model_name,
        qe_count=args.qe_count,
        max_length=args.hyde_qe_max_length,
        max_new_tokens=args.hyde_qe_max_new_tokens,
        use_flash_attention=args.hyde_qe_use_flash_attention,
        cache_path=args.hyde_qe_cache_path,
        recompute=args.recompute_hyde_qe,
        backend=args.hyde_qe_backend,
        search_all=args.search_all,
        vllm_dtype=args.hyde_qe_vllm_dtype,
        vllm_tensor_parallel_size=args.hyde_qe_vllm_tensor_parallel_size,
        vllm_gpu_memory_utilization=args.hyde_qe_vllm_gpu_memory_utilization,
        vllm_max_num_seqs=args.hyde_qe_vllm_max_num_seqs,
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
    original_query_embeddings = dense_retriever.encode_queries(
        standalone_queries,
        batch_size=args.dense_batch_size,
    )
    expansion_queries, expansion_meta_rows = flatten_expansion_queries(
        eval_rows=eval_rows,
        standalone_queries=standalone_queries,
        hyde_qe_rows=hyde_qe_rows,
        search_all=args.search_all,
    )
    if expansion_queries:
        expansion_query_embeddings = dense_retriever.encode_queries(
            expansion_queries,
            batch_size=args.dense_batch_size,
        )
    else:
        expansion_query_embeddings = np.empty((0, doc_embeddings.shape[1]), dtype=np.float32)

    candidates_by_query = build_original_expansion_union_candidates(
        eval_rows=eval_rows,
        standalone_queries=standalone_queries,
        original_query_embeddings=original_query_embeddings,
        expansion_query_embeddings=expansion_query_embeddings,
        expansion_meta_rows=expansion_meta_rows,
        doc_embeddings=doc_embeddings,
        original_candidate_n=args.original_candidate_n,
        expansion_candidate_n=args.expansion_candidate_n,
        max_candidates=args.max_candidates,
        search_all=args.search_all,
    )

    del dense_retriever, doc_embeddings, original_query_embeddings, expansion_query_embeddings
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

    rerank_n = args.max_candidates if args.max_candidates > 0 else args.original_candidate_n
    submission_rows, score_rows, voting_rows = build_bge_reranked_outputs(
        eval_rows=eval_rows,
        standalone_queries=standalone_queries,
        doc_ids=doc_ids,
        doc_contents=doc_contents,
        candidates_by_query=candidates_by_query,
        reranker=reranker,
        top_k=args.top_k,
        voting_n=min(args.voting_n, rerank_n),
        score_n=min(args.score_n, rerank_n),
        batch_size=args.reranker_batch_size,
    )

    voting_path = args.output_path.with_name(args.output_path.stem + "_voting.jsonl")
    write_jsonl(args.output_path, submission_rows)
    write_bge_rerank_scores_csv(args.scores_path, score_rows)
    write_jsonl(voting_path, voting_rows)

    print(f"제출 파일: {args.output_path} ({len(submission_rows):,} rows)")
    print(f"점수 확인 파일: {args.scores_path} ({len(score_rows):,} rows)")
    print(f"voting 파일: {voting_path} ({len(voting_rows):,} rows)")
    print(f"HyDE/QE cache: {args.hyde_qe_cache_path}")


if __name__ == "__main__":
    main()
