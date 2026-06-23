import argparse
import gc
from pathlib import Path

import torch

from bge_retrieval import BgeDenseRetriever
from dense_retrieval import load_or_build_doc_embeddings
from document_expansion import (
    build_expanded_corpus,
    build_expanded_dense_candidates,
    build_qwen_document_expansions,
)
from qwen_rerank import QwenReranker, build_reranked_outputs, write_rerank_scores_csv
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
    expansion_model = "Qwen/Qwen3-8B"
    reranker_model = "Qwen/Qwen3-Reranker-8B"

    parser = argparse.ArgumentParser(
        description="BGE dense retrieval + Qwen query rewrite + document expansion + Qwen reranker"
    )
    parser.add_argument("--model-name", default=embedding_model)
    parser.add_argument("--qwen-rewrite-model-name", default=rewrite_model)
    parser.add_argument("--document-expansion-model-name", default=expansion_model)
    parser.add_argument("--reranker-model-name", default=reranker_model)
    parser.add_argument("--documents-path", type=Path, default=DATA_DIR / "documents.jsonl")
    parser.add_argument("--eval-path", type=Path, default=DATA_DIR / "eval.jsonl")
    parser.add_argument(
        "--output-path",
        type=Path,
        default=BASE_DIR / "results/dense_bge_qwen_rewrite_rerank_expansion_submission.jsonl",
    )
    parser.add_argument(
        "--scores-path",
        type=Path,
        default=BASE_DIR / "results/dense_bge_qwen_rewrite_rerank_expansion_scores.csv",
    )
    parser.add_argument("--doc-embeddings-path", type=Path, default=None)
    parser.add_argument("--rewrite-cache-path", type=Path, default=None)
    parser.add_argument("--expansion-cache-path", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--candidate-n", type=int, default=100)
    parser.add_argument("--voting-n", type=int, default=100)
    parser.add_argument("--score-n", type=int, default=100)
    parser.add_argument("--dense-batch-size", type=int, default=16)
    parser.add_argument("--reranker-batch-size", type=int, default=4)
    parser.add_argument("--dense-max-length", type=int, default=8192)
    parser.add_argument("--qwen-rewrite-max-length", type=int, default=4096)
    parser.add_argument("--qwen-rewrite-max-new-tokens", type=int, default=96)
    parser.add_argument("--document-expansion-max-length", type=int, default=4096)
    parser.add_argument("--document-expansion-max-new-tokens", type=int, default=768)
    parser.add_argument("--document-expansion-batch-size", type=int, default=16)
    parser.add_argument("--expansion-max-items", type=int, default=3)
    parser.add_argument("--expansion-max-chars", type=int, default=700)
    parser.add_argument("--max-expansion-docs", type=int, default=None)
    parser.add_argument("--expansion-raw-candidate-multiplier", type=int, default=10)
    parser.add_argument("--reranker-max-length", type=int, default=8192)
    parser.add_argument("--pooling", choices=["cls", "mean"], default="cls")
    parser.add_argument("--query-instruction", default="")
    parser.add_argument("--qwen-rewrite-backend", choices=["transformers", "vllm"], default="transformers")
    parser.add_argument("--qwen-rewrite-vllm-dtype", default="float16")
    parser.add_argument("--qwen-rewrite-vllm-tensor-parallel-size", type=int, default=1)
    parser.add_argument("--qwen-rewrite-vllm-gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument(
        "--document-expansion-backend",
        choices=["transformers", "vllm"],
        default="transformers",
    )
    parser.add_argument("--document-expansion-vllm-dtype", default="float16")
    parser.add_argument("--document-expansion-vllm-tensor-parallel-size", type=int, default=1)
    parser.add_argument("--document-expansion-vllm-gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--document-expansion-vllm-max-num-seqs", type=int, default=16)
    parser.add_argument("--rewrite-all", action="store_true")
    parser.add_argument("--recompute-rewrite", action="store_true")
    parser.add_argument("--recompute-expansions", action="store_true")
    parser.add_argument("--recompute-doc-embeddings", action="store_true")
    parser.add_argument("--retry-empty-expansions", action="store_true")
    parser.add_argument("--include-expansion-raw-output", action="store_true")
    parser.add_argument("--only-build-expansions", action="store_true")
    parser.add_argument("--skip-expansion-generation", action="store_true")
    parser.add_argument("--qwen-rewrite-use-flash-attention", action="store_true")
    parser.add_argument("--document-expansion-use-flash-attention", action="store_true")
    parser.add_argument("--use-flash-attention", action="store_true")
    parser.add_argument("--reranker-use-flash-attention", action="store_true")
    parser.add_argument("--no-original-documents", action="store_true")
    parser.add_argument("--search-all", action="store_true")

    args = parser.parse_args()
    if args.candidate_n < args.top_k:
        raise ValueError("--candidate-n must be greater than or equal to --top-k")
    if args.expansion_cache_path is None:
        args.expansion_cache_path = (
            BASE_DIR
            / "results"
            / (
                f"doc_expansions_{safe_model_name(args.document_expansion_model_name)}_"
                f"view3_max{args.expansion_max_items}.jsonl"
            )
        )
    if args.doc_embeddings_path is None:
        doc_scope = "all" if args.max_expansion_docs is None else f"docs{args.max_expansion_docs}"
        cache_name = (
            f"doc_embeddings_{safe_model_name(args.model_name)}_{args.pooling}_"
            f"expanded_view3_{safe_model_name(args.document_expansion_model_name)}_"
            f"max{args.expansion_max_items}_{doc_scope}.npy"
        )
        args.doc_embeddings_path = BASE_DIR / "results" / cache_name
    if args.rewrite_cache_path is None:
        scope = "all" if args.rewrite_all else "multiturn"
        backend_suffix = "" if args.qwen_rewrite_backend == "transformers" else f"_{args.qwen_rewrite_backend}"
        args.rewrite_cache_path = (
            BASE_DIR
            / f"results/qwen_rewrite_queries_{safe_model_name(args.qwen_rewrite_model_name)}_{scope}{backend_suffix}.jsonl"
        )
    if args.recompute_expansions:
        args.recompute_doc_embeddings = True
    if args.recompute_expansions and args.skip_expansion_generation:
        raise ValueError("--recompute-expansions and --skip-expansion-generation cannot be used together")
    if args.only_build_expansions and args.skip_expansion_generation:
        raise ValueError("--only-build-expansions and --skip-expansion-generation cannot be used together")
    return args


def main() -> None:
    args = parse_args()
    args.output_path.parent.mkdir(parents=True, exist_ok=True)

    doc_ids, doc_contents = load_documents(args.documents_path)
    expansion_by_doc_index = build_qwen_document_expansions(
        doc_ids=doc_ids,
        doc_contents=doc_contents,
        model_name=args.document_expansion_model_name,
        max_length=args.document_expansion_max_length,
        max_new_tokens=args.document_expansion_max_new_tokens,
        max_items=args.expansion_max_items,
        max_chars=args.expansion_max_chars,
        cache_path=args.expansion_cache_path,
        recompute=args.recompute_expansions,
        max_docs=args.max_expansion_docs,
        backend=args.document_expansion_backend,
        batch_size=args.document_expansion_batch_size,
        use_flash_attention=args.document_expansion_use_flash_attention,
        vllm_dtype=args.document_expansion_vllm_dtype,
        vllm_tensor_parallel_size=args.document_expansion_vllm_tensor_parallel_size,
        vllm_gpu_memory_utilization=args.document_expansion_vllm_gpu_memory_utilization,
        vllm_max_num_seqs=args.document_expansion_vllm_max_num_seqs,
        retry_empty=args.retry_empty_expansions,
        include_raw_output=args.include_expansion_raw_output,
        skip_generation=args.skip_expansion_generation,
    )
    target_count = len(doc_ids) if args.max_expansion_docs is None else min(args.max_expansion_docs, len(doc_ids))
    missing_expansion_indices = [idx for idx in range(target_count) if idx not in expansion_by_doc_index]
    if args.skip_expansion_generation and missing_expansion_indices:
        raise ValueError(
            "expansion cache is missing required docs: "
            f"{missing_expansion_indices[:20]} "
            f"(total {len(missing_expansion_indices)})"
        )
    if args.only_build_expansions:
        non_empty = sum(1 for expansions in expansion_by_doc_index.values() if expansions)
        print(
            "document expansion cache 생성만 수행하고 종료합니다: "
            f"target_docs={target_count:,}, non_empty={non_empty:,}"
        )
        return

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

    expanded_texts, expanded_items = build_expanded_corpus(
        doc_ids=doc_ids,
        doc_contents=doc_contents,
        expansion_by_doc_index=expansion_by_doc_index,
        include_original=not args.no_original_documents,
    )

    dense_retriever = BgeDenseRetriever(
        model_name=args.model_name,
        max_length=args.dense_max_length,
        pooling=args.pooling,
        query_instruction=args.query_instruction,
        use_flash_attention=args.use_flash_attention,
    )
    expanded_embeddings = load_or_build_doc_embeddings(
        retriever=dense_retriever,
        doc_contents=expanded_texts,
        cache_path=args.doc_embeddings_path,
        batch_size=args.dense_batch_size,
        recompute=args.recompute_doc_embeddings,
    )
    query_embeddings = dense_retriever.encode_queries(standalone_queries, batch_size=args.dense_batch_size)
    candidates_by_query, _ = build_expanded_dense_candidates(
        eval_rows=eval_rows,
        standalone_queries=standalone_queries,
        query_embeddings=query_embeddings,
        expanded_embeddings=expanded_embeddings,
        expanded_items=expanded_items,
        candidate_n=args.candidate_n,
        search_all=args.search_all,
        raw_candidate_multiplier=args.expansion_raw_candidate_multiplier,
    )

    del dense_retriever, expanded_embeddings, query_embeddings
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
