import argparse
import gc
import json
import time
from contextlib import contextmanager
from datetime import datetime, timezone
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
from document_expansion import (
    build_expanded_corpus,
    build_expanded_dense_candidates,
    build_original_expansion_union_candidates,
    build_qwen_document_expansions,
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


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def format_elapsed(seconds: float) -> str:
    minutes, sec = divmod(seconds, 60)
    hours, minutes = divmod(int(minutes), 60)
    if hours:
        return f"{hours}h {minutes}m {sec:.1f}s"
    if minutes:
        return f"{minutes}m {sec:.1f}s"
    return f"{sec:.1f}s"


class StageTimer:
    def __init__(self) -> None:
        self.run_started_at_utc = utc_now()
        self.run_start_perf = time.perf_counter()
        self.stages = []

    @contextmanager
    def stage(self, name: str):
        started_at_utc = utc_now()
        start_perf = time.perf_counter()
        print(f"[timer] {name} 시작: {started_at_utc}")
        try:
            yield
        finally:
            ended_at_utc = utc_now()
            elapsed = time.perf_counter() - start_perf
            self.stages.append(
                {
                    "name": name,
                    "started_at_utc": started_at_utc,
                    "ended_at_utc": ended_at_utc,
                    "elapsed_seconds": round(elapsed, 3),
                    "elapsed_human": format_elapsed(elapsed),
                }
            )
            print(f"[timer] {name} 완료: {format_elapsed(elapsed)}")

    def write(self, path: Path, args: argparse.Namespace, error: str | None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        total_elapsed = time.perf_counter() - self.run_start_perf
        serializable_args = {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        }
        payload = {
            "run_started_at_utc": self.run_started_at_utc,
            "run_ended_at_utc": utc_now(),
            "total_elapsed_seconds": round(total_elapsed, 3),
            "total_elapsed_human": format_elapsed(total_elapsed),
            "status": "failed" if error else "completed",
            "error": error,
            "args": serializable_args,
            "stages": self.stages,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[timer] timing 파일: {path}")


def build_rerank_context_text(matched_text: str, content: str) -> str:
    """Give the reranker the synthetic match signal without dropping the source text."""
    return (
        "검색 보조 view:\n"
        f"{matched_text.strip()}\n\n"
        "원문 content:\n"
        f"{content.strip()}"
    )


def attach_expansion_rerank_context(
    candidates_by_query: list[list[dict]],
    doc_contents: list[str],
    mode: str,
) -> dict:
    """Optionally prepend the matched synthetic view to reranker input.

    Dense retrieval may pull a document because a synthetic expansion matched the
    query, but the reranker previously saw only the original content. This helper
    keeps the original content and adds the expansion view in front for selected
    candidates so the reranker can judge the same bridge signal.
    """
    summary = {
        "mode": mode,
        "updated_candidates": 0,
        "expansion_only_candidates": 0,
        "all_expansion_match_candidates": 0,
    }
    if mode == "none":
        return summary

    for candidates in candidates_by_query:
        for item in candidates:
            match_type = item.get("match_type")
            matched_text = (item.get("matched_text") or "").strip()
            if not matched_text or match_type == "original":
                continue

            candidate_source = item.get("candidate_source")
            is_expansion_only = (
                candidate_source == "expansion"
                or candidate_source is None
            )
            has_expansion_match = candidate_source in {
                "expansion",
                "original+expansion",
                None,
            }
            if is_expansion_only:
                summary["expansion_only_candidates"] += 1
            if has_expansion_match:
                summary["all_expansion_match_candidates"] += 1

            if mode == "expansion-only" and not is_expansion_only:
                continue
            if mode == "all-expansion" and not has_expansion_match:
                continue

            doc_index = int(item["doc_index"])
            item["rerank_text"] = build_rerank_context_text(
                matched_text=matched_text,
                content=doc_contents[doc_index],
            )
            item["rerank_text_source"] = f"{mode}:matched_text_plus_content"
            summary["updated_candidates"] += 1

    return summary


def parse_args() -> argparse.Namespace:
    embedding_model = "BAAI/bge-m3"
    rewrite_model = "Qwen/Qwen3-8B"
    expansion_model = "Qwen/Qwen3-8B"
    reranker_model = "BAAI/bge-reranker-v2-m3"

    parser = argparse.ArgumentParser(
        description="BGE dense retrieval + Qwen query rewrite + document expansion + BGE reranker"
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
        default=BASE_DIR / "results/dense_bge_qwen_rewrite_bge_rerank_expansion_submission.jsonl",
    )
    parser.add_argument(
        "--scores-path",
        type=Path,
        default=BASE_DIR / "results/dense_bge_qwen_rewrite_bge_rerank_expansion_scores.csv",
    )
    parser.add_argument("--doc-embeddings-path", type=Path, default=None)
    parser.add_argument("--original-doc-embeddings-path", type=Path, default=None)
    parser.add_argument("--expansion-doc-embeddings-path", type=Path, default=None)
    parser.add_argument("--rewrite-cache-path", type=Path, default=None)
    parser.add_argument("--expansion-cache-path", type=Path, default=None)
    parser.add_argument("--timings-path", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--candidate-n", type=int, default=100)
    parser.add_argument("--expansion-candidate-n", type=int, default=20)
    parser.add_argument("--voting-n", type=int, default=100)
    parser.add_argument("--score-n", type=int, default=100)
    parser.add_argument("--dense-batch-size", type=int, default=16)
    parser.add_argument("--reranker-batch-size", type=int, default=16)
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
        "--document-expansion-backend",
        choices=["transformers", "vllm"],
        default="transformers",
        help="Document expansion 생성 백엔드입니다. 전체 문서 생성은 vLLM backend를 권장합니다.",
    )
    parser.add_argument("--document-expansion-vllm-dtype", default="float16")
    parser.add_argument("--document-expansion-vllm-tensor-parallel-size", type=int, default=1)
    parser.add_argument("--document-expansion-vllm-gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument(
        "--document-expansion-vllm-max-num-seqs",
        type=int,
        default=16,
        help="vLLM generation warm-up OOM을 피하기 위한 최대 동시 sequence 수입니다.",
    )
    parser.add_argument(
        "--bge-reranker-backend",
        choices=["transformers", "vllm"],
        default="transformers",
        help="BGE reranker 실행 백엔드입니다.",
    )
    parser.add_argument("--bge-reranker-vllm-dtype", default="float16")
    parser.add_argument("--bge-reranker-vllm-gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--rewrite-all", action="store_true")
    parser.add_argument("--recompute-rewrite", action="store_true")
    parser.add_argument("--recompute-expansions", action="store_true")
    parser.add_argument("--recompute-doc-embeddings", action="store_true")
    parser.add_argument(
        "--retry-empty-expansions",
        action="store_true",
        help="기존 cache에서 expansions가 빈 문서는 없는 cache처럼 보고 다시 생성합니다.",
    )
    parser.add_argument(
        "--include-expansion-raw-output",
        action="store_true",
        help="디버깅을 위해 LLM raw output을 expansion cache에 함께 저장합니다.",
    )
    parser.add_argument(
        "--only-build-expansions",
        action="store_true",
        help="document expansion cache만 생성하고 retrieval/rerank는 실행하지 않습니다.",
    )
    parser.add_argument(
        "--skip-expansion-generation",
        action="store_true",
        help="기존 expansion cache만 사용하고 누락된 문서가 있으면 오류를 냅니다.",
    )
    parser.add_argument("--qwen-rewrite-use-flash-attention", action="store_true")
    parser.add_argument("--document-expansion-use-flash-attention", action="store_true")
    parser.add_argument("--use-flash-attention", action="store_true")
    parser.add_argument("--bge-reranker-no-fp16", action="store_true")
    parser.add_argument(
        "--candidate-build-mode",
        choices=["union", "expanded"],
        default="union",
        help=(
            "union은 original dense top-N을 보존하고 expansion top-N을 추가합니다. "
            "expanded는 원문+expansion 전체 corpus에서 바로 top-N을 고릅니다."
        ),
    )
    parser.add_argument(
        "--rerank-expansion-context",
        choices=["none", "expansion-only", "all-expansion"],
        default="none",
        help=(
            "BGE reranker 입력에 synthetic expansion view를 붙일지 정합니다. "
            "none은 기존처럼 원문 content만 사용합니다. "
            "expansion-only는 original topN에 없고 expansion으로만 추가된 후보에만 "
            "matched_text+원문을 사용합니다. "
            "all-expansion은 original+expansion 후보까지 matched_text+원문을 사용합니다."
        ),
    )
    parser.add_argument("--no-original-documents", action="store_true")
    parser.add_argument(
        "--search-all",
        action="store_true",
        help="일반대화 필터를 끄고 모든 eval row에 대해 dense 검색과 rerank를 수행합니다.",
    )

    args = parser.parse_args()
    if args.candidate_n < args.top_k:
        raise ValueError("--candidate-n must be greater than or equal to --top-k")
    if args.expansion_candidate_n < 0:
        raise ValueError("--expansion-candidate-n must be non-negative")
    if args.expansion_raw_candidate_multiplier < 1:
        raise ValueError("--expansion-raw-candidate-multiplier must be positive")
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
    if args.original_doc_embeddings_path is None:
        args.original_doc_embeddings_path = (
            BASE_DIR
            / "results"
            / f"doc_embeddings_{safe_model_name(args.model_name)}_{args.pooling}.npy"
        )
    if args.expansion_doc_embeddings_path is None:
        doc_scope = "all" if args.max_expansion_docs is None else f"docs{args.max_expansion_docs}"
        cache_name = (
            f"doc_embeddings_{safe_model_name(args.model_name)}_{args.pooling}_"
            f"expansion_only_view3_{safe_model_name(args.document_expansion_model_name)}_"
            f"max{args.expansion_max_items}_{doc_scope}.npy"
        )
        args.expansion_doc_embeddings_path = BASE_DIR / "results" / cache_name
    if args.rewrite_cache_path is None:
        scope = "all" if args.rewrite_all else "multiturn"
        backend_suffix = "" if args.qwen_rewrite_backend == "transformers" else f"_{args.qwen_rewrite_backend}"
        args.rewrite_cache_path = (
            BASE_DIR
            / f"results/qwen_rewrite_queries_{safe_model_name(args.qwen_rewrite_model_name)}_{scope}{backend_suffix}.jsonl"
        )
    if args.timings_path is None:
        args.timings_path = args.output_path.with_name(args.output_path.stem + "_timings.json")
    if args.recompute_expansions:
        args.recompute_doc_embeddings = True
    if args.recompute_expansions and args.skip_expansion_generation:
        raise ValueError("--recompute-expansions and --skip-expansion-generation cannot be used together")
    if args.only_build_expansions and args.skip_expansion_generation:
        raise ValueError("--only-build-expansions and --skip-expansion-generation cannot be used together")
    if args.candidate_build_mode == "union" and args.no_original_documents:
        raise ValueError("--no-original-documents cannot be used with --candidate-build-mode union")
    return args


def main() -> None:
    args = parse_args()
    timer = StageTimer()
    run_error = None
    args.output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        print(f"bge_embedding_model_name = {args.model_name}")
        print(f"qwen_rewrite_model_name = {args.qwen_rewrite_model_name}")
        print(f"document_expansion_model_name = {args.document_expansion_model_name}")
        print(f"bge_reranker_model_name = {args.reranker_model_name}")
        print(f"documents_path = {args.documents_path}")
        print(f"eval_path = {args.eval_path}")
        print(f"output_path = {args.output_path}")
        print(f"timings_path = {args.timings_path}")
        print(f"candidate_build_mode = {args.candidate_build_mode}")
        print(f"candidate_n = {args.candidate_n}")
        print(f"expansion_candidate_n = {args.expansion_candidate_n}")
        print(f"pooling = {args.pooling}")
        print(f"expansion_cache_path = {args.expansion_cache_path}")
        print(f"doc_embeddings_path = {args.doc_embeddings_path}")
        print(f"original_doc_embeddings_path = {args.original_doc_embeddings_path}")
        print(f"expansion_doc_embeddings_path = {args.expansion_doc_embeddings_path}")
        print(f"document_expansion_backend = {args.document_expansion_backend}")
        print(f"qwen_rewrite_backend = {args.qwen_rewrite_backend}")
        print(f"bge_reranker_backend = {args.bge_reranker_backend}")
        print(f"rerank_expansion_context = {args.rerank_expansion_context}")

        with timer.stage("load_documents"):
            doc_ids, doc_contents = load_documents(args.documents_path)

        with timer.stage("document_expansion"):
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
        missing_expansion_indices = [
            idx for idx in range(target_count)
            if idx not in expansion_by_doc_index
        ]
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

        with timer.stage("load_eval"):
            eval_rows = load_eval(args.eval_path)

        with timer.stage("query_rewrite"):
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

        with timer.stage("expanded_corpus_build"):
            expanded_texts, expanded_items = build_expanded_corpus(
                doc_ids=doc_ids,
                doc_contents=doc_contents,
                expansion_by_doc_index=expansion_by_doc_index,
                include_original=(
                    not args.no_original_documents
                    if args.candidate_build_mode == "expanded"
                    else False
                ),
            )

        with timer.stage("embedding"):
            dense_retriever = BgeDenseRetriever(
                model_name=args.model_name,
                max_length=args.dense_max_length,
                pooling=args.pooling,
                query_instruction=args.query_instruction,
                use_flash_attention=args.use_flash_attention,
            )
            if args.candidate_build_mode == "union":
                original_embeddings = load_or_build_doc_embeddings(
                    retriever=dense_retriever,
                    doc_contents=doc_contents,
                    cache_path=args.original_doc_embeddings_path,
                    batch_size=args.dense_batch_size,
                    recompute=args.recompute_doc_embeddings,
                )
                expansion_embeddings = load_or_build_doc_embeddings(
                    retriever=dense_retriever,
                    doc_contents=expanded_texts,
                    cache_path=args.expansion_doc_embeddings_path,
                    batch_size=args.dense_batch_size,
                    recompute=args.recompute_doc_embeddings,
                )
            else:
                expanded_embeddings = load_or_build_doc_embeddings(
                    retriever=dense_retriever,
                    doc_contents=expanded_texts,
                    cache_path=args.doc_embeddings_path,
                    batch_size=args.dense_batch_size,
                    recompute=args.recompute_doc_embeddings,
                )
            query_embeddings = dense_retriever.encode_queries(
                standalone_queries,
                batch_size=args.dense_batch_size,
            )

        with timer.stage("dense_candidate_generation"):
            if args.candidate_build_mode == "union":
                candidates_by_query = build_original_expansion_union_candidates(
                    eval_rows=eval_rows,
                    standalone_queries=standalone_queries,
                    doc_contents=doc_contents,
                    query_embeddings=query_embeddings,
                    doc_embeddings=original_embeddings,
                    expansion_embeddings=expansion_embeddings,
                    expansion_items=expanded_items,
                    original_candidate_n=args.candidate_n,
                    expansion_candidate_n=args.expansion_candidate_n,
                    search_all=args.search_all,
                    raw_candidate_multiplier=args.expansion_raw_candidate_multiplier,
                )
            else:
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

        with timer.stage("rerank_context_build"):
            rerank_context_summary = attach_expansion_rerank_context(
                candidates_by_query=candidates_by_query,
                doc_contents=doc_contents,
                mode=args.rerank_expansion_context,
            )
            print(f"rerank_context_summary = {rerank_context_summary}")

        if args.candidate_build_mode == "union":
            del dense_retriever, original_embeddings, expansion_embeddings, query_embeddings
        else:
            del dense_retriever, expanded_embeddings, query_embeddings
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        with timer.stage("reranker_init"):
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

        with timer.stage("rerank"):
            rerank_output_limit = args.candidate_n
            if args.candidate_build_mode == "union":
                rerank_output_limit += args.expansion_candidate_n
            submission_rows, score_rows, voting_rows = build_bge_reranked_outputs(
                eval_rows=eval_rows,
                standalone_queries=standalone_queries,
                doc_ids=doc_ids,
                doc_contents=doc_contents,
                candidates_by_query=candidates_by_query,
                reranker=reranker,
                top_k=args.top_k,
                voting_n=min(args.voting_n, rerank_output_limit),
                score_n=min(args.score_n, rerank_output_limit),
                batch_size=args.reranker_batch_size,
            )

        with timer.stage("write_outputs"):
            voting_path = args.output_path.with_name(args.output_path.stem + "_voting.jsonl")
            write_jsonl(args.output_path, submission_rows)
            write_bge_rerank_scores_csv(args.scores_path, score_rows)
            write_jsonl(voting_path, voting_rows)

            print(f"제출 파일: {args.output_path} ({len(submission_rows):,} rows)")
            print(f"점수 확인 파일: {args.scores_path} ({len(score_rows):,} rows)")
            print(f"voting 파일: {voting_path} ({len(voting_rows):,} rows)")
    except Exception as exc:
        run_error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        timer.write(args.timings_path, args=args, error=run_error)


if __name__ == "__main__":
    main()
