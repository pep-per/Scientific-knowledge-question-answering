import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

from rag_shared import DATA_DIR, fallback_standalone_query, load_eval, write_jsonl


BASE_DIR = Path(__file__).resolve().parent


DEFAULT_MODELS = {
    "E1": {
        "path": "results/dense_bge_qwen_rewrite_bge_rerank_vllm_submission_voting.jsonl",
        "weight": 1.00,
    },
    "E4": {
        "path": "results/dense_bge_qwen_rewrite_bge_rerank_expansion_line_submission_voting.jsonl",
        "weight": 0.15,
    },
    "E6": {
        "path": "results/dense_qwen_rewrite_rerank_skipfix_submission_voting.jsonl",
        "weight": 0.45,
    },
    "E7": {
        "path": "results/dense_bge_qwen_rewrite_rerank_submission_voting.jsonl",
        "weight": 0.35,
    },
    "E8": {
        "path": "results/dense_upstage_rewrite_rerank_skipfix_submission_voting.jsonl",
        "weight": 0.35,
    },
    "T1": {
        "path": "results/ensemble_candidates/best_gpt4o_MAP0.9311_voting.jsonl",
        "weight": 0.60,
    },
    "T2": {
        "path": "results/ensemble_candidates/reranker_routed_submission_maxlen512_voting.jsonl",
        "weight": 0.35,
    },
    "T3": {
        "path": "results/ensemble_candidates/reranker_routed_submission_voting-260527.jsonl",
        "weight": 0.40,
    },
    "T4": {
        "path": "results/ensemble_candidates/normalized/T4_reranker_output_0529_02_voting.jsonl",
        "weight": 0.30,
    },
    "E9": {
        "path": "results/t1_full_qwen_hyde_qe_bge_gemma_submission_voting.jsonl",
        "weight": 0.08,
    },
    "E11": {
        "path": "results/t1_full_hybrid_qwen_hyde_qe_bm25_bge_gemma_skipfix_submission_voting.jsonl",
        "weight": 0.20,
    },
}

PRESETS = {
    "core": ["E1", "E6", "E7", "E8"],
    "core_expansion": ["E1", "E6", "E7", "E8", "E4"],
    "anchor_qwen": ["E1", "E6", "E8"],
    "team": ["E1", "T1", "T2", "T3", "T4"],
    "team_filtered": ["E1", "T2", "T3"],
    "t1_full": ["E1", "E9"],
    "t1_full_hybrid": ["E1", "E11"],
}

SCORE_FIELDS = ("bge_rerank_score", "rerank_score", "score", "cosine_similarity")


def load_jsonl(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_documents(path: Path) -> Dict[str, str]:
    docs = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            doc_id = row.get("docid") or row.get("doc_id")
            docs[doc_id] = row["content"]
    return docs


def load_query_source(path: Path) -> Dict[int, Dict]:
    if not path.exists():
        return {}
    return {int(row["eval_id"]): row for row in load_jsonl(path)}


def load_submission_source(path: Path | None) -> Dict[int, Dict]:
    if path is None or not path.exists():
        return {}
    return {int(row["eval_id"]): row for row in load_jsonl(path)}


def grouped_voting_rows(path: Path, top_n: int) -> Dict[int, List[Dict]]:
    grouped: Dict[int, List[Dict]] = defaultdict(list)
    for row in load_jsonl(path):
        grouped[int(row["eval_id"])].append(row)
    for eval_id, rows in grouped.items():
        rows.sort(key=lambda item: int(item["rank"]))
        grouped[eval_id] = rows[:top_n]
    return dict(grouped)


def parse_weights(values: Sequence[str]) -> Dict[str, float]:
    weights = {}
    for value in values:
        if not value:
            continue
        name, raw_weight = value.split("=", 1)
        weights[name.strip()] = float(raw_weight)
    return weights


def get_score(row: Dict, score_fields: Sequence[str]) -> float:
    for field in score_fields:
        value = row.get(field)
        if value is not None and value != "":
            return float(value)
    raise KeyError(f"No score field found in row: tried {score_fields}")


def minmax_normalize(values: Dict[str, float]) -> Dict[str, float]:
    if not values:
        return {}
    min_value = min(values.values())
    max_value = max(values.values())
    if math.isclose(max_value, min_value):
        return {key: 0.0 for key in values}
    scale = max_value - min_value
    return {key: (value - min_value) / scale for key, value in values.items()}


def normalize_rows_by_score(rows: Sequence[Dict], score_fields: Sequence[str]) -> Dict[str, float]:
    raw_scores = {row["item_id"]: get_score(row, score_fields) for row in rows}
    return minmax_normalize(raw_scores)


def build_model_inputs(
    model_ids: Sequence[str],
    top_n: int,
    weights: Dict[str, float],
) -> List[Dict]:
    model_inputs = []
    for model_id in model_ids:
        if model_id not in DEFAULT_MODELS:
            raise KeyError(f"Unknown model id: {model_id}. Available: {sorted(DEFAULT_MODELS)}")
        config = DEFAULT_MODELS[model_id]
        path = BASE_DIR / config["path"]
        if not path.exists():
            raise FileNotFoundError(path)
        model_inputs.append(
            {
                "id": model_id,
                "path": path,
                "weight": weights.get(model_id, float(config["weight"])),
                "rows": grouped_voting_rows(path, top_n=top_n),
            }
        )
    return model_inputs


def fuse_eval_candidates(
    eval_id: int,
    model_inputs: Sequence[Dict],
    score_fields: Sequence[str],
    rrf_k: int,
    alpha: float,
) -> List[Dict]:
    candidates: Dict[str, Dict] = {}

    for model in model_inputs:
        rows = model["rows"].get(eval_id, [])
        if not rows:
            continue
        normalized_scores = normalize_rows_by_score(rows, score_fields)
        model_id = model["id"]
        weight = float(model["weight"])

        for row in rows:
            doc_id = row["item_id"]
            rank = int(row["rank"])
            raw_score = get_score(row, score_fields)
            entry = candidates.setdefault(
                doc_id,
                {
                    "doc_id": doc_id,
                    "rrf_raw": 0.0,
                    "soft_raw": 0.0,
                    "model_count": 0,
                    "models": {},
                    "best_rank": rank,
                },
            )
            entry["rrf_raw"] += weight / (rrf_k + rank)
            entry["soft_raw"] += weight * normalized_scores.get(doc_id, 0.0)
            entry["model_count"] += 1
            entry["best_rank"] = min(entry["best_rank"], rank)
            entry["models"][model_id] = {
                "rank": rank,
                "raw_score": raw_score,
                "normalized_score": normalized_scores.get(doc_id, 0.0),
                "weight": weight,
            }

    if not candidates:
        return []

    rrf_norm = minmax_normalize({doc_id: item["rrf_raw"] for doc_id, item in candidates.items()})
    soft_norm = minmax_normalize({doc_id: item["soft_raw"] for doc_id, item in candidates.items()})
    fused = []
    for doc_id, item in candidates.items():
        item["rrf_score"] = rrf_norm.get(doc_id, 0.0)
        item["soft_score"] = soft_norm.get(doc_id, 0.0)
        item["final_score"] = alpha * item["rrf_score"] + (1.0 - alpha) * item["soft_score"]
        fused.append(item)

    fused.sort(
        key=lambda item: (
            -item["final_score"],
            -item["rrf_score"],
            -item["soft_score"],
            -item["model_count"],
            item["best_rank"],
            item["doc_id"],
        )
    )
    return fused


def top1_fixed_items(
    eval_id: int,
    fused: Sequence[Dict],
    top1_source: Dict[int, Dict],
    top_k: int,
) -> List[Dict]:
    source_topk = list(top1_source.get(eval_id, {}).get("topk") or [])
    if not source_topk:
        return list(fused[:top_k])

    anchor_doc = source_topk[0]
    by_doc = {item["doc_id"]: item for item in fused}
    fixed: List[Dict] = []
    if anchor_doc in by_doc:
        fixed.append(by_doc[anchor_doc])

    for item in fused:
        if len(fixed) >= top_k:
            break
        if item["doc_id"] != anchor_doc:
            fixed.append(item)

    return fixed[:top_k]


def build_outputs(
    eval_rows: Sequence[Dict],
    model_inputs: Sequence[Dict],
    documents: Dict[str, str],
    query_source: Dict[int, Dict],
    top1_source: Dict[int, Dict],
    score_fields: Sequence[str],
    rrf_k: int,
    alpha: float,
    top_k: int,
    output_n: int,
) -> tuple[List[Dict], List[Dict], List[Dict]]:
    submission_rows, score_rows, voting_rows = [], [], []

    for eval_row in eval_rows:
        eval_id = int(eval_row["eval_id"])
        fused = fuse_eval_candidates(
            eval_id=eval_id,
            model_inputs=model_inputs,
            score_fields=score_fields,
            rrf_k=rrf_k,
            alpha=alpha,
        )
        source_row = query_source.get(eval_id, {})
        standalone_query = source_row.get("standalone_query") or fallback_standalone_query(eval_row["msg"])

        if not fused:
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

        top_items = top1_fixed_items(
            eval_id=eval_id,
            fused=fused,
            top1_source=top1_source,
            top_k=top_k,
        )
        references = []
        for item in top_items:
            content = documents.get(item["doc_id"], "")
            references.append(
                {
                    "score": item["final_score"],
                    "rrf_score": item["rrf_score"],
                    "soft_score": item["soft_score"],
                    "model_count": item["model_count"],
                    "models": item["models"],
                    "content": content,
                }
            )

        submission_rows.append(
            {
                "eval_id": eval_id,
                "standalone_query": standalone_query,
                "topk": [item["doc_id"] for item in top_items],
                "answer": documents.get(top_items[0]["doc_id"], ""),
                "references": references,
            }
        )

        for rank, item in enumerate(fused[:output_n], start=1):
            row = {
                "eval_id": eval_id,
                "item_id": item["doc_id"],
                "rank": rank,
                "final_score": item["final_score"],
                "rrf_score": item["rrf_score"],
                "soft_score": item["soft_score"],
                "rrf_raw": item["rrf_raw"],
                "soft_raw": item["soft_raw"],
                "model_count": item["model_count"],
                "best_rank": item["best_rank"],
                "models": item["models"],
            }
            voting_rows.append(row)
            score_rows.append(
                {
                    "eval_id": eval_id,
                    "query": standalone_query,
                    "doc_id": item["doc_id"],
                    "score": item["final_score"],
                    "rrf_score": item["rrf_score"],
                    "soft_score": item["soft_score"],
                    "model_count": item["model_count"],
                    "rank": rank,
                    "models": json.dumps(item["models"], ensure_ascii=False),
                }
            )

    return submission_rows, score_rows, voting_rows


def write_scores_csv(path: Path, rows: Iterable[Dict]) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "eval_id",
        "query",
        "doc_id",
        "score",
        "rrf_score",
        "soft_score",
        "model_count",
        "rank",
        "models",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rank + score hybrid ensemble for RAG retrieval submissions."
    )
    parser.add_argument("--preset", choices=sorted(PRESETS), default="core")
    parser.add_argument(
        "--models",
        default="",
        help="Comma-separated model ids. Overrides --preset. Example: E1,E6,E8,E4",
    )
    parser.add_argument(
        "--weight",
        action="append",
        default=[],
        help="Override model weight. Can be repeated. Example: --weight E1=1.0 --weight E6=0.45",
    )
    parser.add_argument("--top-n", type=int, default=100)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--output-n", type=int, default=100)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.6,
        help="RRF component weight. 0.6 means 60% rank fusion and 40% normalized score fusion.",
    )
    parser.add_argument(
        "--score-fields",
        default=",".join(SCORE_FIELDS),
        help="Score field priority for soft voting.",
    )
    parser.add_argument("--eval-path", type=Path, default=DATA_DIR / "eval.jsonl")
    parser.add_argument("--documents-path", type=Path, default=DATA_DIR / "documents.jsonl")
    parser.add_argument(
        "--query-source-submission",
        type=Path,
        default=BASE_DIR / "results/dense_bge_qwen_rewrite_bge_rerank_vllm_submission.jsonl",
    )
    parser.add_argument(
        "--top1-source-submission",
        type=Path,
        default=None,
        help="Optional submission whose top1 is restored in the final submission.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=BASE_DIR / "results/ensemble_rank_score_hybrid_core_submission.jsonl",
    )
    parser.add_argument(
        "--scores-path",
        type=Path,
        default=BASE_DIR / "results/ensemble_rank_score_hybrid_core_scores.csv",
    )
    parser.add_argument(
        "--voting-path",
        type=Path,
        default=BASE_DIR / "results/ensemble_rank_score_hybrid_core_submission_voting.jsonl",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.alpha <= 1.0:
        raise ValueError("--alpha must be between 0 and 1")

    model_ids = [item.strip() for item in args.models.split(",") if item.strip()]
    if not model_ids:
        model_ids = PRESETS[args.preset]

    weights = parse_weights(args.weight)
    score_fields = [item.strip() for item in args.score_fields.split(",") if item.strip()]

    print(f"models = {model_ids}")
    print(f"weights = {weights or 'default'}")
    print(f"top_n = {args.top_n}")
    print(f"rrf_k = {args.rrf_k}")
    print(f"alpha = {args.alpha}")
    print(f"score_fields = {score_fields}")
    print(f"top1_source_submission = {args.top1_source_submission or 'none'}")

    eval_rows = load_eval(args.eval_path)
    documents = load_documents(args.documents_path)
    query_source = load_query_source(args.query_source_submission)
    top1_source = load_submission_source(args.top1_source_submission)
    model_inputs = build_model_inputs(model_ids, top_n=args.top_n, weights=weights)

    submission_rows, score_rows, voting_rows = build_outputs(
        eval_rows=eval_rows,
        model_inputs=model_inputs,
        documents=documents,
        query_source=query_source,
        top1_source=top1_source,
        score_fields=score_fields,
        rrf_k=args.rrf_k,
        alpha=args.alpha,
        top_k=args.top_k,
        output_n=args.output_n,
    )

    write_jsonl(args.output_path, submission_rows)
    write_scores_csv(args.scores_path, score_rows)
    write_jsonl(args.voting_path, voting_rows)

    skipped = sum(1 for row in submission_rows if not row["topk"])
    print(f"submission 저장: {args.output_path} ({len(submission_rows)} rows, skipped={skipped})")
    print(f"scores 저장: {args.scores_path} ({len(score_rows)} rows)")
    print(f"voting 저장: {args.voting_path} ({len(voting_rows)} rows)")


if __name__ == "__main__":
    main()
