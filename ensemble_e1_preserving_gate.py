import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

from ensemble_rank_score_hybrid import DEFAULT_MODELS, SCORE_FIELDS, get_score
from rag_shared import DATA_DIR, fallback_standalone_query, load_eval, write_jsonl


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_ANCHOR_SUBMISSION = BASE_DIR / "results/dense_bge_qwen_rewrite_bge_rerank_vllm_submission.jsonl"
DEFAULT_ANCHOR_VOTING = BASE_DIR / "results/dense_bge_qwen_rewrite_bge_rerank_vllm_submission_voting.jsonl"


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


def load_submission(path: Path) -> Dict[int, Dict]:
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


def build_candidate_inputs(model_ids: Sequence[str], top_n: int, weights: Dict[str, float]) -> List[Dict]:
    model_inputs = []
    for model_id in model_ids:
        if model_id == "E1":
            continue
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


def rows_by_doc(rows: Sequence[Dict]) -> Dict[str, Dict]:
    return {str(row["item_id"]): row for row in rows}


def rrf_piece(weight: float, rank: int, rrf_k: int) -> float:
    return weight / (rrf_k + rank)


def score_margin(rows: Sequence[Dict], rank_a: int, rank_b: int, score_fields: Sequence[str]) -> float | None:
    if len(rows) < max(rank_a, rank_b):
        return None
    try:
        return get_score(rows[rank_a - 1], score_fields) - get_score(rows[rank_b - 1], score_fields)
    except KeyError:
        return None


def find_rank3_replacement(
    eval_id: int,
    anchor_top3: Sequence[str],
    anchor_rows: Sequence[Dict],
    candidate_inputs: Sequence[Dict],
    score_fields: Sequence[str],
    anchor_weight: float,
    rrf_k: int,
    other_top_k: int,
    anchor_max_rank: int,
    min_other_support: int,
    min_rrf_delta: float,
    max_rank3_rank4_margin: float | None,
) -> Dict | None:
    if len(anchor_top3) < 3:
        return None

    if max_rank3_rank4_margin is not None:
        margin = score_margin(anchor_rows, 3, 4, score_fields)
        if margin is not None and margin > max_rank3_rank4_margin:
            return None

    anchor_lookup = rows_by_doc(anchor_rows)
    anchor_ranks = {doc_id: int(row["rank"]) for doc_id, row in anchor_lookup.items()}
    rank3_doc = anchor_top3[2]
    rank3_rrf = rrf_piece(anchor_weight, anchor_ranks.get(rank3_doc, 3), rrf_k)

    for model in candidate_inputs:
        for row in model["rows"].get(eval_id, [])[:other_top_k]:
            if str(row["item_id"]) == rank3_doc:
                rank3_rrf += rrf_piece(float(model["weight"]), int(row["rank"]), rrf_k)

    candidate_docs: Dict[str, Dict] = {}
    for model in candidate_inputs:
        for row in model["rows"].get(eval_id, [])[:other_top_k]:
            doc_id = str(row["item_id"])
            if doc_id in anchor_top3:
                continue
            entry = candidate_docs.setdefault(
                doc_id,
                {
                    "doc_id": doc_id,
                    "other_support": 0,
                    "best_other_rank": int(row["rank"]),
                    "models": {},
                    "rrf": 0.0,
                },
            )
            entry["other_support"] += 1
            entry["best_other_rank"] = min(entry["best_other_rank"], int(row["rank"]))
            entry["models"][model["id"]] = {
                "rank": int(row["rank"]),
                "weight": float(model["weight"]),
            }
            entry["rrf"] += rrf_piece(float(model["weight"]), int(row["rank"]), rrf_k)

    candidates = []
    for doc_id, item in candidate_docs.items():
        anchor_rank = anchor_ranks.get(doc_id)
        if anchor_rank is None or anchor_rank > anchor_max_rank:
            continue
        if item["other_support"] < min_other_support:
            continue
        item["anchor_rank"] = anchor_rank
        item["models"]["E1"] = {"rank": anchor_rank, "weight": anchor_weight}
        item["rrf"] += rrf_piece(anchor_weight, anchor_rank, rrf_k)
        item["rank3_rrf"] = rank3_rrf
        item["rrf_delta"] = item["rrf"] - rank3_rrf
        if item["rrf_delta"] < min_rrf_delta:
            continue
        candidates.append(item)

    if not candidates:
        return None

    candidates.sort(
        key=lambda item: (
            -item["rrf_delta"],
            -item["other_support"],
            item["anchor_rank"],
            item["best_other_rank"],
            item["doc_id"],
        )
    )
    return candidates[0]


def build_outputs(
    eval_rows: Sequence[Dict],
    anchor_submission: Dict[int, Dict],
    anchor_voting: Dict[int, List[Dict]],
    candidate_inputs: Sequence[Dict],
    documents: Dict[str, str],
    score_fields: Sequence[str],
    anchor_weight: float,
    rrf_k: int,
    other_top_k: int,
    anchor_max_rank: int,
    min_other_support: int,
    min_rrf_delta: float,
    max_rank3_rank4_margin: float | None,
) -> tuple[List[Dict], List[Dict], List[Dict]]:
    submission_rows, diagnostic_rows, score_rows = [], [], []

    for eval_row in eval_rows:
        eval_id = int(eval_row["eval_id"])
        source_row = anchor_submission.get(eval_id, {})
        anchor_top3 = list(source_row.get("topk") or [])[:3]
        standalone_query = source_row.get("standalone_query") or fallback_standalone_query(eval_row["msg"])

        if not anchor_top3:
            submission_rows.append({**source_row, "eval_id": eval_id, "topk": []})
            continue

        anchor_rows = anchor_voting.get(eval_id, [])
        replacement = find_rank3_replacement(
            eval_id=eval_id,
            anchor_top3=anchor_top3,
            anchor_rows=anchor_rows,
            candidate_inputs=candidate_inputs,
            score_fields=score_fields,
            anchor_weight=anchor_weight,
            rrf_k=rrf_k,
            other_top_k=other_top_k,
            anchor_max_rank=anchor_max_rank,
            min_other_support=min_other_support,
            min_rrf_delta=min_rrf_delta,
            max_rank3_rank4_margin=max_rank3_rank4_margin,
        )

        topk = list(anchor_top3)
        if replacement:
            old_rank3 = topk[2]
            topk[2] = replacement["doc_id"]
            diagnostic_rows.append(
                {
                    "eval_id": eval_id,
                    "old_rank3": old_rank3,
                    "new_rank3": replacement["doc_id"],
                    "anchor_rank": replacement["anchor_rank"],
                    "other_support": replacement["other_support"],
                    "best_other_rank": replacement["best_other_rank"],
                    "rrf_delta": replacement["rrf_delta"],
                    "models": json.dumps(replacement["models"], ensure_ascii=False),
                }
            )

        references = [
            {
                "score": 1.0 / rank,
                "content": documents.get(doc_id, ""),
            }
            for rank, doc_id in enumerate(topk, start=1)
        ]
        submission_rows.append(
            {
                "eval_id": eval_id,
                "standalone_query": standalone_query,
                "topk": topk,
                "answer": documents.get(topk[0], ""),
                "references": references,
            }
        )

        for rank, doc_id in enumerate(topk, start=1):
            score_rows.append(
                {
                    "eval_id": eval_id,
                    "query": standalone_query,
                    "doc_id": doc_id,
                    "score": 1.0 / rank,
                    "rank": rank,
                }
            )

    return submission_rows, diagnostic_rows, score_rows


def write_csv(path: Path, rows: Iterable[Dict], fieldnames: Sequence[str]) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="E1-preserving gated ensemble. Keeps E1 top1/top2 and only replaces rank3 under strict rules.")
    parser.add_argument("--models", required=True, help="Comma-separated candidate model ids excluding or including E1. Example: E4,T3,T2")
    parser.add_argument("--weight", action="append", default=[], help="Override model weight. Example: --weight T3=0.35")
    parser.add_argument("--anchor-weight", type=float, default=1.0)
    parser.add_argument("--top-n", type=int, default=100)
    parser.add_argument("--other-top-k", type=int, default=5)
    parser.add_argument("--anchor-max-rank", type=int, default=20)
    parser.add_argument("--min-other-support", type=int, default=1)
    parser.add_argument("--min-rrf-delta", type=float, default=0.0)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--max-rank3-rank4-margin", type=float)
    parser.add_argument("--score-fields", default=",".join(SCORE_FIELDS))
    parser.add_argument("--eval-path", type=Path, default=DATA_DIR / "eval.jsonl")
    parser.add_argument("--documents-path", type=Path, default=DATA_DIR / "documents.jsonl")
    parser.add_argument("--anchor-submission", type=Path, default=DEFAULT_ANCHOR_SUBMISSION)
    parser.add_argument("--anchor-voting", type=Path, default=DEFAULT_ANCHOR_VOTING)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--scores-path", type=Path, required=True)
    parser.add_argument("--diagnostics-path", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_ids = [item.strip() for item in args.models.split(",") if item.strip()]
    weights = parse_weights(args.weight)
    score_fields = [item.strip() for item in args.score_fields.split(",") if item.strip()]

    print(f"anchor = E1")
    print(f"candidate_models = {model_ids}")
    print(f"weights = {weights or 'default'}")
    print(f"other_top_k = {args.other_top_k}")
    print(f"anchor_max_rank = {args.anchor_max_rank}")
    print(f"min_other_support = {args.min_other_support}")
    print(f"min_rrf_delta = {args.min_rrf_delta}")

    eval_rows = load_eval(args.eval_path)
    documents = load_documents(args.documents_path)
    anchor_submission = load_submission(args.anchor_submission)
    anchor_voting = grouped_voting_rows(args.anchor_voting, top_n=args.top_n)
    candidate_inputs = build_candidate_inputs(model_ids, top_n=args.top_n, weights=weights)

    submission_rows, diagnostic_rows, score_rows = build_outputs(
        eval_rows=eval_rows,
        anchor_submission=anchor_submission,
        anchor_voting=anchor_voting,
        candidate_inputs=candidate_inputs,
        documents=documents,
        score_fields=score_fields,
        anchor_weight=args.anchor_weight,
        rrf_k=args.rrf_k,
        other_top_k=args.other_top_k,
        anchor_max_rank=args.anchor_max_rank,
        min_other_support=args.min_other_support,
        min_rrf_delta=args.min_rrf_delta,
        max_rank3_rank4_margin=args.max_rank3_rank4_margin,
    )

    write_jsonl(args.output_path, submission_rows)
    write_csv(args.scores_path, score_rows, ["eval_id", "query", "doc_id", "score", "rank"])
    write_csv(
        args.diagnostics_path,
        diagnostic_rows,
        ["eval_id", "old_rank3", "new_rank3", "anchor_rank", "other_support", "best_other_rank", "rrf_delta", "models"],
    )

    skipped = sum(1 for row in submission_rows if not row["topk"])
    print(f"submission 저장: {args.output_path} ({len(submission_rows)} rows, skipped={skipped})")
    print(f"scores 저장: {args.scores_path} ({len(score_rows)} rows)")
    print(f"diagnostics 저장: {args.diagnostics_path} ({len(diagnostic_rows)} replacements)")


if __name__ == "__main__":
    main()
