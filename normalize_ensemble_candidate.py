import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_EVAL_PATH = BASE_DIR.parent / "data/eval.jsonl"
DEFAULT_SKIP_SUMMARY = BASE_DIR / "reports/skip_rows_review_summary.json"


def load_jsonl(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: Iterable[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_eval_rows(eval_path: Path) -> List[Dict]:
    return load_jsonl(eval_path)


def load_skip_ids(path: Path) -> set[int]:
    summary = json.loads(path.read_text(encoding="utf-8"))
    return {int(eval_id) for eval_id in summary["anchor_skip_ids"]}


def last_user_text(msg: List[Dict]) -> str:
    for turn in reversed(msg):
        if turn.get("role") == "user":
            return str(turn.get("content", ""))
    return ""


def submission_from_topk(
    eval_rows: List[Dict],
    topk_by_eval: Dict[int, List[str]],
    skip_ids: set[int],
) -> List[Dict]:
    rows = []
    for eval_row in eval_rows:
        eval_id = int(eval_row["eval_id"])
        topk = [] if eval_id in skip_ids else topk_by_eval.get(eval_id, [])[:3]
        rows.append(
            {
                "eval_id": eval_id,
                "standalone_query": last_user_text(eval_row.get("msg", [])),
                "topk": topk,
                "answer": "",
                "references": [],
            }
        )
    return rows


def normalize_voting_candidate(args: argparse.Namespace) -> None:
    eval_rows = load_eval_rows(args.eval_path)
    skip_ids = load_skip_ids(args.skip_summary)

    grouped: Dict[int, List[Dict]] = defaultdict(list)
    for row in load_jsonl(args.input_voting):
        eval_id = int(row["eval_id"])
        rank = int(row.get("rank", len(grouped[eval_id]) + 1))
        item_id = row.get("item_id") or row.get("doc_id")
        if not item_id:
            continue
        grouped[eval_id].append({**row, "eval_id": eval_id, "rank": rank, "item_id": item_id})

    topk_by_eval = {}
    for eval_id, rows in grouped.items():
        rows.sort(key=lambda row: int(row["rank"]))
        topk_by_eval[eval_id] = [str(row["item_id"]) for row in rows[:3]]

    write_jsonl(args.output_submission, submission_from_topk(eval_rows, topk_by_eval, skip_ids))
    print(f"wrote submission: {args.output_submission}")


def normalize_reranked_docs_candidate(args: argparse.Namespace) -> None:
    eval_rows = load_eval_rows(args.eval_path)
    skip_ids = load_skip_ids(args.skip_summary)
    topk_by_eval: Dict[int, List[str]] = {}
    voting_rows = []

    for row in load_jsonl(args.input_jsonl):
        eval_id = int(row["id"])
        docs = row.get("reranked_docs") or []
        is_science = bool(row.get("is_science", True))
        if eval_id in skip_ids or not is_science:
            topk_by_eval[eval_id] = []
            continue

        topk_by_eval[eval_id] = [str(doc["doc_id"]) for doc in docs[:3] if doc.get("doc_id")]
        for rank, doc in enumerate(docs[: args.max_voting_rows], start=1):
            doc_id = doc.get("doc_id")
            if not doc_id:
                continue
            voting_rows.append(
                {
                    "eval_id": eval_id,
                    "item_id": str(doc_id),
                    "rank": rank,
                    "cosine_similarity": doc.get("cross_score"),
                    "cross_score": doc.get("cross_score"),
                    "bi_score": doc.get("bi_score"),
                }
            )

    write_jsonl(args.output_submission, submission_from_topk(eval_rows, topk_by_eval, skip_ids))
    write_jsonl(args.output_voting, voting_rows)
    print(f"wrote submission: {args.output_submission}")
    print(f"wrote voting: {args.output_voting}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Normalize teammate ensemble artifacts for offline comparison.")
    parser.add_argument("--eval-path", type=Path, default=DEFAULT_EVAL_PATH)
    parser.add_argument("--skip-summary", type=Path, default=DEFAULT_SKIP_SUMMARY)
    subparsers = parser.add_subparsers(dest="mode", required=True)

    voting = subparsers.add_parser("voting")
    voting.add_argument("--input-voting", type=Path, required=True)
    voting.add_argument("--output-submission", type=Path, required=True)

    reranked = subparsers.add_parser("reranked-docs")
    reranked.add_argument("--input-jsonl", type=Path, required=True)
    reranked.add_argument("--output-submission", type=Path, required=True)
    reranked.add_argument("--output-voting", type=Path, required=True)
    reranked.add_argument("--max-voting-rows", type=int, default=100)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "voting":
        normalize_voting_candidate(args)
    elif args.mode == "reranked-docs":
        normalize_reranked_docs_candidate(args)


if __name__ == "__main__":
    main()
