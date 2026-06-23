import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from rag_shared import DATA_DIR, write_jsonl


def load_documents(path: Path) -> Dict[str, str]:
    documents = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            doc_id = doc.get("docid") or doc.get("doc_id")
            documents[doc_id] = doc["content"]
    return documents


def load_submission(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_scores(path: Path) -> Dict[int, List[Dict]]:
    by_eval_id: Dict[int, List[Dict]] = defaultdict(list)
    with path.open("r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row["eval_id"] = int(row["eval_id"])
            row["score"] = float(row["score"])
            row["rerank_score"] = float(row.get("rerank_score") or row["score"])
            row["dense_score"] = float(row["dense_score"])
            row["dense_rank"] = int(row["dense_rank"])
            by_eval_id[row["eval_id"]].append(row)
    return by_eval_id


def build_subset_outputs(
    source_rows: Sequence[Dict],
    scores_by_eval_id: Dict[int, List[Dict]],
    documents: Dict[str, str],
    candidate_n: int,
    top_k: int,
    voting_n: int,
) -> Tuple[List[Dict], List[Dict]]:
    submission_rows, voting_rows = [], []

    for source_row in source_rows:
        eval_id = source_row["eval_id"]
        standalone_query = source_row.get("standalone_query", "")

        # 기존 실행에서 검색 제외된 row는 그대로 topk=[]를 유지합니다.
        # candidate_n만 비교하려는 목적이라 skip-search 정책은 바꾸지 않습니다.
        if not source_row.get("topk"):
            submission_rows.append(source_row)
            continue

        candidates = [
            row for row in scores_by_eval_id.get(eval_id, [])
            if row["dense_rank"] <= candidate_n
        ]
        candidates.sort(key=lambda row: (-row["rerank_score"], row["dense_rank"]))

        top_items = candidates[:top_k]
        submission_rows.append(
            {
                "eval_id": eval_id,
                "standalone_query": standalone_query,
                "topk": [item["doc_id"] for item in top_items],
                "answer": documents.get(top_items[0]["doc_id"], "") if top_items else "",
                "references": [
                    {
                        "score": item["rerank_score"],
                        "dense_score": item["dense_score"],
                        "dense_rank": item["dense_rank"],
                        "content": documents.get(item["doc_id"], ""),
                    }
                    for item in top_items
                ],
            }
        )

        for rank, item in enumerate(candidates[:voting_n], start=1):
            voting_rows.append(
                {
                    "eval_id": eval_id,
                    "item_id": item["doc_id"],
                    "rank": rank,
                    "cosine_similarity": item["rerank_score"],
                    "rerank_score": item["rerank_score"],
                    "dense_score": item["dense_score"],
                    "dense_rank": item["dense_rank"],
                }
            )

    return submission_rows, voting_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create smaller candidate_n submissions from an existing rerank top-N score file."
    )
    parser.add_argument(
        "--source-submission",
        type=Path,
        default=Path("results/dense_upstage_rewrite_rerank_submission.jsonl"),
    )
    parser.add_argument(
        "--scores-path",
        type=Path,
        default=Path("results/dense_upstage_rewrite_rerank_scores.csv"),
    )
    parser.add_argument("--documents-path", type=Path, default=DATA_DIR / "documents.jsonl")
    parser.add_argument("--candidate-n", type=int, required=True)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--voting-n", type=int, default=100)
    parser.add_argument("--output-path", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    documents = load_documents(args.documents_path)
    source_rows = load_submission(args.source_submission)
    scores_by_eval_id = load_scores(args.scores_path)
    submission_rows, voting_rows = build_subset_outputs(
        source_rows=source_rows,
        scores_by_eval_id=scores_by_eval_id,
        documents=documents,
        candidate_n=args.candidate_n,
        top_k=args.top_k,
        voting_n=min(args.voting_n, args.candidate_n),
    )

    voting_path = args.output_path.with_name(args.output_path.stem + "_voting.jsonl")
    write_jsonl(args.output_path, submission_rows)
    write_jsonl(voting_path, voting_rows)
    print(f"제출 파일: {args.output_path} ({len(submission_rows):,} rows)")
    print(f"voting 파일: {voting_path} ({len(voting_rows):,} rows)")


if __name__ == "__main__":
    main()
