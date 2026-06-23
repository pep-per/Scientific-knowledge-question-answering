import argparse
import json
from pathlib import Path
from typing import Dict, List

from rag_shared import should_skip_search, write_jsonl


def load_jsonl(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def apply_skip_filter(rows: List[Dict]) -> List[Dict]:
    filtered = []
    for row in rows:
        new_row = dict(row)
        query = new_row.get("standalone_query", "")
        if should_skip_search(query):
            new_row["topk"] = []
            new_row["references"] = []
            new_row["answer"] = "일상 대화로 판단되어 검색을 수행하지 않았습니다."
        filtered.append(new_row)
    return filtered


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply the shared no-search rule to a submission jsonl.")
    parser.add_argument("--input-path", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_jsonl(args.input_path)
    filtered = apply_skip_filter(rows)
    changed = sum(
        (before.get("topk") or []) != (after.get("topk") or [])
        for before, after in zip(rows, filtered)
    )
    write_jsonl(args.output_path, filtered)
    print(f"출력 파일: {args.output_path} ({len(filtered):,} rows)")
    print(f"topk 변경 row: {changed}")


if __name__ == "__main__":
    main()
