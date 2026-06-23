import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

from rag_shared import DATA_DIR, fallback_standalone_query, load_eval, write_jsonl


BASE_DIR = Path(__file__).resolve().parent


def load_jsonl(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_submission(path: Path) -> Dict[int, Dict]:
    return {int(row["eval_id"]): row for row in load_jsonl(path)}


def load_voting(path: Path) -> Dict[int, List[Dict]]:
    grouped: Dict[int, List[Dict]] = {}
    for row in load_jsonl(path):
        grouped.setdefault(int(row["eval_id"]), []).append(row)
    for eval_id, rows in grouped.items():
        rows.sort(key=lambda item: int(item["rank"]))
    return grouped


def parse_support_voting_specs(values: Sequence[str]) -> List[tuple[str, Path]]:
    specs = []
    for raw_value in values:
        if not raw_value:
            continue
        if "=" in raw_value:
            name, raw_path = raw_value.split("=", 1)
            path = Path(raw_path.strip())
        else:
            path = Path(raw_value.strip())
            name = path.stem
        if not path.is_absolute():
            path = BASE_DIR / path
        specs.append((name.strip(), path))
    return specs


def load_support_voting(
    specs: Sequence[tuple[str, Path]],
    support_top_n: int,
) -> Dict[int, Dict[str, Dict[str, int]]]:
    support: Dict[int, Dict[str, Dict[str, int]]] = {}
    for name, path in specs:
        rows = load_voting(path)
        for eval_id, eval_rows in rows.items():
            eval_support = support.setdefault(eval_id, {})
            for row in eval_rows[:support_top_n]:
                eval_support.setdefault(str(row["item_id"]), {})[name] = int(row["rank"])
    return support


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


def row_score(row: Dict) -> float:
    for key in ("bge_rerank_score", "final_score", "score", "cosine_similarity"):
        value = row.get(key)
        if value is not None and value != "":
            return float(value)
    return 0.0


def anchor_margin(anchor_rows: Sequence[Dict], position: int) -> float:
    """E1이 해당 position 후보를 얼마나 강하게 보는지 나타내는 margin.

    position 2는 E1 rank2와 rank3의 차이, position 3은 rank3과 rank4의
    차이를 사용합니다. margin이 크면 E1 순서를 덜 흔드는 쪽이 안전합니다.
    """
    if position == 2 and len(anchor_rows) >= 3:
        return row_score(anchor_rows[1]) - row_score(anchor_rows[2])
    if position == 3 and len(anchor_rows) >= 4:
        return row_score(anchor_rows[2]) - row_score(anchor_rows[3])
    return 0.0


def voting_lookup(rows: Sequence[Dict]) -> Dict[str, Dict]:
    return {str(row["item_id"]): row for row in rows}


def append_unique(target: List[str], doc_id: str | None) -> None:
    if doc_id and doc_id not in target:
        target.append(doc_id)


def support_summary(
    support_lookup: Dict[str, Dict[str, int]],
    doc_id: str | None,
) -> tuple[int, float, str]:
    if not doc_id:
        return 0, 0.0, "{}"
    support_rows = support_lookup.get(str(doc_id), {})
    # Rank-aware support: top ranks matter a little more than tail matches.
    score = sum(1.0 / rank for rank in support_rows.values() if rank > 0)
    return len(support_rows), score, json.dumps(support_rows, ensure_ascii=False, sort_keys=True)


def gated_topk(
    eval_id: int,
    anchor_topk: Sequence[str],
    base_topk: Sequence[str],
    anchor_rows: Sequence[Dict],
    base_rows: Sequence[Dict],
    support_lookup: Dict[str, Dict[str, int]],
    max_anchor_margin: float,
    consensus_min_support: int,
    consensus_score_delta: float,
) -> tuple[List[str], List[Dict]]:
    if not anchor_topk:
        return [], []

    base_lookup = voting_lookup(base_rows)
    selected = [anchor_topk[0]]
    diagnostics: List[Dict] = []

    for position in (2, 3):
        anchor_doc = anchor_topk[position - 1] if len(anchor_topk) >= position else None
        base_doc = base_topk[position - 1] if len(base_topk) >= position else anchor_doc
        chosen_doc = base_doc
        action = "keep_base"
        margin = anchor_margin(anchor_rows, position)
        anchor_support_count, anchor_support_score, anchor_support_models = support_summary(
            support_lookup, anchor_doc
        )
        base_support_count, base_support_score, base_support_models = support_summary(
            support_lookup, base_doc
        )

        if base_doc != anchor_doc and margin > max_anchor_margin:
            if (
                base_support_count >= consensus_min_support
                and base_support_score >= anchor_support_score + consensus_score_delta
            ):
                chosen_doc = base_doc
                action = "keep_base_consensus"
            else:
                chosen_doc = anchor_doc
                action = "restore_anchor"
        elif base_doc == anchor_doc:
            action = "same_as_anchor"

        append_unique(selected, chosen_doc)
        base_row = base_lookup.get(str(base_doc), {})
        diagnostics.append(
            {
                "eval_id": eval_id,
                "position": position,
                "action": action,
                "anchor_doc": anchor_doc,
                "base_doc": base_doc,
                "chosen_doc": chosen_doc,
                "anchor_margin": margin,
                "base_rank": base_row.get("rank"),
                "base_final_score": base_row.get("final_score"),
                "base_rrf_score": base_row.get("rrf_score"),
                "base_soft_score": base_row.get("soft_score"),
                "base_model_count": base_row.get("model_count"),
                "base_models": json.dumps(base_row.get("models", {}), ensure_ascii=False),
                "anchor_support_count": anchor_support_count,
                "anchor_support_score": anchor_support_score,
                "anchor_support_models": anchor_support_models,
                "base_support_count": base_support_count,
                "base_support_score": base_support_score,
                "base_support_models": base_support_models,
            }
        )

    # Reverted rows can create duplicates. Fill with E1 first to preserve the
    # anchor, then with base hybrid candidates if a slot remains.
    for doc_id in anchor_topk:
        if len(selected) >= 3:
            break
        append_unique(selected, doc_id)
    for doc_id in base_topk:
        if len(selected) >= 3:
            break
        append_unique(selected, doc_id)

    return selected[:3], diagnostics


def build_outputs(
    eval_rows: Sequence[Dict],
    anchor_submission: Dict[int, Dict],
    base_submission: Dict[int, Dict],
    anchor_voting: Dict[int, List[Dict]],
    base_voting: Dict[int, List[Dict]],
    support_voting: Dict[int, Dict[str, Dict[str, int]]],
    documents: Dict[str, str],
    max_anchor_margin: float,
    consensus_min_support: int,
    consensus_score_delta: float,
) -> tuple[List[Dict], List[Dict], List[Dict]]:
    submission_rows, score_rows, diagnostic_rows = [], [], []

    for eval_row in eval_rows:
        eval_id = int(eval_row["eval_id"])
        anchor_row = anchor_submission.get(eval_id, {})
        base_row = base_submission.get(eval_id, {})
        anchor_topk = list(anchor_row.get("topk") or [])[:3]
        base_topk = list(base_row.get("topk") or [])[:3]
        standalone_query = (
            base_row.get("standalone_query")
            or anchor_row.get("standalone_query")
            or fallback_standalone_query(eval_row["msg"])
        )

        if not anchor_topk:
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

        topk, diagnostics = gated_topk(
            eval_id=eval_id,
            anchor_topk=anchor_topk,
            base_topk=base_topk or anchor_topk,
            anchor_rows=anchor_voting.get(eval_id, []),
            base_rows=base_voting.get(eval_id, []),
            support_lookup=support_voting.get(eval_id, {}),
            max_anchor_margin=max_anchor_margin,
            consensus_min_support=consensus_min_support,
            consensus_score_delta=consensus_score_delta,
        )
        diagnostic_rows.extend(diagnostics)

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
                "answer": documents.get(topk[0], "") if topk else "",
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

    return submission_rows, score_rows, diagnostic_rows


def write_csv(path: Path, rows: Iterable[Dict], fieldnames: Sequence[str]) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Per-query confidence gating for the current E1+T1 best ensemble."
    )
    parser.add_argument(
        "--anchor-submission",
        type=Path,
        default=BASE_DIR / "results/dense_bge_qwen_rewrite_bge_rerank_vllm_submission.jsonl",
    )
    parser.add_argument(
        "--anchor-voting",
        type=Path,
        default=BASE_DIR / "results/dense_bge_qwen_rewrite_bge_rerank_vllm_submission_voting.jsonl",
    )
    parser.add_argument(
        "--base-submission",
        type=Path,
        default=BASE_DIR / "results/rank_score_e1_t1_a08_top1fixed_submission.jsonl",
    )
    parser.add_argument(
        "--base-voting",
        type=Path,
        default=BASE_DIR / "results/rank_score_e1_t1_a08_submission_voting.jsonl",
    )
    parser.add_argument("--eval-path", type=Path, default=DATA_DIR / "eval.jsonl")
    parser.add_argument("--documents-path", type=Path, default=DATA_DIR / "documents.jsonl")
    parser.add_argument(
        "--max-anchor-margin",
        type=float,
        default=0.05,
        help="Restore E1 slot when E1 rank margin is larger than this value.",
    )
    parser.add_argument(
        "--support-voting",
        action="append",
        default=[],
        help=(
            "Optional support voting file for limited consensus boost. "
            "Use NAME=path and repeat for multiple files."
        ),
    )
    parser.add_argument(
        "--support-top-n",
        type=int,
        default=10,
        help="Use only top-N rows from each support voting file.",
    )
    parser.add_argument(
        "--consensus-min-support",
        type=int,
        default=2,
        help="Keep base candidate despite E1 margin only if at least this many support files contain it.",
    )
    parser.add_argument(
        "--consensus-score-delta",
        type=float,
        default=0.0,
        help="Required rank-aware support score advantage over the E1 candidate.",
    )
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--scores-path", type=Path, required=True)
    parser.add_argument("--diagnostics-path", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"anchor_submission = {args.anchor_submission}")
    print(f"base_submission = {args.base_submission}")
    print(f"max_anchor_margin = {args.max_anchor_margin}")
    print(f"support_voting = {args.support_voting or 'none'}")
    print(f"support_top_n = {args.support_top_n}")
    print(f"consensus_min_support = {args.consensus_min_support}")
    print(f"consensus_score_delta = {args.consensus_score_delta}")

    eval_rows = load_eval(args.eval_path)
    documents = load_documents(args.documents_path)
    anchor_submission = load_submission(args.anchor_submission)
    base_submission = load_submission(args.base_submission)
    anchor_voting = load_voting(args.anchor_voting)
    base_voting = load_voting(args.base_voting)
    support_voting = load_support_voting(
        parse_support_voting_specs(args.support_voting),
        support_top_n=args.support_top_n,
    )

    submission_rows, score_rows, diagnostic_rows = build_outputs(
        eval_rows=eval_rows,
        anchor_submission=anchor_submission,
        base_submission=base_submission,
        anchor_voting=anchor_voting,
        base_voting=base_voting,
        support_voting=support_voting,
        documents=documents,
        max_anchor_margin=args.max_anchor_margin,
        consensus_min_support=args.consensus_min_support,
        consensus_score_delta=args.consensus_score_delta,
    )

    write_jsonl(args.output_path, submission_rows)
    write_csv(args.scores_path, score_rows, ["eval_id", "query", "doc_id", "score", "rank"])
    write_csv(
        args.diagnostics_path,
        diagnostic_rows,
        [
            "eval_id",
            "position",
            "action",
            "anchor_doc",
            "base_doc",
            "chosen_doc",
            "anchor_margin",
            "base_rank",
            "base_final_score",
            "base_rrf_score",
            "base_soft_score",
            "base_model_count",
            "base_models",
            "anchor_support_count",
            "anchor_support_score",
            "anchor_support_models",
            "base_support_count",
            "base_support_score",
            "base_support_models",
        ],
    )

    skipped = sum(1 for row in submission_rows if not row["topk"])
    restored = sum(1 for row in diagnostic_rows if row["action"] == "restore_anchor")
    kept = sum(1 for row in diagnostic_rows if row["action"] == "keep_base")
    consensus_kept = sum(1 for row in diagnostic_rows if row["action"] == "keep_base_consensus")
    print(f"submission 저장: {args.output_path} ({len(submission_rows)} rows, skipped={skipped})")
    print(f"scores 저장: {args.scores_path} ({len(score_rows)} rows)")
    print(f"diagnostics 저장: {args.diagnostics_path} ({len(diagnostic_rows)} slot rows)")
    print(f"restore_anchor slots = {restored}")
    print(f"keep_base changed slots = {kept}")
    print(f"keep_base_consensus slots = {consensus_kept}")


if __name__ == "__main__":
    main()
