import argparse
import json
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_ANCHOR_SUBMISSION = BASE_DIR / "results/dense_bge_qwen_rewrite_bge_rerank_vllm_submission.jsonl"
DEFAULT_ANCHOR_VOTING = BASE_DIR / "results/dense_bge_qwen_rewrite_bge_rerank_vllm_submission_voting.jsonl"
DEFAULT_LOG_PATH = BASE_DIR / "ENSEMBLE_EXPERIMENT_LOG.md"


def load_jsonl(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_submission(path: Path) -> Dict[int, Dict]:
    return {int(row["eval_id"]): row for row in load_jsonl(path)}


def load_voting(path: Path, top_n: int) -> Dict[int, List[Dict]]:
    grouped: Dict[int, List[Dict]] = defaultdict(list)
    for row in load_jsonl(path):
        grouped[int(row["eval_id"])].append(row)

    for eval_id, rows in grouped.items():
        rows.sort(key=lambda row: int(row["rank"]))
        grouped[eval_id] = rows[:top_n]
    return dict(grouped)


def topk(row: Dict, k: int = 3) -> List[str]:
    return list(row.get("topk") or [])[:k]


def compare_submissions(anchor: Dict[int, Dict], candidate: Dict[int, Dict]) -> Dict:
    common = sorted(set(anchor) & set(candidate))
    anchor_skipped = {eval_id for eval_id, row in anchor.items() if not row.get("topk")}
    candidate_skipped = {eval_id for eval_id, row in candidate.items() if not row.get("topk")}

    exact_top3 = 0
    same_top1 = 0
    same_top3_set = 0
    top3_overlaps = []
    changed_eval_ids = []
    top1_changed_eval_ids = []

    for eval_id in common:
        anchor_top3 = topk(anchor[eval_id])
        candidate_top3 = topk(candidate[eval_id])
        if anchor_top3 == candidate_top3:
            exact_top3 += 1
        else:
            changed_eval_ids.append(eval_id)

        anchor_top1 = anchor_top3[:1]
        candidate_top1 = candidate_top3[:1]
        if anchor_top1 == candidate_top1:
            same_top1 += 1
        else:
            top1_changed_eval_ids.append(eval_id)

        if set(anchor_top3) == set(candidate_top3):
            same_top3_set += 1
        top3_overlaps.append(len(set(anchor_top3) & set(candidate_top3)))

    return {
        "anchor_rows": len(anchor),
        "candidate_rows": len(candidate),
        "common_rows": len(common),
        "anchor_skipped": len(anchor_skipped),
        "candidate_skipped": len(candidate_skipped),
        "skip_ids_match": anchor_skipped == candidate_skipped,
        "skip_ids_extra": sorted(candidate_skipped - anchor_skipped),
        "skip_ids_missing": sorted(anchor_skipped - candidate_skipped),
        "exact_top3": exact_top3,
        "same_top1": same_top1,
        "same_top3_set": same_top3_set,
        "changed_top3": len(changed_eval_ids),
        "changed_top1": len(top1_changed_eval_ids),
        "avg_top3_overlap": statistics.mean(top3_overlaps) if top3_overlaps else 0.0,
        "changed_eval_ids": changed_eval_ids,
        "top1_changed_eval_ids": top1_changed_eval_ids,
    }


def summarize_voting(rows_by_eval: Dict[int, List[Dict]]) -> Dict:
    row_counts = [len(rows) for rows in rows_by_eval.values()]
    all_rows = [row for rows in rows_by_eval.values() for row in rows]
    summary = {
        "evals": len(rows_by_eval),
        "rows": sum(row_counts),
        "min_rows_per_eval": min(row_counts) if row_counts else 0,
        "max_rows_per_eval": max(row_counts) if row_counts else 0,
        "score_fields": sorted(
            {
                key
                for row in all_rows[:1000]
                for key in row
                if "score" in key or "similarity" in key
            }
        ),
    }

    for field in ["candidate_source", "match_type", "rerank_text_source"]:
        counts = Counter(str(row.get(field)) for row in all_rows if row.get(field) is not None)
        if counts:
            summary[field] = counts.most_common(10)
    return summary


def compare_voting(anchor: Dict[int, List[Dict]], candidate: Dict[int, List[Dict]]) -> Dict:
    common = sorted(set(anchor) & set(candidate))
    overlaps = []
    exact_order = 0
    exact_set = 0
    candidate_unique_counts = []

    for eval_id in common:
        anchor_ids = [row["item_id"] for row in anchor[eval_id]]
        candidate_ids = [row["item_id"] for row in candidate[eval_id]]
        anchor_set = set(anchor_ids)
        candidate_set = set(candidate_ids)
        overlaps.append(len(anchor_set & candidate_set))
        exact_order += int(anchor_ids == candidate_ids)
        exact_set += int(anchor_set == candidate_set)
        candidate_unique_counts.append(len(candidate_set - anchor_set))

    return {
        "common_evals": len(common),
        "avg_topn_overlap": statistics.mean(overlaps) if overlaps else 0.0,
        "min_topn_overlap": min(overlaps) if overlaps else 0,
        "max_topn_overlap": max(overlaps) if overlaps else 0,
        "exact_order": exact_order,
        "exact_set": exact_set,
        "avg_candidate_unique": statistics.mean(candidate_unique_counts) if candidate_unique_counts else 0.0,
        "max_candidate_unique": max(candidate_unique_counts) if candidate_unique_counts else 0,
    }


def judge_candidate(submission_cmp: Dict | None, voting_cmp: Dict | None, voting_summary: Dict | None) -> Dict:
    reasons = []
    decision = "조건부 추천"
    has_format_or_skip_issue = False

    if submission_cmp:
        if not submission_cmp["skip_ids_match"]:
            has_format_or_skip_issue = True
            decision = "조건부 추천"
            reasons.append(
                "skip row가 anchor와 다릅니다. 일반대화 외 science row가 비었는지 확인하고, E1 포함 앙상블 입력으로만 쓰는 편이 안전합니다."
            )

        if submission_cmp["changed_top1"] > 25:
            decision = "비추천"
            reasons.append(f"top1 변경이 큽니다: {submission_cmp['changed_top1']} rows.")
        elif submission_cmp["changed_top3"] > 120:
            decision = "주의"
            reasons.append(f"top3 변경이 큽니다: {submission_cmp['changed_top3']} rows.")
        elif submission_cmp["changed_top3"] <= 5:
            decision = "후순위"
            reasons.append("top3 변화가 너무 작아 1:1 앙상블 개선 여지가 낮습니다.")
        elif submission_cmp["same_top1"] >= 190 and 10 <= submission_cmp["changed_top3"] <= 80:
            decision = "조건부 추천" if has_format_or_skip_issue else "추천"
            reasons.append("top1은 대부분 보존하면서 top3 diversity가 있습니다.")

    if voting_cmp:
        if voting_cmp["avg_topn_overlap"] >= 98:
            if decision == "추천":
                decision = "조건부 추천"
            elif decision not in {"비추천", "보류", "주의"}:
                decision = "후순위"
            reasons.append("topN 후보 overlap이 매우 높아 중복 가능성이 큽니다.")
        elif 40 <= voting_cmp["avg_topn_overlap"] <= 95:
            if decision not in {"비추천", "보류", "주의"}:
                decision = "조건부 추천" if has_format_or_skip_issue else "추천"
            reasons.append("topN 후보 다양성이 있어 1:1 앙상블 후보로 볼 수 있습니다.")
        elif voting_cmp["avg_topn_overlap"] < 30:
            if decision == "추천":
                decision = "조건부 추천"
            reasons.append("anchor와 후보군 차이가 매우 커 noisy 후보인지 샘플 확인이 필요합니다.")

    if voting_summary:
        if voting_summary["min_rows_per_eval"] != voting_summary["max_rows_per_eval"]:
            reasons.append(
                "eval_id별 후보 row 수가 일정하지 않습니다. soft voting 입력으로 쓰기 전 topN 정렬을 확인하세요."
            )

    if not reasons:
        reasons.append("기본 포맷은 정상이며, leaderboard 1:1 screening 후보로 사용할 수 있습니다.")
    return {"decision": decision, "reasons": reasons}


def format_metric(value) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def markdown_report(
    candidate_id: str,
    model_tech: str,
    candidate_submission: Path | None,
    candidate_voting: Path | None,
    candidate_scores: Path | None,
    submission_cmp: Dict | None,
    voting_summary: Dict | None,
    voting_cmp: Dict | None,
    judgment: Dict,
    note: str,
) -> str:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        f"## {candidate_id}",
        "",
        f"- 기록 시각: `{now}`",
        f"- 모델/기술: {model_tech or 'TODO'}",
    ]
    if candidate_submission:
        lines.append(f"- submission: `{candidate_submission}`")
    if candidate_voting:
        lines.append(f"- voting: `{candidate_voting}`")
    if candidate_scores:
        lines.append(f"- scores: `{candidate_scores}`")
    if note:
        lines.append(f"- 메모: {note}")

    if submission_cmp:
        lines.extend(
            [
                "",
                "### Submission 변화량",
                "",
                "| 항목 | 값 |",
                "| --- | ---: |",
                f"| candidate rows | {submission_cmp['candidate_rows']} |",
                f"| skipped rows | {submission_cmp['candidate_skipped']} |",
                f"| skip ids match anchor | {submission_cmp['skip_ids_match']} |",
                f"| ordered top3 동일 | {submission_cmp['exact_top3']} / {submission_cmp['common_rows']} |",
                f"| top1 동일 | {submission_cmp['same_top1']} / {submission_cmp['common_rows']} |",
                f"| top3 set 동일 | {submission_cmp['same_top3_set']} / {submission_cmp['common_rows']} |",
                f"| changed top3 | {submission_cmp['changed_top3']} |",
                f"| changed top1 | {submission_cmp['changed_top1']} |",
                f"| avg top3 overlap | {submission_cmp['avg_top3_overlap']:.3f} |",
            ]
        )
        if submission_cmp["changed_eval_ids"]:
            sample = ", ".join(map(str, submission_cmp["changed_eval_ids"][:20]))
            lines.append(f"- changed eval_id sample: `{sample}`")

    if voting_summary:
        lines.extend(
            [
                "",
                "### Voting 파일 상태",
                "",
                "| 항목 | 값 |",
                "| --- | ---: |",
                f"| evals | {voting_summary['evals']} |",
                f"| rows | {voting_summary['rows']} |",
                f"| min/max rows per eval | {voting_summary['min_rows_per_eval']} / {voting_summary['max_rows_per_eval']} |",
                f"| score fields | `{', '.join(voting_summary['score_fields'])}` |",
            ]
        )
        for field in ["candidate_source", "match_type", "rerank_text_source"]:
            if field in voting_summary:
                values = ", ".join(f"{name}:{count}" for name, count in voting_summary[field][:6])
                lines.append(f"- {field}: {values}")

    if voting_cmp:
        lines.extend(
            [
                "",
                "### Anchor Voting TopN 비교",
                "",
                "| 항목 | 값 |",
                "| --- | ---: |",
                f"| common evals | {voting_cmp['common_evals']} |",
                f"| avg topN overlap | {voting_cmp['avg_topn_overlap']:.3f} |",
                f"| min/max topN overlap | {voting_cmp['min_topn_overlap']} / {voting_cmp['max_topn_overlap']} |",
                f"| exact order | {voting_cmp['exact_order']} |",
                f"| exact set | {voting_cmp['exact_set']} |",
                f"| avg candidate-only docs | {voting_cmp['avg_candidate_unique']:.3f} |",
            ]
        )

    lines.extend(
        [
            "",
            "### 1:1 앙상블 투입 판단",
            "",
            f"- 판정: **{judgment['decision']}**",
        ]
    )
    for reason in judgment["reasons"]:
        lines.append(f"- 근거: {reason}")
    lines.append("")
    return "\n".join(lines)


def ensure_log_header(path: Path) -> None:
    if path.exists():
        return
    path.write_text(
        "# Ensemble Experiment Log\n\n"
        "팀원 산출물 또는 새 앙상블 후보를 E1 anchor와 비교해 1:1 앙상블 투입 여부를 기록합니다.\n\n"
        "## 판정 기준\n\n"
        "- `추천`: top1은 대부분 유지하면서 top3 또는 top100 후보 다양성이 있음\n"
        "- `조건부 추천`: 후보 다양성은 있으나 변화 폭/중복/포맷을 추가 확인해야 함\n"
        "- `후순위`: E1과 너무 중복되거나 단독 개선 가능성이 낮음\n"
        "- `주의`: top3/top1 변화 폭이 커서 E1을 흔들 위험이 큼\n"
        "- `비추천`: top1 변화가 과도하거나 noisy 후보 가능성이 큼\n"
        "- `보류`: skip row, row 수, 포맷 정렬 등 제출 전 처리 필요\n\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze an ensemble candidate before 1:1 leaderboard screening.")
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--model-tech", default="")
    parser.add_argument("--candidate-submission", type=Path)
    parser.add_argument("--candidate-voting", type=Path)
    parser.add_argument("--candidate-scores", type=Path)
    parser.add_argument("--note", default="")
    parser.add_argument("--anchor-submission", type=Path, default=DEFAULT_ANCHOR_SUBMISSION)
    parser.add_argument("--anchor-voting", type=Path, default=DEFAULT_ANCHOR_VOTING)
    parser.add_argument("--top-n", type=int, default=100)
    parser.add_argument("--append-md", type=Path, default=DEFAULT_LOG_PATH)
    parser.add_argument("--no-append", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.candidate_submission and not args.candidate_voting:
        raise ValueError("Provide at least --candidate-submission or --candidate-voting")

    submission_cmp = None
    voting_summary = None
    voting_cmp = None

    if args.candidate_submission:
        anchor_submission = load_submission(args.anchor_submission)
        candidate_submission = load_submission(args.candidate_submission)
        submission_cmp = compare_submissions(anchor_submission, candidate_submission)

    if args.candidate_voting:
        anchor_voting = load_voting(args.anchor_voting, top_n=args.top_n)
        candidate_voting = load_voting(args.candidate_voting, top_n=args.top_n)
        voting_summary = summarize_voting(candidate_voting)
        voting_cmp = compare_voting(anchor_voting, candidate_voting)

    judgment = judge_candidate(submission_cmp, voting_cmp, voting_summary)
    report = markdown_report(
        candidate_id=args.candidate_id,
        model_tech=args.model_tech,
        candidate_submission=args.candidate_submission,
        candidate_voting=args.candidate_voting,
        candidate_scores=args.candidate_scores,
        submission_cmp=submission_cmp,
        voting_summary=voting_summary,
        voting_cmp=voting_cmp,
        judgment=judgment,
        note=args.note,
    )
    print(report)

    if not args.no_append:
        ensure_log_header(args.append_md)
        with args.append_md.open("a", encoding="utf-8") as f:
            f.write("\n" + report)
        print(f"기록 저장: {args.append_md}")


if __name__ == "__main__":
    main()
