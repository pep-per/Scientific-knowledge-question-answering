# Best + Single Model Variants

기준 best: `results/rank_score_e1_t1_a08_top1fixed_submission.jsonl`

| ID | changed top3 vs best | changed set | top1 changed | changed ids | 판단 |
| --- | ---: | ---: | ---: | --- | --- |
| T3_w015 | 6 | 3 | 0 | `201,238,256,273,304,305` | T3 w0.08과 동일. known manual row 중 best 우세 row(201/238/256)를 포함해 위험. |
| T3_w008 | 6 | 3 | 0 | `201,238,256,273,304,305` | T3 w0.15와 동일. 추가 제출 가치 낮음. |
| E6_w010 | 18 | 12 | 0 | `24,39,49,72,75,95,201,206,211,240,256,266,267,273,278,296,304,305` | best 대비 18 rows 변경. 낮은 단독 점수 후보가 너무 많이 흔들어 위험. |
| E6_w005 | 8 | 6 | 0 | `95,201,256,267,273,296,304,305` | best 대비 8 rows 변경. known manual 기준 best 우세 row가 다수 포함되어 위험. |
| E7_w010 | 3 | 3 | 0 | `25,72,95` | best 대비 3 rows 변경. 25/72는 w005와 같고 95가 추가 변경됨. row 95는 후보가 더 그럴듯할 수 있음. |
| E7_w005 | 2 | 2 | 0 | `25,72` | best 대비 2 rows 변경. row 25는 후보가 더 좋아 보이고, row 72는 판단 어려움. 가장 보수적인 단일 추가 후보. |
| T4_w010 | 11 | 7 | 0 | `21,99,201,206,209,238,256,273,296,304,305` | best 대비 11 rows 변경. T4 점수/포맷 리스크 대비 변경이 큼. |
| T4_w005 | 7 | 4 | 0 | `201,238,256,273,296,304,305` | best 대비 7 rows 변경. known manual 기준 best 우세 row가 포함되어 후순위. |

## Leaderboard Follow-up

아래 네 파일은 public leaderboard에서 모두 현재 best와 같은 MAP `0.9402`, MRR `0.9424`였습니다.

| 파일 | final MAP | final MRR | 해석 |
| --- | ---: | ---: | --- |
| `results/rank_score_best_plus_e6_a08_w010_top1fixed_submission.jsonl` | 0.9000 | 0.9061 | 변경 row가 많았지만 final 개선 없음 |
| `results/rank_score_best_plus_t4_a08_w010_top1fixed_submission.jsonl` | 0.9000 | 0.9061 | T4 추가도 final 개선 없음 |
| `results/rank_score_best_plus_t3_a08_w015_top1fixed_submission.jsonl` | 0.9000 | 0.9061 | T3 추가는 public/final 모두 변화 제한적 |
| `results/rank_score_best_plus_e7_a08_w010_top1fixed_submission.jsonl` | 0.9015 | 0.9061 | 단일 추가 후보 중 final MAP만 소폭 우세 |

회고:

- E7 w0.10은 best 대비 3개 row만 바꿨고, 그중 일부가 final MAP를 약간 올렸을 가능성이 큽니다.
- 모든 파일의 final MRR이 같았으므로 top1 fixed 전략은 first relevant rank 개선에는 거의 기여하지 못했습니다.
- 단일 후보를 낮은 weight로 추가하는 방식은 public 안정성은 좋지만, 큰 점수 상승을 기대하기 어렵습니다.
