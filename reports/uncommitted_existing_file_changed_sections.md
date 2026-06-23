# Uncommitted Existing File Changed Sections

이 문서는 현재 `HEAD` 이후 수정된 기존 파일 6개에서 바뀐 부분을 diff 부호 없이 보기 위해 모은 확인용 문서입니다.

## ENSEMBLE_CANDIDATES.md

### 현재 앙상블 결론

현재 best ensemble은 `results/rank_score_e1_t1_a08_top1fixed_submission.jsonl`입니다.

| 항목 | 내용 |
| --- | --- |
| 현재 public best | MAP `0.9402`, MRR `0.9424` |
| 사용 조합 | E1 + T1 |
| 사용 방식 | Rank + score hybrid 후 E1 top1 복원 |
| 핵심 판단 | E1 top1은 유지하고, T1 신호로 top2/top3만 보정할 때 점수가 상승 |
| 폐기/후순위 전략 | RRF-only, rank3-only gate, T1_full 단순 대체 |

의사결정 요약:

- `E1+E6 RRF-only`는 MAP `0.9273`, MRR `0.9288`로 하락했습니다. 약한 후보가 E1 top2/top3를 과하게 밀어낸 것이 원인입니다.
- `E1 gate rank3-only`는 MAP/MRR이 E1과 같았습니다. rank3만 바꾸는 방식은 너무 보수적이었습니다.
- `E1+T1 raw rank+score`는 MAP `0.9311`, MRR `0.9333`으로 하락했습니다. top1을 4개 바꾼 것이 손실로 이어졌습니다.
- `E1+T1 top1fixed`는 MAP `0.9402`, MRR `0.9424`로 상승했습니다. 이후 기본 전략은 `E1 top1 fixed + top2/top3 보정`입니다.
- `T1_full`과 `E11`은 T1을 대체하지 못했습니다. 낮은 weight diversity 후보로만 유지합니다.
- `conf_gate_e1_t1_a08_m002/m005/m008`은 수동 판정에서 현재 best보다 불리한 변경이 더 많았습니다. 그대로 제출하지 않고, gate 조건을 다시 설계한 뒤 재평가합니다.
- 제한적 Consensus boost는 support 모델 선택이 중요했습니다. T2/E12를 섞은 초기 후보는 현재 best 개선 근거가 약했지만, T2를 제외하고 T3/E6/E7/T4만 support로 쓴 보수 후보는 best 대비 2개 row만 바꾸며 수동 판정상 두 row 모두 gate 쪽이 더 적절했습니다.
- 다음 제출 후보 1순위는 `results/conf_gate_cons_t3e6e7t4_e1_t1_a08_m008_s2_top5_d0_submission.jsonl`입니다. `m010` 버전도 top3가 동일하므로 둘 중 하나만 제출합니다.
- `results/rank_score_best_plus_e7_a08_w010_top1fixed_submission.jsonl`은 best와 동점이었습니다. E7 w0.05는 w0.10의 subset이라 제출 우선순위를 낮춥니다.
- Best + 단일 후보 추가 실험은 public에서 모두 best와 동점이었습니다. final에서는 E7 w0.10만 MAP가 `+0.0015` 높았지만 MRR은 같았습니다.
- `results/rrf_e1_e6_submission.jsonl`은 public MAP/MRR `0.9273 / 0.9288`로 낮았지만 final MAP/MRR은 `0.9091 / 0.9152`였습니다. public에서 손실이 컸던 aggressive diversity가 final subset에서는 일부 query를 구제한 사례입니다.
- 이 결과는 E1 고가중치 + top1 fixed가 public 하락 방어에는 강했지만, final에서 큰 폭의 MAP/MRR 개선을 만들기에는 너무 보수적이었다는 신호입니다.
- 다음 개선은 단순 후보 추가보다, top1/top2를 바꿀 수 있는 엄격한 rescue gate를 별도 트랙으로 두고 public 리스크를 관리하는 쪽이 낫습니다.

### 현재 Best Ensemble

`results/rank_score_e1_t1_a08_top1fixed_submission.jsonl`이 public MAP `0.9402`, MRR `0.9424`로 현재 최고입니다.

구성:

- E1: BGE-M3 + Qwen rewrite + BGE reranker
- T1: Qwen3-Embedding-8B + bge-reranker-v2-gemma + HyDE + QE
- 방식: Rank + score hybrid
- 후처리: E1 top1 고정, top2/top3만 앙상블 결과 사용

의미:

- T1은 E1 top1을 대체하기에는 위험했지만, E1 top2/top3 보완에는 효과가 있었습니다.
- 이후 앙상블은 public 안정성을 위해 `top1 fixed`를 기본 정책으로 두되, final 개선을 노리는 별도 실험에서는 엄격한 조건 아래 top1/top2 교체도 허용해야 합니다.
- `results/rank_score_e1_t1_a07_top1fixed_submission.jsonl`은 아직 리더보드 미평가입니다. 이전에 MAP `0.9356`, MRR `0.9394`로 기록했던 것은 `rank_score_e1_t3_a07_top1fixed` 제출을 착각한 것이므로, T1 a07 결과로 해석하면 안 됩니다.
- T1 a07은 a08보다 changed top3가 훨씬 커 상승 가능성과 하락 리스크가 모두 있어, 제출 횟수가 적을 때는 자동 우선순위 후보로 두지 않습니다.

### Single Candidate Addition Final Memo

현재 best에 E6/T4/T3/E7을 낮은 weight로 추가한 파일들은 public에서는 모두 best와 동점이었습니다.

| 파일 | public MAP | public MRR | final MAP | final MRR | best 대비 changed top3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `results/rank_score_best_plus_e6_a08_w010_top1fixed_submission.jsonl` | 0.9402 | 0.9424 | 0.9000 | 0.9061 | 18 |
| `results/rank_score_best_plus_t4_a08_w010_top1fixed_submission.jsonl` | 0.9402 | 0.9424 | 0.9000 | 0.9061 | 11 |
| `results/rank_score_best_plus_t3_a08_w015_top1fixed_submission.jsonl` | 0.9402 | 0.9424 | 0.9000 | 0.9061 | 6 |
| `results/rank_score_best_plus_e7_a08_w010_top1fixed_submission.jsonl` | 0.9402 | 0.9424 | 0.9015 | 0.9061 | 3 |

해석:

- E7 w0.10만 final MAP가 약간 높았습니다. best 대비 3개 row만 바꿨고, 그중 일부가 final에서 AP를 개선했을 가능성이 큽니다.
- 네 파일 모두 final MRR이 같았습니다. top1 fixed 때문에 first relevant rank를 바꾸지 못한 것으로 봅니다.
- 변경 row 수가 많다고 점수가 오르는 것은 아니며, E6/T4/T3는 더 많이 바꿨지만 final MAP를 올리지 못했습니다.
- 반대로 RRF E1+E6처럼 public에서 크게 낮았던 후보가 final에서는 더 좋은 경우도 있었습니다. 이는 public feedback에 맞춘 strategy-level overfitting 가능성을 보여줍니다.
- 향후에는 public 방어용 top1 fixed track과, final 상승을 노리는 공격적 rescue track을 분리해 제출 후보를 만들어야 합니다.

## ENSEMBLE_EXPERIMENT_LOG.md

### 2026-06-03 업데이트

- 아래의 "남은 제출 6회 운영 전략"은 당시 public 제출을 아끼기 위한 안전 전략입니다.
- 이후 best + 단일 후보 추가 실험의 public/final 결과를 보면, public 방어에는 성공했지만 final 개선폭은 제한적이었습니다.
- E6/T4/T3/E7 단일 추가 후보는 public에서 모두 best와 동점이었고, final에서는 E7 w0.10만 MAP `0.9015`로 다른 후보 `0.9000`보다 약간 높았습니다. MRR은 모두 `0.9061`로 같았습니다.
- `results/rrf_e1_e6_submission.jsonl`은 public MAP/MRR `0.9273 / 0.9288`로 낮았지만, final MAP/MRR은 `0.9091 / 0.9152`였습니다. public에서는 손실이 컸던 aggressive diversity가 final subset에서는 일부 query를 rescue한 것으로 해석합니다.
- 결론적으로 `top1 fixed`는 public 안정성을 위해 유지할 가치가 있지만, final 상승을 노리는 제출에서는 엄격한 조건으로 top1/top2 교체를 허용하는 rescue gate를 별도 트랙으로 가져가야 합니다.

## EXPERIMENT_LOG.md

### 앙상블 회고 추가

`dense_bge_qwen_rewrite_bge_rerank_expansion_line_submission.jsonl`은 repaired expansion 대비 MAP `+0.0045`, MRR `+0.0030` 회복했지만, 최고 단일 모델 대비 MAP/MRR이 각각 `-0.0091` 낮습니다.
`dense_bge_qwen_rewrite_bge_rerank_expansion_union20_submission.jsonl`은 최고 단일 모델과 MAP/MRR이 같고, ordered top3도 `220/220` row에서 완전히 동일했습니다.
`rank_score_e1_t1_a08_top1fixed_submission.jsonl`은 최고 단일 모델인 E1 대비 MAP `+0.0046`, MRR `+0.0030` 높아졌습니다. E1 top1을 전부 유지하고 T1의 HyDE/QE/gemma reranker 신호로 top2/top3만 보정한 것이 상승 요인입니다.
앙상블 세부 실험과 final 회고는 `ENSEMBLE_EXPERIMENT_LOG.md`와 `TEAM_ENSEMBLE_REPORT.md`에 따로 정리했습니다.
특히 best에 E6/T4/T3/E7을 낮은 weight로 추가한 실험은 public에서는 모두 best와 동점이었고, final에서는 E7 w0.10만 MAP가 `0.9015`로 다른 단일 추가 후보 `0.9000`보다 약간 높았습니다.
이 결과는 E1 고가중치 + top1 fixed가 public 안정성에는 좋지만, final MRR/큰 MAP 개선을 만들려면 별도 rescue 전략이 필요하다는 회고로 남깁니다.

## README.md

### 앙상블 회고 추가

현재 최고 앙상블인 `rank_score_e1_t1_a08_top1fixed_submission.jsonl`은 위 단일 모델 E1을 anchor로 두고 T1의 HyDE/QE/gemma reranker ranking 신호를 top2/top3에만 반영한 결과입니다. 앙상블 진행 상세는 `TEAM_ENSEMBLE_REPORT.md`, 후보 목록은 `ENSEMBLE_CANDIDATES.md`를 참고합니다.

앙상블 회고상 `top1 fixed`는 public 하락 방어에 효과적이었지만, final MRR/큰 MAP 개선 여지를 제한했습니다.
따라서 이후 실험은 public 안정용 `E1 top1 fixed` track과, 엄격한 조건에서 top1/top2 교체를 허용하는 rescue track을 분리해 관리합니다.

## TEAM_ENSEMBLE_REPORT.md

### 의사결정 요약

이번 앙상블은 제출 결과를 보고 아래처럼 전략을 바꿨습니다.

| 단계 | 제출/분석 결과 | 얻은 결론 | 다음 의사결정 |
| --- | --- | --- | --- |
| E1 단독 0.9356 | 강한 anchor 확보 | E1을 기준으로 삼음 | 모든 후보를 E1과 비교 |
| E1+E6 RRF-only 0.9273 | 다양성 큰 RRF가 하락 | 약한 후보가 E1 top3를 밀어내면 위험 | RRF-only 후순위 |
| E1 gate rank3-only 0.9356 | 하락은 없지만 상승도 없음 | 너무 보수적이면 변화 없음 | top2/top3까지 허용 |
| E1+T1 raw 0.9311 | top1 4개 변경으로 하락 | E1 top1 변경은 위험 | top1fixed 도입 |
| E1+T1 top1fixed 0.9402 | 현재 최고 전체 점수 | T1은 top2/top3 보정에 유효 | `E1 top1 fixed + Rank+score hybrid`를 기본 전략으로 채택 |
| E1+T1_full w020 0.9356 | T1 대체 실패 | T1_full은 T1 상위호환이 아님 | T1 원본 유지, T1_full은 낮은 weight 후보 |
| E11 분석 | sparse 추가 효과 제한적 | T1 hybrid를 충분히 재현하지 못함 | E11은 보조 후보로만 유지 |
| Best + 단일 후보 추가 public 동점 | E6/T4/T3/E7 추가가 모두 public 0.9402 | 너무 보수적인 변경은 public을 움직이지 못함 | final 결과까지 보고 회고 |
| Best + E7 w0.10 final 소폭 상승 | final MAP 0.9015, 나머지 단일 추가는 0.9000 | 적은 row 변경도 final에서 의미가 있을 수 있음 | public 방어 track과 공격적 rescue track을 분리 |
| RRF E1+E6 final 역전 | public 0.9273/0.9288, final 0.9091/0.9152 | public에서 나빴던 aggressive diversity가 final에서는 rescue로 작동 | public 점수만 보고 후보를 폐기하면 위험 |

### 최근 정정 사항

`results/rank_score_e1_t1_a07_top1fixed_submission.jsonl`은 아직 리더보드에서 정확히 평가하지 못했습니다.
이전에 MAP `0.9356`, MRR `0.9394`로 기록했던 제출은 `results/rank_score_e1_t3_a07_top1fixed_submission.jsonl`을 잘못 제출하고 착각한 결과였습니다.

따라서 `T1 a07`은 "하락한 실험"으로 결론내리면 안 됩니다. 다만 a08보다 changed top3가 훨씬 많아서 상승 가능성과 하락 리스크가 모두 큰 후보입니다.
제출 횟수가 적을 때는 자동 우선순위가 아니라, 공격적 rescue 실험 슬롯이 남을 때만 검토합니다.

### 현재 제출/운영 결론

현재 확정 best:

1. `results/rank_score_e1_t1_a08_top1fixed_submission.jsonl`
   - MAP 0.9402 / MRR 0.9424
   - public 기준 현재 최고
   - E1 top1을 모두 유지하고 T1의 HyDE/QE/gemma reranker 신호로 top2/top3만 보정한 파일

Best + 단일 후보 추가 final 결과:

| 파일 | public MAP | public MRR | final MAP | final MRR | best 대비 changed top3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `results/rank_score_best_plus_e6_a08_w010_top1fixed_submission.jsonl` | 0.9402 | 0.9424 | 0.9000 | 0.9061 | 18 |
| `results/rank_score_best_plus_t4_a08_w010_top1fixed_submission.jsonl` | 0.9402 | 0.9424 | 0.9000 | 0.9061 | 11 |
| `results/rank_score_best_plus_t3_a08_w015_top1fixed_submission.jsonl` | 0.9402 | 0.9424 | 0.9000 | 0.9061 | 6 |
| `results/rank_score_best_plus_e7_a08_w010_top1fixed_submission.jsonl` | 0.9402 | 0.9424 | 0.9015 | 0.9061 | 3 |

해석:

- public에서는 단일 후보 추가 4종이 모두 현재 best와 같았습니다.
- final에서는 E7 w0.10만 MAP가 `+0.0015` 높았습니다. 바꾼 row가 3개뿐이므로, 그중 하나 이상이 final에서 AP를 올린 것으로 봅니다.
- 네 파일 모두 final MRR은 같았습니다. top1 fixed 때문에 first relevant rank를 바꿀 기회가 거의 없었습니다.
- 우리가 쓴 접근은 public 하락을 막는 데는 효과적이었지만, final에서 큰 폭의 개선을 만들기에는 너무 안전성 위주였습니다.
- 반대로 `results/rrf_e1_e6_submission.jsonl`은 public에서는 MAP `0.9273`, MRR `0.9288`로 하락했지만 final에서는 MAP `0.9091`, MRR `0.9152`로 더 높았습니다. 이는 public subset에 맞춘 보수 전략이 final subset에는 과적합될 수 있음을 보여줍니다.

후순위 또는 폐기:

- `results/rank_score_e1_t1full_a08_w020_top1fixed_submission.jsonl`
- `results/rank_score_e1_t1full_hybrid_bm25_a08_w020_top1fixed_submission.jsonl`
- E1+E6/E7/E8 RRF-only 계열
- E1 top1을 무조건 고정한 채 낮은 weight 후보만 더 얹는 실험

### 앞으로의 전략

앞으로 새 후보가 생기면 단독 점수만 보지 않고 다음 순서로 판단합니다.

1. 최종 submission이 220 rows인지 확인합니다.
2. 일반대화 skip 20개가 E1과 같은지 확인합니다.
3. E1 대비 top1 변경 수를 봅니다.
4. 현재 best인 E1+T1 a08 top1fixed와도 비교합니다.
5. best가 바꾼 59개 row를 얼마나 재현하는지 봅니다.
6. top1이 바뀌면 먼저 top1fixed 버전을 만듭니다.
7. 바로 RRF-only에 넣지 않고 낮은 weight Rank+score hybrid로 봅니다.

가장 중요한 운영 원칙:

- public 안정 제출에서는 E1 top1을 기본적으로 유지합니다.
- final 상승을 노리는 별도 rescue 제출에서는 엄격한 조건 아래 top1/top2 교체를 허용하는 후보도 만들어야 합니다.
- 새 후보는 먼저 top2/top3 보정용으로 검증하고, 충분한 근거가 있을 때만 top1 rescue로 확장합니다.
- T1 원본은 현재 best를 만든 핵심 신호이므로 쉽게 대체하지 않습니다.
- T1_full, E11 같은 full 후보는 T1을 대체하기보다 낮은 weight 보조 후보로 씁니다.
- RRF-only는 제출 우선순위에서 내립니다.

### 공유할 핵심 메시지

앙상블은 “좋은 모델을 많이 섞으면 오른다”가 아니었습니다. 현재 점수대에서는 E1이 이미 강해서, 약한 후보가 E1의 좋은 top1/top2/top3를 밀어내면 바로 점수가 떨어졌습니다. 실제로 E1+E6 RRF-only는 다양성은 컸지만 점수가 크게 하락했습니다.

가장 효과가 있었던 public 방식은 E1의 top1을 고정하고, T1의 다른 ranking 신호를 top2/top3에만 반영하는 것이었습니다. 이 방식으로 MAP 0.9402, MRR 0.9424까지 올랐습니다.

다만 final 회고까지 보면, 항상 top1을 고정하는 전략은 MRR 상승 여지를 제한했습니다. 앞으로의 앙상블은 무작정 모델 수를 늘리는 방향이 아니라, `public 방어용 top1 fixed`와 `final 상승용 엄격한 rescue gate`를 분리해서 가져가는 쪽이 더 좋습니다.

이때의 과적합은 모델 파라미터 학습 과적합이라기보다 public leaderboard 피드백에 맞춘 전략 선택 과적합입니다.
별도 validation set 없이 public 점수만 보고 top1 변경을 억제하는 방향으로 의사결정했기 때문에, final subset에서 필요한 diversity까지 줄였을 가능성이 큽니다.

### Git 반영 기준

`pep-per` 브랜치에는 실험 코드, 앙상블 코드, 분석 문서를 넓게 올립니다. 예를 들어 `ensemble_rank_score_hybrid.py`, `ensemble_per_query_confidence_gating.py`, `rag_t1_full_hyde_qe.py`, `hyde_qe.py`, `query_expansion_retrieval.py`, `local_sparse_retrieval.py`, `ENSEMBLE_EXPERIMENT_LOG.md`, `ENSEMBLE_CANDIDATES.md`, `TEAM_ENSEMBLE_REPORT.md` 같은 파일입니다.

`main`에는 최고점 재현에 필요한 최소 파일만 올리는 편이 좋습니다. 현재 public best를 재현하려면 E1 생성 코드와 E1+T1 앙상블 코드가 필요합니다. `results/`는 `.gitignore` 대상이므로 제출 파일이나 보조 산출물을 꼭 올릴 때는 `git add -f`로 명시합니다.

## reports/best_plus_single_model_variants.md

### Leaderboard Follow-up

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
