# 앙상블 진행 상황 공유

작성일: 2026-06-02  
기준 리더보드: public leaderboard

## 요약

현재 가장 좋은 제출은 `results/rank_score_e1_t1_a08_top1fixed_submission.jsonl`입니다.

| 제출 | MAP | MRR | 핵심 전략 |
| --- | ---: | ---: | --- |
| E1 단독 | 0.9356 | 0.9394 | BGE-M3 + Qwen rewrite + BGE reranker |
| E1+T1 raw hybrid | 0.9311 | 0.9333 | Rank+score hybrid, top1 변경 허용 |
| E1+T1 top1 fixed | 0.9402 | 0.9424 | Rank+score hybrid 후 E1 top1 복원 |

가장 중요한 결론은 다음입니다.

1. 단순 RRF-only는 현재 점수대에서 위험했습니다.
2. E1 top1을 바꾸면 MRR/MAP가 쉽게 떨어졌습니다.
3. E1 top1은 고정하고, T1의 신호로 top2/top3만 보정했을 때 점수가 올랐습니다.
4. 이후 앙상블은 `E1 top1 fixed + Rank+score hybrid`를 기본 전략으로 가져갑니다.

## 후보 정의

앙상블에서 사용한 주요 후보는 아래와 같습니다.

| ID | 점수 | 모델/기술 | 역할 |
| --- | --- | --- | --- |
| E1 | MAP 0.9356 / MRR 0.9394 | BGE-M3 embedding + Qwen rewrite + BGE reranker + skip rule | 기준 anchor |
| E6 | MAP 0.9182 / MRR 0.9212 | Qwen3 embedding + Qwen rewrite + Qwen reranker | Qwen 계열 diversity 후보 |
| E7 | MAP 0.9182 / MRR 0.9212 | BGE-M3 embedding + Qwen rewrite + Qwen reranker | reranker diversity 후보 |
| E8 | MAP 0.9152 / MRR 0.9197 | Qwen3 embedding + Upstage rewrite + Qwen reranker | rewrite diversity 후보 |
| T1 | MAP 0.9311 / MRR 0.9333 | Qwen3 embedding + bge-reranker-v2-gemma + HyDE + QE + hybrid | 현재 best 상승을 만든 보조 후보 |
| T2/T3 | MAP 0.9205 / 0.9235 | Qwen2.5 router + bge-reranker-v2-m3 | routed retrieval diversity 후보 |
| E9 | 미제출 | T1_full dense-only 재현 | T1 top100 후보 확장 실험 |
| E11 | 미제출 | T1_full + local BM25 sparse | T1_full에 sparse 후보를 추가한 실험 |

## 처음 계획한 앙상블 전략

처음에는 0.9 이상 점수를 낸 후보를 넓게 모은 뒤, E1과 다른 후보를 많이 제공하는 모델을 우선 섞으려고 했습니다.

초기 가정은 다음과 같았습니다.

- 모델 계열이 다르면 서로 다른 정답 후보를 가져올 수 있다.
- Qwen 계열, BGE 계열, Upstage rewrite, routed retrieval 후보를 섞으면 recall이 올라갈 수 있다.
- RRF는 score scale 차이를 신경 쓰지 않아도 되므로 첫 앙상블 방식으로 적합하다.
- 이후 필요하면 score normalized soft voting, consensus boost, Per-query confidence gating을 추가한다.

그래서 첫 실험 흐름은 아래처럼 잡았습니다.

1. E1을 anchor로 고정합니다.
2. E1+E6, E1+E7, E1+E8, E1+E4 같은 1:1 RRF-only 제출을 만듭니다.
3. 리더보드에서 개선되는 후보만 남깁니다.
4. 남은 후보로 다중 RRF, Rank+score hybrid, confidence gating을 비교합니다.

## 실제 적용한 1차 전략: RRF-only

먼저 `ensemble_rank_score_hybrid.py`에서 `alpha=1.0`으로 두어 score soft voting 없이 weighted RRF만 사용했습니다.

| 파일 | changed top3 | changed top1 | 리더보드 | 판단 |
| --- | ---: | ---: | --- | --- |
| `results/rrf_e1_e6_submission.jsonl` | 122 | 8 | MAP 0.9273 / MRR 0.9288 | 하락 |
| `results/rrf_e1_e7_submission.jsonl` | 109 | 8 | 미제출 | E1+E6 하락 후 우선순위 하향 |
| `results/rrf_e1_e8_submission.jsonl` | 119 | 7 | 미제출 | E1+E6 하락 후 우선순위 하향 |
| `results/rrf_e1_t1_submission.jsonl` | 150 | 7 | 미제출 | 변화량 과도 |
| `results/rrf_e1_t3_submission.jsonl` | 4 | 0 | 미제출 | 변화량 부족 |

`E1+E6 RRF-only` 제출 결과가 E1보다 크게 낮았습니다. 원인은 RRF가 rank만 보고 E1의 좋은 top2/top3 문서를 많이 밀어냈기 때문입니다.

E6는 단독 MAP가 0.9182로 E1보다 낮습니다. 그런데 RRF는 두 모델의 rank를 단순 합산하므로, E6가 강하게 민 후보가 E1의 기존 후보를 밀어내는 일이 생겼습니다. 이 때문에 E1 top3가 122개 row에서 바뀌었고, 그 변화가 개선보다 손실을 더 크게 만들었습니다.

이 결과로 “다양성이 크면 좋다”는 초기 가정을 수정했습니다. 현재 점수대에서는 다양성 자체보다, E1의 좋은 top1/top2/top3를 얼마나 보존하는지가 더 중요합니다.

## 2차 전략: E1 보존형 Gate

RRF-only가 너무 공격적이었기 때문에, 다음에는 E1을 거의 그대로 유지하는 보수적 gate를 만들었습니다.

전략은 아래와 같습니다.

- E1 top1/top2는 고정합니다.
- E1 rank3만 교체합니다.
- 다른 모델 topK에 있고, 동시에 E1 top20 안에도 있던 문서만 교체 후보로 허용합니다.
- 여러 모델이 동시에 미는 후보를 우선합니다.

대표 제출은 `results/e1_gate_e4_t3_t2_top5_support2_rank3_submission.jsonl`입니다.

| 파일 | 변경 범위 | replacements | 리더보드 | 판단 |
| --- | --- | ---: | --- | --- |
| `results/e1_gate_e4_t3_t2_top5_support2_rank3_submission.jsonl` | E1 rank3만 교체 | 18 | MAP 0.9356 / MRR 0.9394 | E1과 동일 |

이 실험은 하락하지 않았지만 점수도 오르지 않았습니다. 이유는 너무 보수적이었기 때문입니다.

MRR은 top1이 바뀌지 않으면 거의 오르기 어렵습니다. MAP도 top3 안에 정답이 추가되거나 정답 순위가 올라가야 오르는데, rank3만 18개 바꾼 정도로는 public 점수에 영향이 없었습니다.

따라서 다음 전략은 “E1 top1은 고정하되, top2/top3는 더 적극적으로 바꾸는 중간 강도 앙상블”로 수정했습니다.

## 3차 전략: Rank + Score Hybrid

다음에는 RRF rank fusion과 query별 normalized score soft voting을 섞었습니다.

사용한 기본 수식은 아래와 같습니다.

```text
final_score = alpha * normalized_rrf_score + (1 - alpha) * normalized_soft_score
```

여기서 score는 모델마다 scale이 다르므로 query 내부에서만 min-max normalization했습니다.

```text
normalized_score = (score - min_score_in_query) / (max_score_in_query - min_score_in_query)
```

이 방식은 RRF-only보다 안정적입니다. rank만 쓰면 약한 후보가 E1을 과하게 밀어낼 수 있고, score만 쓰면 모델별 score scale 차이 때문에 비교가 흔들립니다. 그래서 rank 안정성과 score 강도를 함께 보도록 했습니다.

## E1+T1 실험

T1은 팀원 후보 중 가장 점수가 높았고, E1과 구조가 달랐습니다.

- E1: BGE-M3 + Qwen rewrite + BGE reranker
- T1: Qwen3 embedding + bge-reranker-v2-gemma + HyDE + QE + hybrid

T1은 voting이 top3-only라 top100 soft voting 재료로는 제한이 있었지만, top2/top3 보정 신호가 좋을 가능성이 있었습니다.

처음 만든 `results/rank_score_e1_t1_a08_submission.jsonl`은 raw Rank+score hybrid입니다.

| 파일 | top1 변경 | 리더보드 | 판단 |
| --- | ---: | --- | --- |
| `results/rank_score_e1_t1_a08_submission.jsonl` | 4 | MAP 0.9311 / MRR 0.9333 | 하락 |

raw 버전은 top1을 4개 바꾸었고, 결과적으로 T1 단독 점수와 같은 수준까지 떨어졌습니다. 이 결과는 E1보다 낮은 후보가 top1을 건드리면 손실이 크다는 신호였습니다.

그래서 같은 앙상블 결과에서 E1 top1을 강제로 복원한 `top1fixed` 버전을 만들었습니다.

| 파일 | top1 변경 | changed top3 | 리더보드 | 판단 |
| --- | ---: | ---: | --- | --- |
| `results/rank_score_e1_t1_a08_top1fixed_submission.jsonl` | 0 | 59 | MAP 0.9402 / MRR 0.9424 | 현재 best |

이 실험이 현재 가장 좋은 결과입니다. 해석은 다음과 같습니다.

- T1은 E1 top1을 대체하기에는 위험했습니다.
- 하지만 T1은 E1의 top2/top3를 보완하는 데 효과가 있었습니다.
- 따라서 이후 앙상블 기본 정책은 `E1 top1 fixed + top2/top3만 앙상블 반영`으로 정했습니다.

## 왜 T1_full을 만들었나

T1은 좋은 신호를 냈지만 voting 파일이 top3-only였습니다. top3-only 파일은 top100 후보를 쓰는 soft voting이나 RRF에서 정보가 부족합니다.

그래서 T1과 비슷한 조합을 우리 코드로 다시 만들고, top100 voting/scores까지 저장하는 T1_full을 만들었습니다.

T1_full 의도:

- T1의 강한 HyDE/QE/gemma reranker 신호를 top100까지 확장합니다.
- 기존 best인 E1+T1 조합에서 T1을 더 풍부한 후보로 대체할 수 있는지 확인합니다.
- 이후 soft voting, confidence gating, 후보 rescue에 활용합니다.

하지만 결과적으로 T1_full은 T1을 그대로 재현하지 못했습니다.

| 비교 | ordered top3 동일 | top1 동일 | changed top3 |
| --- | ---: | ---: | ---: |
| T1 vs T1_full | 79/220 | 199/220 | 141 |
| E1 vs T1_full | 50/220 | 197/220 | 170 |

T1_full은 T1의 상위호환이 아니라 T1 계열의 별도 후보였습니다.

## T1_full 대체 제출 결과

기존 best인 E1+T1에서 T1을 T1_full로 대체한 실험을 했습니다.

대표 파일은 `results/rank_score_e1_t1full_a08_w020_top1fixed_submission.jsonl`입니다.

| 파일 | changed top3 | 리더보드 | 판단 |
| --- | ---: | --- | --- |
| `results/rank_score_e1_t1full_a08_w020_top1fixed_submission.jsonl` | 28 | MAP 0.9356 / MRR 0.9394 | E1과 동일 |

기존 best는 E1 대비 59개 row를 바꿨고 MAP 0.9402를 만들었습니다. 반면 T1_full 대체 후보는 28개만 바꿨습니다. 더 중요한 것은 두 실험이 공통으로 바꾼 row가 10개뿐이었다는 점입니다.

즉 기존 best의 상승은 T1 top3-only가 만든 특정 top2/top3 보정에서 나왔고, T1_full은 그 보정 패턴을 재현하지 못했습니다.

결론:

- T1_full을 T1 대신 쓰는 전략은 실패했습니다.
- T1_full은 낮은 weight diversity 후보로는 쓸 수 있지만, 현재 best의 T1을 대체하면 안 됩니다.

## T1_full + Sparse Hybrid 실험

T1 원본 설명에는 hybrid가 포함되어 있었기 때문에, T1_full에 local BM25 sparse 후보를 추가한 E11도 만들었습니다.

E11 구성:

- Qwen3-Embedding-8B
- Qwen HyDE/QE count 5
- local BM25 sparse 후보 union
- bge-reranker-v2-gemma
- skipfix

주의할 점은 이 sparse가 팀원 T1의 exact hybrid 구현은 아니라는 것입니다. Elasticsearch sparse가 아니라 로컬 BM25-style retriever입니다.

결과 분석:

| 비교 | changed top3 | top1 변경 | 해석 |
| --- | ---: | ---: | --- |
| T1_full vs E11 | 17 | 1 | sparse 추가 영향은 작음 |
| E1 vs E11 | 170 | 22 | 단독 제출 위험 |
| E1+E11 top1fixed | 45 | 0 | 제출 가능하지만 best 기대 낮음 |

E11은 best가 바꾼 59개 row 중 18개만 재현했습니다. T1_full보다 조금 나아졌지만, 원래 T1이 만든 best-change를 충분히 따라가지 못했습니다.

결론:

- E11은 T1 대체 후보가 아닙니다.
- 낮은 weight diversity 후보로만 유지합니다.
- 제출 우선순위는 낮습니다.

## 제출 결과에 따른 의사결정 흐름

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

## 최근 정정 사항

`results/rank_score_e1_t1_a07_top1fixed_submission.jsonl`은 아직 리더보드에서 정확히 평가하지 못했습니다.
이전에 MAP `0.9356`, MRR `0.9394`로 기록했던 제출은 `results/rank_score_e1_t3_a07_top1fixed_submission.jsonl`을 잘못 제출하고 착각한 결과였습니다.

따라서 `T1 a07`은 "하락한 실험"으로 결론내리면 안 됩니다. 다만 a08보다 changed top3가 훨씬 많아서 상승 가능성과 하락 리스크가 모두 큰 후보입니다.
제출 횟수가 적을 때는 자동 우선순위가 아니라, 공격적 rescue 실험 슬롯이 남을 때만 검토합니다.

## 현재 제출/운영 결론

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

## 앞으로의 전략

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

## 공유할 핵심 메시지

앙상블은 “좋은 모델을 많이 섞으면 오른다”가 아니었습니다. 현재 점수대에서는 E1이 이미 강해서, 약한 후보가 E1의 좋은 top1/top2/top3를 밀어내면 바로 점수가 떨어졌습니다. 실제로 E1+E6 RRF-only는 다양성은 컸지만 점수가 크게 하락했습니다.

가장 효과가 있었던 public 방식은 E1의 top1을 고정하고, T1의 다른 ranking 신호를 top2/top3에만 반영하는 것이었습니다. 이 방식으로 MAP 0.9402, MRR 0.9424까지 올랐습니다.

다만 final 회고까지 보면, 항상 top1을 고정하는 전략은 MRR 상승 여지를 제한했습니다. 앞으로의 앙상블은 무작정 모델 수를 늘리는 방향이 아니라, `public 방어용 top1 fixed`와 `final 상승용 엄격한 rescue gate`를 분리해서 가져가는 쪽이 더 좋습니다.

이때의 과적합은 모델 파라미터 학습 과적합이라기보다 public leaderboard 피드백에 맞춘 전략 선택 과적합입니다.
별도 validation set 없이 public 점수만 보고 top1 변경을 억제하는 방향으로 의사결정했기 때문에, final subset에서 필요한 diversity까지 줄였을 가능성이 큽니다.

## Git 반영 기준

`pep-per` 브랜치에는 실험 코드, 앙상블 코드, 분석 문서를 넓게 올립니다. 예를 들어 `ensemble_rank_score_hybrid.py`, `ensemble_per_query_confidence_gating.py`, `rag_t1_full_hyde_qe.py`, `hyde_qe.py`, `query_expansion_retrieval.py`, `local_sparse_retrieval.py`, `ENSEMBLE_EXPERIMENT_LOG.md`, `ENSEMBLE_CANDIDATES.md`, `TEAM_ENSEMBLE_REPORT.md` 같은 파일입니다.

`main`에는 최고점 재현에 필요한 최소 파일만 올리는 편이 좋습니다. 현재 public best를 재현하려면 E1 생성 코드와 E1+T1 앙상블 코드가 필요합니다. `results/`는 `.gitignore` 대상이므로 제출 파일이나 보조 산출물을 꼭 올릴 때는 `git add -f`로 명시합니다.
