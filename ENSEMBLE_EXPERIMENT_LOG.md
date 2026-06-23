# Ensemble Experiment Log

팀원 산출물 또는 새 앙상블 후보를 E1 anchor와 비교해 1:1 앙상블 투입 여부를 기록합니다.

팀원 공유용 상세 리포트는 `TEAM_ENSEMBLE_REPORT.md`입니다.

## 현재 결론

현재 best ensemble은 `results/rank_score_e1_t1_a08_top1fixed_submission.jsonl`입니다.

| 제출 | MAP | MRR | 판단 |
| --- | ---: | ---: | --- |
| E1 단독 | 0.9356 | 0.9394 | 기준 anchor |
| `results/rrf_e1_e6_submission.jsonl` | 0.9273 | 0.9288 | RRF-only 하락, 후순위 |
| `results/e1_gate_e4_t3_t2_top5_support2_rank3_submission.jsonl` | 0.9356 | 0.9394 | rank3-only gate는 너무 보수적 |
| `results/rank_score_e1_t1_a08_submission.jsonl` | 0.9311 | 0.9333 | top1 변경 허용 시 하락 |
| `results/rank_score_e1_t1_a08_top1fixed_submission.jsonl` | 0.9402 | 0.9424 | 현재 best |
| `results/rank_score_e1_t1full_a08_w020_top1fixed_submission.jsonl` | 0.9356 | 0.9394 | T1_full 대체 실패 |

전략 전환:

1. 처음에는 모델 다양성을 활용한 RRF-only를 우선했습니다.
2. `E1+E6 RRF-only`가 크게 하락하면서 단순 RRF는 위험하다고 판단했습니다.
3. E1 보존형 rank3 gate는 E1과 동점이라 너무 보수적이었습니다.
4. E1+T1 raw Rank+score는 top1 변경 때문에 하락했습니다.
5. E1 top1을 복원한 E1+T1 top1fixed가 MAP `0.9402`, MRR `0.9424`로 상승했습니다.
6. 이후 기본 앙상블 정책은 `E1 top1 fixed + Rank+score hybrid로 top2/top3 보정`입니다.

2026-06-03 업데이트:

- 아래의 "남은 제출 6회 운영 전략"은 당시 public 제출을 아끼기 위한 안전 전략입니다.
- 이후 best + 단일 후보 추가 실험의 public/final 결과를 보면, public 방어에는 성공했지만 final 개선폭은 제한적이었습니다.
- E6/T4/T3/E7 단일 추가 후보는 public에서 모두 best와 동점이었고, final에서는 E7 w0.10만 MAP `0.9015`로 다른 후보 `0.9000`보다 약간 높았습니다. MRR은 모두 `0.9061`로 같았습니다.
- `results/rrf_e1_e6_submission.jsonl`은 public MAP/MRR `0.9273 / 0.9288`로 낮았지만, final MAP/MRR은 `0.9091 / 0.9152`였습니다. public에서는 손실이 컸던 aggressive diversity가 final subset에서는 일부 query를 rescue한 것으로 해석합니다.
- 결론적으로 `top1 fixed`는 public 안정성을 위해 유지할 가치가 있지만, final 상승을 노리는 제출에서는 엄격한 조건으로 top1/top2 교체를 허용하는 rescue gate를 별도 트랙으로 가져가야 합니다.

## 2026-06-02 남은 제출 6회 운영 전략

현재 best가 이미 `E1 top1 fixed + T1 top2/top3 보정`으로 오른 상태이므로, 남은 제출은 새 후보를 많이 넣는 방식보다 현재 best를 크게 흔들지 않는 개선만 검증합니다.

우선순위:

1. `Per-query confidence gating` 계열을 먼저 봅니다.
   - 목적: 현재 best의 모든 row를 다시 섞는 것이 아니라, E1/T1 margin이 작거나 top2/top3가 불안정한 query에서만 변경을 허용합니다.
   - 현재 점수대에서는 단순 T3 추가보다 기대값이 높습니다.
2. `Consensus boost`는 단독으로 쓰기보다 gating의 보조 신호로 사용합니다.
   - 여러 후보가 같은 문서를 밀 때만 보너스를 줍니다.
   - 하지만 약한 후보가 많으면 noisy consensus가 생길 수 있으므로, E1/T1/T3처럼 제한된 후보에서만 사용합니다.
3. T3 단순 추가는 후순위입니다.
   - E1+T3 단독 실험은 E1을 거의 바꾸지 못했고, T3를 무작정 추가하면 best의 T1 보정 신호를 희석할 수 있습니다.
   - T3는 `gating 조건을 만족할 때만 rescue 후보`로 쓰는 편이 낫습니다.
4. T1_full/E11류는 현재 best에 낮은 weight로 바로 추가하지 않습니다.
   - 기존 E9/E11은 T1 원본의 좋은 보정 row를 재현하지 못했습니다.
   - 팀원 T1 설정이 sparse 30% / dense 70%임을 반영한 E12 산출물을 먼저 만들고, offline 변화량을 확인한 뒤 제출 여부를 판단합니다.

남은 6회 제출 추천 순서:

| 순서 | 제출 성격 | 조건 |
| ---: | --- | --- |
| 1 | 현재 best + Per-query confidence gating | top1은 E1 유지, top2/top3만 제한적으로 변경 |
| 2 | 현재 best + Per-query confidence gating + consensus boost | 1번보다 changed top3가 적당히 늘고 top1이 유지될 때 |
| 3 | 현재 best + T3 gated rescue | T3가 E1/T1이 놓친 query에서만 새 후보를 줄 때 |
| 4 | E12 산출 후 best + E12 low-weight top1fixed | E12가 기존 T1 best-change row를 의미 있게 재현할 때만 |
| 5 | alpha/weight 주변 탐색 | 1~4 중 상승 신호가 있는 방식만 미세 조정 |
| 6 | 최종 안정 제출 | 최고 리더보드 파일 또는 그보다 명확히 나은 파일만 제출 |

제출하지 말아야 할 것:

- RRF-only 다중 모델 앙상블
- E1 top1 변경 허용 버전
- T1을 T1_full/E11/E12로 완전히 대체하는 버전
- E9/E11/E12를 높은 weight로 추가하는 버전

## 2026-06-02 Priority 1: Per-query Confidence Gating 산출

현재 best `results/rank_score_e1_t1_a08_top1fixed_submission.jsonl`를 기준으로 Per-query confidence gating을 적용했습니다.

구현 파일:

- `ensemble_per_query_confidence_gating.py`

방식:

1. E1 top1은 항상 유지합니다.
2. 현재 best의 rank2/rank3 후보를 기본으로 사용합니다.
3. 단, E1이 해당 slot을 강하게 보고 있으면 E1 후보로 되돌립니다.
   - rank2 교체 판단: E1 rank2 score - E1 rank3 score
   - rank3 교체 판단: E1 rank3 score - E1 rank4 score
4. 위 margin이 `--max-anchor-margin`보다 크면 E1을 신뢰하고 복원합니다.

생성한 제출 후보:

| 파일 | max_anchor_margin | E1 대비 changed top3/top1 | 현재 best 대비 changed top3/top1 | 판단 |
| --- | ---: | ---: | ---: | --- |
| `results/conf_gate_e1_t1_a08_m002_submission.jsonl` | 0.02 | 41 / 0 | 18 / 0 | best를 18 row 되돌려 다소 보수적 |
| `results/conf_gate_e1_t1_a08_m005_submission.jsonl` | 0.05 | 52 / 0 | 7 / 0 | 1순위 제출 후보 |
| `results/conf_gate_e1_t1_a08_m008_submission.jsonl` | 0.08 | 54 / 0 | 5 / 0 | 변화가 작아 2순위 백업 |

세 파일 모두 최종 submission은 `220 rows`, 일반대화 skip은 `20 rows`, top1 변경은 `0 rows`입니다.

제출 우선순위:

1. `results/conf_gate_e1_t1_a08_m005_submission.jsonl`
   - 현재 best에서 7개 row만 되돌립니다.
   - 리스크를 작게 유지하면서 Per-query confidence gating 효과를 확인하기 가장 적당합니다.
2. `results/conf_gate_e1_t1_a08_m008_submission.jsonl`
   - m005가 하락했지만 방향은 맞다고 판단될 때 더 보수적인 백업으로 고려합니다.
3. `results/conf_gate_e1_t1_a08_m002_submission.jsonl`
   - 제출 횟수가 넉넉하지 않으면 후순위입니다. best 대비 18개 row를 되돌려 상승/하락 폭이 더 클 수 있습니다.

m005가 리더보드에서 현재 best `0.9402 / 0.9424`보다 상승하면, 다음 단계로 `Per-query confidence gating + 제한적 Consensus boost`를 진행합니다. 동점이면 m008 제출보다 consensus boost 또는 T3 gated rescue를 우선 검토합니다.

## 기준 Anchor

- E1 submission: `results/dense_bge_qwen_rewrite_bge_rerank_vllm_submission.jsonl`
- E1 voting: `results/dense_bge_qwen_rewrite_bge_rerank_vllm_submission_voting.jsonl`
- E1 조합: BGE-M3 embedding + Qwen rewrite + BGE reranker + skip rule
- E1 leaderboard: MAP `0.9356`, MRR `0.9394`

## 팀원 산출물 접수 시 필요한 정보

팀원이 파일을 주면 아래 정보를 함께 기록합니다.

- 산출물 파일 경로
- 사용 모델
- 사용 기술
- submission 파일 여부
- voting 파일 여부
- scores 파일 여부
- leaderboard 점수, 있으면 기록
- 특이사항: skip 처리, rewrite 방식, reranker, expansion, 후보 수 등

## Offline Diversity / 변화량 필터

1:1 leaderboard 제출 전에 아래 기준으로 E1과 비교합니다.

| 항목 | 의미 |
| --- | --- |
| skipped rows | 일반대화 `topk=[]` 처리 row 수 |
| skip ids match anchor | E1과 같은 일반대화 row를 비웠는지 |
| ordered top3 동일 | E1과 top3 순서까지 완전히 같은 row 수 |
| top1 동일 | E1과 top1이 같은 row 수 |
| top3 set 동일 | 순서 무시하고 top3 문서 집합이 같은 row 수 |
| changed top3 | E1과 top3가 달라진 row 수 |
| changed top1 | E1과 top1이 달라진 row 수 |
| avg top3 overlap | row별 top3 교집합 평균 |
| avg topN overlap | voting topN 후보가 E1과 겹치는 평균 개수 |
| candidate-only docs | E1 topN에 없고 후보 파일에만 있는 문서 수 |

## 판정 기준

- `추천`: top1은 대부분 유지하면서 top3 또는 top100 후보 다양성이 있음
- `조건부 추천`: 후보 다양성은 있으나 변화 폭/중복/포맷을 추가 확인해야 함
- `후순위`: E1과 너무 중복되거나 단독 개선 가능성이 낮음
- `주의`: top3/top1 변화 폭이 커서 E1을 흔들 위험이 큼
- `비추천`: top1 변화가 과도하거나 noisy 후보 가능성이 큼
- `보류`: skip row, row 수, 포맷 정렬 등 제출 전 처리 필요

## 분석 명령

```bash
python analyze_ensemble_candidate.py \
  --candidate-id TEAM_MODEL_NAME \
  --model-tech "모델/기술 설명" \
  --candidate-submission path/to/submission.jsonl \
  --candidate-voting path/to/submission_voting.jsonl \
  --candidate-scores path/to/scores.csv
```

submission만 있으면 top3 변화량 중심으로 보고, voting까지 있으면 top100 후보 diversity까지 봅니다.

## 새 실험 산출물 운영 규칙

새 실험 파일이 만들어지거나 팀원 산출물을 받으면 아래 순서로 처리합니다.

1. 후보 ID를 부여합니다.
   - 기존 내부 실험은 `E9`, `E10`처럼 이어서 기록합니다.
   - 팀원/외부 산출물은 `T5`, `T6`처럼 이어서 기록합니다.

2. 파일 구성을 확인합니다.
   - 최종 submission: `220 rows`인지 확인합니다.
   - 일반대화 row: anchor E1의 skip eval_id 20개와 같은지 확인합니다.
   - voting 파일: top100 구조인지, top3-only인지 구분합니다.
   - scores 파일: `eval_id`, `doc_id`, `score` 또는 `rerank_score`가 있는지 확인합니다.

3. E1과 offline diversity를 비교합니다.
   - ordered top3 동일 수
   - top1 동일 수
   - changed top3 / changed top1
   - top100 overlap, 가능하면 candidate-only docs
   - skip mismatch와 추가 empty science eval_id

4. 1차 판정합니다.
   - `앙상블 투입`: E1보다 약해도 top1을 크게 흔들지 않거나, top2/top3 보완 신호가 있음
   - `조건부 투입`: 다양성은 있으나 skip/format/top3-only 문제가 있음
   - `보류`: row 수, skip, score column, doc_id 포맷 등 정규화 필요
   - `제외`: E1과 거의 같거나, 과도한 top1 변화로 하락 가능성이 큼

5. 앙상블 전략에 반영합니다.
   - top100 voting/scores가 있으면 Rank+score hybrid 후보로 사용합니다.
   - top3-only면 full 후보 pool에는 약하지만, E1 top1 fixed 상태에서 top2/top3 보조 신호로만 낮은 weight를 부여합니다.
   - 단독 점수가 낮거나 noisy한 후보는 RRF-only에 바로 넣지 않고 Per-query confidence gating 또는 veto/filter 용도로만 검토합니다.

6. 결과를 문서에 남깁니다.
   - `ENSEMBLE_CANDIDATES.md`: 모델 조합, 기술, 파일 경로, 앙상블 활용 판단
   - `ENSEMBLE_EXPERIMENT_LOG.md`: E1 비교 수치, 필터링 결과, 제출 여부, 리더보드 결과

현재 best가 `results/rank_score_e1_t1_a08_top1fixed_submission.jsonl`이므로, 새 후보는 E1 단독뿐 아니라 이 best ensemble과도 비교합니다. 특히 새 후보가 best ensemble의 top2/top3를 얼마나 바꾸는지, 그리고 top1을 건드리는지 확인한 뒤 제출 우선순위를 정합니다.

## GPT Router / Rewrite 실험 설계 메모

GPT를 router로 쓰는 실험은 LLM이 직접 최종 문서를 고르는 방식이 아니라, query별 검색 경로를 선택하는 방식으로 설계합니다.

권장 route label:

| label | 예시 | 목적 |
| --- | --- | --- |
| `is_science` | `true` / `false` | 일반대화 skip 후보 판단 |
| `standalone_query` | `"빗방울이 커지는 원인은 무엇인가?"` | 검색용 query |
| `route` | `dense`, `hyde`, `qe`, `dense_qe`, `skip` | 후보 생성 전략 선택 |
| `rerank_depth` | `50`, `100`, `200` | reranker 후보 수 조절 |
| `confidence` | `0.0~1.0` | 낮은 확신 query는 E1 보존 강하게 적용 |

구현 방향:

1. GPT router/rewrite가 eval row마다 route label을 생성합니다.
2. `is_science=false` row는 `topk=[]`로 둡니다.
3. `is_science=true` row는 `standalone_query`와 `route`를 사용해 후보를 생성합니다.
4. 후보는 기존 BGE/Qwen retriever와 BGE/Qwen reranker로 정렬합니다.
5. route label 파일, submission, voting, scores를 모두 저장합니다.
6. 산출물은 E1 및 현재 best ensemble과 offline 비교 후 앙상블 투입 여부를 결정합니다.

추천 우선순위:

- `gpt-5.4-nano`: query rewrite/router 대량 처리용 1차 후보. 비용이 낮아 batch 실험에 적합합니다.
- `gpt-5.4-mini`: nano의 route 품질이 애매하거나 일반대화/과학대화 분리가 흔들릴 때 비교 후보입니다.
- 고가 모델: 전체 query 처리보다는 route confidence가 낮은 query나 앙상블 충돌 row의 second-pass judge로 제한합니다.

## 다음 신규 실험 우선순위

목표는 두 가지입니다.

1. E6/E7처럼 E1과 다른 후보를 만드는 계열의 단독 점수를 E1에 가깝게 끌어올립니다.
2. 현재 best ensemble인 `rank_score_e1_t1_a08_top1fixed`보다 top2/top3 보완 신호가 좋은 앙상블 재료를 만듭니다.

우선순위:

| 우선순위 | 실험 | 기대 효과 | 리스크 | 판단 |
| ---: | --- | --- | --- | --- |
| 1 | `T1_full`: T1 조합을 top100 voting/scores까지 재현 | 현재 best 상승을 만든 T1 신호를 full 후보 pool로 확장할 수 있음 | T1 정확한 구현 재현 필요. GPT/HyDE/QE 비용 발생 | 최우선 |
| 2 | `Qwen embedding + Qwen rewrite + BGE reranker` | E6의 Qwen embedding diversity를 유지하면서 가장 강했던 BGE reranker를 붙임 | E1보다 낮을 수 있지만 후보 다양성은 큼 | 강력 추천 |
| 3 | `E1 + HyDE/QE 후보 union + BGE reranker` | T1에서 효과가 있었던 query-side expansion을 E1 구조에 직접 적용 | query drift/noise 가능. original top100 보존 필수 | 추천 |
| 4 | `T1_full + GPT rewrite/router` | T1의 강점에 GPT query planning 다양성을 추가 | 비용/파싱/route label 관리 필요 | 추천 |
| 5 | `E1 + GPT rewrite` | E1과 거의 같은 구조에서 rewrite만 바꿔 영향 분리 가능 | E1 Qwen rewrite가 이미 강하면 변화가 작을 수 있음 | 조건부 추천 |
| 6 | `Qwen embedding + GPT rewrite + BGE reranker` | Qwen embedding diversity와 GPT rewrite 다양성을 동시에 확보 | 변화가 커져 E1 top1을 흔들 수 있음 | 조건부 추천 |
| 7 | `E7 보강` | E7은 BGE embedding + Qwen reranker라 reranker를 BGE로 바꾸면 E1과 거의 같아짐 | 새 다양성이 작음 | 후순위 |

세부 판단:

- E6는 `Qwen3-Embedding-8B + Qwen reranker`라 E1과 후보가 많이 다릅니다. 가장 부족한 축은 reranker로 보입니다. 따라서 Qwen embedding은 유지하고 BGE reranker로 바꾼 실험이 가장 의미 있습니다.
- E7은 이미 BGE embedding과 Qwen rewrite를 쓰므로 BGE reranker로 바꾸면 사실상 E1과 중복됩니다. E7 자체를 E1 수준으로 끌어올리는 것보다, E7은 Qwen reranker diversity 후보로 유지하는 편이 낫습니다.
- T1은 top3-only라 현재 best ensemble에서 좋은 신호를 냈지만 활용 폭이 제한됩니다. T1 full top100/scores를 만들면 Rank+score hybrid, Per-query confidence gating, T1 후보 rescue에 훨씬 잘 쓸 수 있습니다.
- GPT rewrite/router는 단독 점수보다 route label과 후보 diversity가 중요합니다. 새 GPT 실험은 반드시 `route_labels.jsonl`, `submission.jsonl`, `submission_voting.jsonl`, `scores.csv`를 같이 남깁니다.

권장 실행 순서:

1. `T1_full` 재현: Qwen3 embedding + bge-reranker-v2-gemma + HyDE + QE count 5 + top100/scores 저장.
2. `E6_BGE_reranker`: Qwen3 embedding + Qwen rewrite + BGE reranker.
3. `E1_HyDE_QE_union`: E1 original top100 보존 + HyDE/QE top20~50 union + BGE reranker.
4. `T1_full_GPT_rewrite_or_router`: GPT route label을 붙인 T1 full 변형.
5. `E1_GPT_rewrite`: rewrite만 GPT로 바꾼 ablation.
6. 1~5 산출물을 E1과 현재 best ensemble에 대해 offline diversity 분석 후, changed top1이 작은 파일부터 `top1fixed Rank+score hybrid`로 제출합니다.

제출 전략:

- 단독 제출보다 먼저 offline 비교를 수행합니다.
- changed top1이 있으면 제출 전 `top1fixed` 버전을 우선 만듭니다.
- 단독 MAP가 E1보다 낮아도 top2/top3 보완 신호가 있으면 앙상블 후보로 유지합니다.
- RRF-only는 후순위입니다. 현재 점수대에서는 `Rank+score hybrid + E1 top1 fixed`가 더 안전합니다.

## 2026-06-01 HyDE/QE 신규 실험 파일 생성

T1_full 재현과 E1 query-side expansion 실험을 위해 공통 모듈과 실행 파일을 추가했습니다.

추가 파일:

- `hyde_qe.py`: Qwen으로 HyDE 1개와 QE N개를 생성하고 cache에 저장합니다. JSON 출력 대신 `HYDE:`, `QE1:` 라인 포맷을 사용해 parsing 리스크를 줄였습니다.
- `query_expansion_retrieval.py`: original query 후보와 HyDE/QE 후보를 union합니다. 원 query top100은 보존하고, expansion 후보는 보조로 추가합니다.
- `rag_dense_bge_qwen_rewrite_bge_rerank_hyde_qe.py`: E1 구조에 HyDE/QE union을 붙인 실험입니다.
- `rag_t1_full_hyde_qe.py`: T1_full-style Qwen embedding + HyDE/QE + BGE gemma LLM reranker 실험입니다.
- `bge_rerank.py`: `BAAI/bge-reranker-v2-gemma`를 위해 LLM-based BGE reranker wrapper를 추가했습니다.

실험 의도:

- E1 HyDE/QE union은 T1에서 효과가 있었던 query-side expansion을 E1 구조에 직접 붙여보는 ablation입니다.
- T1_full은 현재 best ensemble 상승을 만든 T1 신호를 top3-only가 아니라 top100 voting/scores까지 확장하는 목적입니다.

실행 후 기록할 항목:

| 실험 | submission | voting | scores | cache |
| --- | --- | --- | --- | --- |
| E1_HyDE_QE | `results/dense_bge_qwen_rewrite_bge_rerank_hyde_qe_union_submission.jsonl` | `results/dense_bge_qwen_rewrite_bge_rerank_hyde_qe_union_submission_voting.jsonl` | `results/dense_bge_qwen_rewrite_bge_rerank_hyde_qe_union_scores.csv` | `results/hyde_qe_queries_qwen_qwen3-8b_qe5_searchrows*.jsonl` |
| T1_full | `results/t1_full_qwen_hyde_qe_bge_gemma_submission.jsonl` | `results/t1_full_qwen_hyde_qe_bge_gemma_submission_voting.jsonl` | `results/t1_full_qwen_hyde_qe_bge_gemma_scores.csv` | `results/hyde_qe_queries_qwen_qwen3-8b_qe5_searchrows*.jsonl` |

HyDE/QE cache의 `searchrows`는 skip rule에 걸리지 않은 검색 대상 query 전체를 뜻합니다. Qwen rewrite cache의 `multiturn`은 LLM rewrite 적용 범위가 멀티턴이라는 뜻일 뿐이며, HyDE/QE 적용 범위와는 다릅니다.

제출 전 offline 필터:

1. E1과 비교해 changed top1, changed top3를 확인합니다.
2. 현재 best인 `rank_score_e1_t1_a08_top1fixed`와도 top3 차이를 확인합니다.
3. changed top1이 있으면 먼저 `top1fixed` 후처리 버전을 만듭니다.
4. voting/scores가 정상 top100 구조이면 Rank+score hybrid 후보로 등록합니다.
5. HyDE/QE expansion 후보가 top100에는 들어오지만 reranker top3까지 못 올라오면, 단독 제출보다 앙상블 재료로만 사용합니다.

## 2026-06-01 후보 필터링 요약

E1을 anchor로 두고 E2-E8 및 팀원 후보 T1-T4를 같은 기준으로 비교했습니다. 팀원 후보는 원본을 보존하고 `results/ensemble_candidates/normalized/` 아래에 분석용 220-row submission을 생성했습니다.

| ID | MAP | ordered top3 동일 | top1 동일 | skip 상태 | top100 overlap | 1차 판단 |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| E1 | 0.9356 | anchor | anchor | 정상 | anchor | 고정 anchor |
| E2 | 0.9356 | 220/220 | 220/220 | 정상 | 96.495 | top3 완전 중복이라 1:1 제출 우선순위 제외 |
| E3 | 0.9356 | 203/220 | 220/220 | 정상 | 57.005 | 동점 실험이지만 top1 변화 없음. 후순위 |
| E4 | 0.9265 | 190/220 | 216/220 | 정상 | 50.765 | expansion diversity 후보. E1+E4 1:1 제출 후보 |
| E5 | 0.9220 | 176/220 | 218/220 | 정상 | 42.270 | noisy expansion 영향으로 후순위 |
| E6 | 0.9182 | 39/220 | 176/220 | 정상 | 43.840 | Qwen 계열 diversity가 커서 E1+E6 후보 |
| E7 | 0.9182 | 40/220 | 175/220 | 정상 | 99.875 | top100은 거의 같지만 reranker 순서 diversity가 커서 E1+E7 후보 |
| E8 | 0.9152 | 39/220 | 175/220 | 정상 | 43.615 | Upstage rewrite diversity가 있어 E1+E8 후보 |
| T1 | 0.9311 | 45/220 | 195/220 | 정상 | top3 only | 점수는 높지만 top3 변화가 큼. 1:1 제출은 주의, 다중 앙상블 후보 |
| T2 | 0.9205 | 192/220 | 209/220 | 추가 empty 7개 | 52.321 | Qwen2.5-7B LLM router 기반 top100 diversity 있음. E1 포함 조건부 후보 |
| T3 | 0.9235 | 193/220 | 210/220 | 추가 empty 6개 | 52.268 | T2와 같은 routed 계열이지만 점수가 더 높아 우선 |
| T4 | 0.9182 | 79/220 | 199/220 | 추가 empty 2개 | 52.500 | top3 변화가 커서 후순위 조건부 후보 |

추가 empty science eval_id:

- T2: `12, 37, 81, 93, 241, 251, 278`
- T3: `12, 37, 81, 93, 251, 278`
- T4: `81, 93`

현재 1:1 제출 우선순위는 `E1+E6`, `E1+E7`, `E1+E8`, `E1+E4`를 먼저 보고, 팀원 후보는 `E1+T3`, `E1+T2`, `E1+T1`, `E1+T4` 순서로 여유가 있을 때 확인합니다. T2/T3/T4는 단독 submission의 추가 empty row 때문에 최종 제출 파일로 직접 쓰기보다 E1을 포함한 voting 앙상블 입력으로 쓰는 것이 안전합니다.

필터링 결정:

- 1차 제출 후보 유지: `E6`, `E7`, `E8`, `E4`, `T3`, `T2`
- 조건부/후순위 유지: `T1`, `T4`
- 1차 제출에서 제외: `E2`, `E3`, `E5`
- 제외 이유: `E2`는 top3가 E1과 완전히 같고, `E3`는 top1 변화가 없어서 개선 폭이 작을 가능성이 큽니다. `E5`는 repaired expansion 계열에서 이미 점수 하락과 noisy 후보 문제가 확인되었습니다.

T2/T3 메모:

- T2/T3는 dense embedding similarity만으로 후보를 뽑은 산출물이 아니라 Qwen2.5-7B-Instruct가 router 역할을 한 routed retrieval 계열입니다.
- 여기서 router는 query를 보고 검색/후보 생성 전략이나 후보군을 선택하는 LLM 단계를 뜻합니다.
- router가 있다고 해서 reranker가 필요 없어지는 것은 아닙니다. T2/T3도 최종 정렬에는 `bge-reranker-v2-m3`를 사용했습니다.
- LLM router는 embedding retrieval과 다른 후보를 만들 수 있어 앙상블 diversity에는 좋지만, 전체 문서를 직접 전수 비교하는 방식은 아니므로 누락 row와 후보 품질을 반드시 확인해야 합니다.

## 2026-06-01 E1 고정 RRF-only 1:1 제출 파일

`ensemble_rank_score_hybrid.py`를 `--alpha 1.0`으로 실행해 score soft voting 없이 weighted RRF만 사용했습니다. 모든 파일은 E1을 포함하므로 T2/T3/T4에서 비어 있던 science eval_id는 E1 후보로 보완됩니다. 최종 submission은 모두 `220 rows`, 일반대화 skip은 `20 rows`로 anchor와 일치합니다.

| 파일 | rows | skip | skip match | ordered top3 동일 | top1 동일 | changed top3 | changed top1 |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `results/rrf_e1_e6_submission.jsonl` | 220 | 20 | True | 98/220 | 212/220 | 122 | 8 |
| `results/rrf_e1_e7_submission.jsonl` | 220 | 20 | True | 111/220 | 212/220 | 109 | 8 |
| `results/rrf_e1_e8_submission.jsonl` | 220 | 20 | True | 101/220 | 213/220 | 119 | 7 |
| `results/rrf_e1_e4_submission.jsonl` | 220 | 20 | True | 195/220 | 219/220 | 25 | 1 |
| `results/rrf_e1_t3_submission.jsonl` | 220 | 20 | True | 216/220 | 220/220 | 4 | 0 |
| `results/rrf_e1_t2_submission.jsonl` | 220 | 20 | True | 217/220 | 220/220 | 3 | 0 |
| `results/rrf_e1_t1_submission.jsonl` | 220 | 20 | True | 70/220 | 213/220 | 150 | 7 |
| `results/rrf_e1_t4_submission.jsonl` | 220 | 20 | True | 183/220 | 217/220 | 37 | 3 |

`results/rrf_e1_e6_submission.jsonl` 리더보드 결과는 MAP `0.9273`, MRR `0.9288`로 E1 단독 MAP `0.9356`보다 하락했습니다. 원인은 E1+E6 RRF가 E1 top3를 `122/220` rows에서 바꿨고, 그중 `102` rows에서 E1 top3 문서를 실제로 밀어냈기 때문입니다. E6는 단독 MAP `0.9182`로 E1보다 낮으므로, rank consensus만 보고 E1의 top2/top3를 흔드는 방식은 현재 점수대에서 위험합니다.

따라서 1차 제출 전략은 수정합니다. `E1+E6`, `E1+E7`, `E1+E8`처럼 변화량이 큰 RRF-only 조합은 후순위로 내리고, E1 top3를 거의 보존하는 `E1+E4`, `E1+T2/T3` 또는 E1 confidence gating 기반 조합을 우선합니다. `E8`은 Solar/Upstage API 의존도와 낮은 단독 점수를 고려해 제외 또는 후순위로 둡니다.

## 2026-06-01 E1 보존형 Gate 앙상블

단순 RRF-only는 약한 후보 모델이 E1 top3를 과하게 밀어내는 문제가 있었습니다. 이를 줄이기 위해 `ensemble_e1_preserving_gate.py`를 추가했습니다.

전략:

- 기본 제출은 E1 top3를 그대로 사용합니다.
- E1 top1/top2는 항상 고정합니다.
- E1 rank3만 제한적으로 교체합니다.
- 새 rank3 후보는 다른 모델 topK 안에 있고, E1 top20 안에도 있던 문서만 허용합니다.
- 여러 후보가 있으면 E1 rank와 후보 모델 rank를 RRF 점수로 비교하되, RRF는 전체 재정렬이 아니라 rank3 교체 후보 점수로만 씁니다.

생성 파일:

| 파일 | 조건 | replacements | changed top1 |
| --- | --- | ---: | ---: |
| `results/e1_gate_e4_rank3_submission.jsonl` | E4 top5, E1 top20, support 1 | 19 | 0 |
| `results/e1_gate_t3_rank3_submission.jsonl` | T3 top5, E1 top20, support 1 | 4 | 0 |
| `results/e1_gate_t2_rank3_submission.jsonl` | T2 top5, E1 top20, support 1 | 4 | 0 |
| `results/e1_gate_e4_t3_t2_top5_support2_rank3_submission.jsonl` | E4/T3/T2 top5, E1 top20, support 2 | 18 | 0 |
| `results/e1_gate_e4_t3_t2_support3_rank3_submission.jsonl` | E4/T3/T2 top10, E1 top20, support 3 | 23 | 0 |
| `results/e1_gate_e4_t3_t2_support3_delta001_rank3_submission.jsonl` | support 3 + RRF delta >= 0.001 | 18 | 0 |
| `results/e1_gate_e4_t3_t2_support3_delta002_rank3_submission.jsonl` | support 3 + RRF delta >= 0.002 | 3 | 0 |

제출 우선순위는 `e1_gate_e4_t3_t2_top5_support2_rank3`, `e1_gate_e4`, `e1_gate_e4_t3_t2_support3_delta001` 순서입니다. 모두 top1을 유지하므로 RRF-only보다 하락 위험이 작습니다. 단, rank3만 바꾸는 전략이라 상승폭도 제한적일 수 있습니다.

`results/e1_gate_e4_t3_t2_top5_support2_rank3_submission.jsonl` 리더보드 결과는 MAP `0.9356`, MRR `0.9394`로 E1과 동일했습니다. 이 실험은 실패라기보다 "너무 보수적이라 점수 변화가 없었다"는 결과입니다. rank3만 `18` rows 바꾸고 top1을 전부 고정했기 때문에 MRR 상승 여지는 없고, MAP도 top3 정답 포함 여부를 거의 바꾸지 못했습니다.

다음 단계는 더 공격적인 중간 지점이 필요합니다.

- top1은 유지하되 top2/top3 재정렬 허용
- E1 weight를 크게 둔 weighted RRF 사용
- 변화량 목표를 `changed top3 30~70`, `changed top1 0` 수준으로 조정
- T1처럼 다양성은 크지만 위험한 후보는 낮은 weight로만 사용

## 2026-06-01 Rank+Score / Weighted RRF 중간 강도 후보

rank3-only gate가 E1과 동점에 머물렀기 때문에 top2/top3까지 변화를 허용하는 중간 강도 후보를 생성했습니다. 먼저 E1 고가중치 Rank+score hybrid/weighted RRF를 만들고, top1 변경으로 인한 MRR 하락 리스크를 줄이기 위해 E1 top1을 복원한 `top1fixed` 버전도 만들었습니다.

| 파일 | 방식 | changed top3 | changed top1 | 판단 |
| --- | --- | ---: | ---: | --- |
| `results/rank_score_e1heavy_e4_t3_t2_t1_a07_submission.jsonl` | Rank+score, E1 weight 3.0, alpha 0.7 | 68 | 5 | 공격적. MRR 리스크 있음 |
| `results/rank_score_e1ultraheavy_e4_t3_t2_t1_a08_submission.jsonl` | Rank+score, E1 weight 5.0, alpha 0.8 | 43 | 2 | 중간. MRR 리스크 작음 |
| `results/weighted_rrf_e1veryheavy_e4_t3_t2_t1_submission.jsonl` | RRF-only, E1 weight 4.0 | 77 | 5 | 다소 공격적 |
| `results/rank_score_e1heavy_e4_t3_t2_t1_a07_top1fixed_submission.jsonl` | 위 Rank+score 결과에서 E1 top1 복원 | 63 | 0 | 추천 후보 |
| `results/rank_score_e1ultraheavy_e4_t3_t2_t1_a08_top1fixed_submission.jsonl` | 위 Rank+score 결과에서 E1 top1 복원 | 41 | 0 | 보수적 추천 후보 |
| `results/weighted_rrf_e1veryheavy_e4_t3_t2_t1_top1fixed_submission.jsonl` | 위 weighted RRF 결과에서 E1 top1 복원 | 73 | 0 | 공격적 추천 후보 |

다음 제출 우선순위는 `rank_score_e1heavy_e4_t3_t2_t1_a07_top1fixed`, `rank_score_e1ultraheavy_e4_t3_t2_t1_a08_top1fixed`, `weighted_rrf_e1veryheavy_e4_t3_t2_t1_top1fixed` 순서입니다. 이 셋은 top1을 유지하면서 rank2/top3 변화를 허용하므로, rank3-only gate보다 점수 변화 가능성이 높고 RRF-only보다 MRR 하락 리스크가 낮습니다.

## 2026-06-01 E1+T3 단독 조합 확인

T2를 제외하고 T3만 E1과 섞는 조합을 추가로 생성했습니다.

| 파일 | 방식 | changed top3 | changed top1 | 판단 |
| --- | --- | ---: | ---: | --- |
| `results/rrf_e1_t3_submission.jsonl` | RRF-only | 4 | 0 | 변화량이 너무 작음 |
| `results/e1_gate_t3_rank3_submission.jsonl` | E1 rank3 gate | 4 | 0 | 변화량이 너무 작음 |
| `results/rank_score_e1_t3_a07_submission.jsonl` | Rank+score, E1 weight 4.0, alpha 0.7 | 1 | 0 | 거의 E1과 동일 |
| `results/rank_score_e1_t3_a08_submission.jsonl` | Rank+score, E1 weight 5.0, alpha 0.8 | 0 | 0 | E1과 완전 동일 |

결론: T3는 T2보다 우선할 수 있지만, E1과 단독으로 섞으면 E1을 거의 바꾸지 못합니다. T3는 T1처럼 다른 성격의 후보와 함께 낮은 weight로 넣거나, E1 confidence가 낮은 query에만 사용하는 편이 낫습니다.

## 2026-06-01 E1+T1 단독 조합 확인

T1은 MAP `0.9311`로 팀원 후보 중 가장 높고, HyDE/QE/gemma reranker를 사용해 E1과 성격이 다릅니다. E1+T1 조합은 E1+T3보다 훨씬 큰 변화를 만들었습니다.

| 파일 | 방식 | changed top3 | changed top1 | 판단 |
| --- | --- | ---: | ---: | --- |
| `results/rrf_e1_t1_submission.jsonl` | RRF-only | 150 | 7 | 너무 공격적 |
| `results/rank_score_e1_t1_a07_submission.jsonl` | Rank+score, E1 weight 4.0, T1 weight 0.30, alpha 0.7 | 94 | 7 | 공격적 |
| `results/rank_score_e1_t1_a08_submission.jsonl` | Rank+score, E1 weight 5.0, T1 weight 0.20, alpha 0.8 | 63 | 4 | 중간 |
| `results/weighted_rrf_e1_t1_submission.jsonl` | Weighted RRF, E1 weight 3.0, T1 weight 0.35 | 122 | 4 | 공격적 |
| `results/rank_score_e1_t1_a07_top1fixed_submission.jsonl` | Rank+score 후 E1 top1 복원 | 89 | 0 | 추천 후보 |
| `results/rank_score_e1_t1_a08_top1fixed_submission.jsonl` | Rank+score 후 E1 top1 복원 | 59 | 0 | 보수적 추천 후보 |
| `results/weighted_rrf_e1_t1_top1fixed_submission.jsonl` | Weighted RRF 후 E1 top1 복원 | 120 | 0 | 고위험 후보 |

E1+T1은 E1+T3보다 diversity가 크므로, 다음 제출 후보로는 `rank_score_e1_t1_a08_top1fixed` 또는 `rank_score_e1_t1_a07_top1fixed`를 우선합니다. `weighted_rrf_e1_t1_top1fixed`는 top1은 유지하지만 top3 변화가 너무 커 하락 위험이 큽니다.

`results/rank_score_e1_t1_a08_submission.jsonl` 리더보드 결과는 MAP `0.9311`, MRR `0.9333`으로 T1 단독 점수와 같고 E1보다 낮았습니다. E1 대비 ordered top3는 `63` rows, top1은 `4` rows 바뀌었습니다. 이 결과는 E1보다 낮은 후보가 top1을 일부 바꾸면 MRR/MAP 손실이 바로 발생한다는 신호입니다.

비교:

- E1 vs `rank_score_e1_t1_a08`: ordered top3 동일 `157/220`, top1 동일 `216/220`
- T1 vs `rank_score_e1_t1_a08`: ordered top3 동일 `63/220`, top1 동일 `197/220`
- E1 vs `rank_score_e1_t1_a08_top1fixed`: ordered top3 동일 `161/220`, top1 동일 `220/220`

전략 수정:

- top1 변경을 허용한 Rank+score 제출은 후순위로 내립니다.
- 다음 제출은 `rank_score_e1_t1_a08_top1fixed_submission.jsonl`처럼 E1 top1을 유지한 파일을 우선합니다.
- 이후에는 전체 row에 일괄 앙상블을 적용하지 말고, E1 reranker score margin이 낮은 query에만 top2/top3 교체를 허용하는 confidence gating으로 좁힙니다.

`results/rank_score_e1_t1_a08_top1fixed_submission.jsonl` 리더보드 결과는 MAP `0.9402`, MRR `0.9424`입니다. E1 단독 MAP `0.9356`, MRR `0.9394` 대비 상승했고, 현재 최고 앙상블 결과입니다.

해석:

- `rank_score_e1_t1_a08` raw 버전은 top1 `4` rows를 바꾸며 점수가 하락했습니다.
- 같은 앙상블 결과에서 E1 top1만 복원한 `top1fixed`는 top1을 `220/220` 유지하고 top2/top3만 `59` rows 바꿨습니다.
- 따라서 T1의 신호는 E1 top1을 대체하는 데는 부정확했지만, E1 top2/top3를 보완하는 데는 유효했습니다.
- T1은 top3-only voting이라 후보 pool은 좁지만, HyDE/QE/gemma reranker 조합이 E1과 다른 정답 후보를 일부 올린 것으로 보입니다.

전략 수정:

- 당분간 top1 변경 허용 실험은 중단합니다.
- 앙상블의 기본 형태는 `E1 top1 fixed + Rank+score hybrid로 top2/top3 교체`로 고정합니다.
- 다음 제출은 기존 파일 중 `results/rank_score_e1_t1_a07_top1fixed_submission.jsonl`을 우선합니다. 이 파일은 같은 E1+T1 구조에서 T1 weight를 더 높여 changed top3가 `89` rows로 늘어난 버전입니다.
- 더 보수적인 추가 제출이 필요하면 `results/rank_score_e1ultraheavy_e4_t3_t2_t1_a08_top1fixed_submission.jsonl`을 봅니다. changed top3가 `41` rows라 상승폭은 작을 수 있지만 하락 리스크는 낮습니다.
- 새 패치는 이후 단계로 미룹니다. 기존 top1fixed family의 리더보드 반응을 먼저 확인한 뒤, 필요하면 Per-query confidence gating으로 top2/top3 교체 row를 선별합니다.

정정: MAP `0.9356`, MRR `0.9394`로 제출했던 파일은 `results/rank_score_e1_t1_a07_top1fixed_submission.jsonl`이 아니라 `results/rank_score_e1_t3_a07_top1fixed_submission.jsonl`이었습니다. `rank_score_e1_t3_a07_top1fixed`는 E1 대비 top3가 `1` row만 달라 E1과 같은 점수가 나온 것이 자연스럽습니다. 따라서 `rank_score_e1_t1_a07_top1fixed_submission.jsonl`은 아직 리더보드 미평가 상태입니다.

비교:

- a08 top1fixed: changed top3 `59`, MAP `0.9402`, MRR `0.9424`
- T1 a07 top1fixed: changed top3 `89`, 리더보드 미평가
- T3 a07 top1fixed: changed top3 `1`, MAP `0.9356`, MRR `0.9394`
- a07 extra changed rows: `30`

해석:

- 영향이 큰 것은 alpha 단독이 아니라 `alpha`, `E1 weight`, `T1 weight`가 함께 만든 공격성입니다.
- a08 설정이 현재 검증된 sweet spot입니다.
- T1 a07은 a08보다 `30` rows를 추가로 바꾸므로 상승 가능성과 하락 리스크가 모두 있습니다. 제출 횟수를 아껴야 한다면 후순위로 둡니다.

a08를 유지하고 T3를 소량 추가한 후보도 생성했습니다.

| 파일 | changed top3 | changed top1 | 판단 |
| --- | ---: | ---: | --- |
| `results/rank_score_e1_t1_t3_a08_t3w015_top1fixed_submission.jsonl` | 53 | 0 | T3가 T1 변화를 일부 눌러 더 보수적으로 변함 |
| `results/rank_score_e1_t1_t3_a08_t3w025_top1fixed_submission.jsonl` | 53 | 0 | 위와 동일한 변화량 |

T3 추가는 다양성을 늘리기보다 E1에 더 가까운 결과를 만들었습니다. 다음 제출은 새 패치보다 `rank_score_e1_t1_t3_a08_t3w015_top1fixed`처럼 a08 sweet spot을 유지하면서 아주 약하게 보정한 파일을 보수 후보로 두고, 실제 추가 상승을 노리려면 Per-query confidence gating으로 a08에서 바뀐 `59` rows 중 유효한 row만 남기는 방향이 더 좋습니다.


## T1_best_gpt4o_MAP0.9311

- 기록 시각: `2026-06-01 11:47 UTC`
- 모델/기술: Qwen3-Embedding-8B + bge-reranker-v2-gemma + hybrid + HyDE ON + QE count 5; leaderboard MAP 0.9311, MRR 0.9333
- submission: `results/ensemble_candidates/normalized/T1_best_gpt4o_MAP0.9311_submission.jsonl`
- voting: `results/ensemble_candidates/best_gpt4o_MAP0.9311_voting.jsonl`
- scores: `results/ensemble_candidates/best_gpt4o_MAP0.9311_scores.csv`
- 메모: 팀원 후보 1. voting은 top3 수준이라 RRF/soft voting에서 후보 확장 효과는 제한적.

### Submission 변화량

| 항목 | 값 |
| --- | ---: |
| candidate rows | 220 |
| skipped rows | 20 |
| skip ids match anchor | True |
| ordered top3 동일 | 45 / 220 |
| top1 동일 | 195 / 220 |
| top3 set 동일 | 68 / 220 |
| changed top3 | 175 |
| changed top1 | 25 |
| avg top3 overlap | 1.818 |
- changed eval_id sample: `0, 1, 3, 5, 6, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 20, 21, 22, 23, 24`

### Voting 파일 상태

| 항목 | 값 |
| --- | ---: |
| evals | 200 |
| rows | 600 |
| min/max rows per eval | 3 / 3 |
| score fields | `cosine_similarity` |

### Anchor Voting TopN 비교

| 항목 | 값 |
| --- | ---: |
| common evals | 200 |
| avg topN overlap | 2.905 |
| min/max topN overlap | 1 / 3 |
| exact order | 0 |
| exact set | 0 |
| avg candidate-only docs | 0.095 |

### 1:1 앙상블 투입 판단

- 판정: **주의**
- 근거: top3 변경이 큽니다: 175 rows.
- 근거: anchor와 후보군 차이가 매우 커 noisy 후보인지 샘플 확인이 필요합니다.

## T4_reranker_output_0529_02

- 기록 시각: `2026-06-01 11:47 UTC`
- 모델/기술: Router Qwen2.5-14B-Instruct + Qwen3-Embedding-8B + bge-reranker-v2-m3; leaderboard MAP 0.9182
- submission: `results/ensemble_candidates/normalized/T4_reranker_output_0529_02_submission.jsonl`
- voting: `results/ensemble_candidates/normalized/T4_reranker_output_0529_02_voting.jsonl`
- scores: `results/ensemble_candidates/reranker_scores_0529_02.csv`
- 메모: 팀원 후보 4. 원본 reranked_docs JSONL을 top100 voting으로 변환함.

### Submission 변화량

| 항목 | 값 |
| --- | ---: |
| candidate rows | 220 |
| skipped rows | 22 |
| skip ids match anchor | False |
| ordered top3 동일 | 79 / 220 |
| top1 동일 | 199 / 220 |
| top3 set 동일 | 102 / 220 |
| changed top3 | 141 |
| changed top1 | 21 |
| avg top3 overlap | 2.068 |
- changed eval_id sample: `0, 1, 3, 4, 5, 6, 8, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23`

### Voting 파일 상태

| 항목 | 값 |
| --- | ---: |
| evals | 198 |
| rows | 19800 |
| min/max rows per eval | 100 / 100 |
| score fields | `bi_score, cosine_similarity, cross_score` |

### Anchor Voting TopN 비교

| 항목 | 값 |
| --- | ---: |
| common evals | 198 |
| avg topN overlap | 52.500 |
| min/max topN overlap | 11 / 79 |
| exact order | 0 |
| exact set | 0 |
| avg candidate-only docs | 47.500 |

### 1:1 앙상블 투입 판단

- 판정: **주의**
- 근거: skip row가 anchor와 다릅니다. 일반대화 외 science row가 비었는지 확인하고, E1 포함 앙상블 입력으로만 쓰는 편이 안전합니다.
- 근거: top3 변경이 큽니다: 141 rows.
- 근거: topN 후보 다양성이 있어 1:1 앙상블 후보로 볼 수 있습니다.

## T3_reranker_routed_260527

- 기록 시각: `2026-06-01 11:47 UTC`
- 모델/기술: Qwen2.5-7B-Instruct + bge-reranker-v2-m3; 내부 알고리즘 수정; leaderboard MAP 0.9235
- submission: `results/ensemble_candidates/normalized/T3_reranker_routed_260527_submission.jsonl`
- voting: `results/ensemble_candidates/reranker_routed_submission_voting-260527.jsonl`
- scores: `results/ensemble_candidates/reranker_routed_scores-260527.csv`
- 메모: 팀원 후보 3. top100 voting 보유.

### Submission 변화량

| 항목 | 값 |
| --- | ---: |
| candidate rows | 220 |
| skipped rows | 26 |
| skip ids match anchor | False |
| ordered top3 동일 | 193 / 220 |
| top1 동일 | 210 / 220 |
| top3 set 동일 | 197 / 220 |
| changed top3 | 27 |
| changed top1 | 10 |
| avg top3 overlap | 2.541 |
- changed eval_id sample: `3, 12, 16, 26, 33, 37, 44, 54, 55, 66, 71, 81, 93, 97, 98, 107, 206, 237, 243, 249`

### Voting 파일 상태

| 항목 | 값 |
| --- | ---: |
| evals | 194 |
| rows | 19400 |
| min/max rows per eval | 100 / 100 |
| score fields | `cosine_similarity` |

### Anchor Voting TopN 비교

| 항목 | 값 |
| --- | ---: |
| common evals | 194 |
| avg topN overlap | 52.268 |
| min/max topN overlap | 11 / 81 |
| exact order | 0 |
| exact set | 0 |
| avg candidate-only docs | 47.732 |

### 1:1 앙상블 투입 판단

- 판정: **조건부 추천**
- 근거: skip row가 anchor와 다릅니다. 일반대화 외 science row가 비었는지 확인하고, E1 포함 앙상블 입력으로만 쓰는 편이 안전합니다.
- 근거: top1은 대부분 보존하면서 top3 diversity가 있습니다.
- 근거: topN 후보 다양성이 있어 1:1 앙상블 후보로 볼 수 있습니다.

## T2_reranker_routed_maxlen512

- 기록 시각: `2026-06-01 11:47 UTC`
- 모델/기술: Qwen2.5-7B-Instruct + bge-reranker-v2-m3; reranker max_length 384->512; leaderboard MAP 0.9205
- submission: `results/ensemble_candidates/normalized/T2_reranker_routed_maxlen512_submission.jsonl`
- voting: `results/ensemble_candidates/reranker_routed_submission_maxlen512_voting.jsonl`
- scores: `results/ensemble_candidates/reranker_routed_scores_maxlen512.csv`
- 메모: 팀원 후보 2. top100 voting 보유.

### Submission 변화량

| 항목 | 값 |
| --- | ---: |
| candidate rows | 220 |
| skipped rows | 27 |
| skip ids match anchor | False |
| ordered top3 동일 | 192 / 220 |
| top1 동일 | 209 / 220 |
| top3 set 동일 | 197 / 220 |
| changed top3 | 28 |
| changed top1 | 11 |
| avg top3 overlap | 2.536 |
- changed eval_id sample: `3, 12, 26, 33, 37, 44, 54, 55, 66, 71, 81, 89, 93, 97, 98, 107, 206, 237, 241, 243`

### Voting 파일 상태

| 항목 | 값 |
| --- | ---: |
| evals | 193 |
| rows | 19300 |
| min/max rows per eval | 100 / 100 |
| score fields | `cosine_similarity` |

### Anchor Voting TopN 비교

| 항목 | 값 |
| --- | ---: |
| common evals | 193 |
| avg topN overlap | 52.321 |
| min/max topN overlap | 12 / 81 |
| exact order | 0 |
| exact set | 0 |
| avg candidate-only docs | 47.679 |

### 1:1 앙상블 투입 판단

- 판정: **조건부 추천**
- 근거: skip row가 anchor와 다릅니다. 일반대화 외 science row가 비었는지 확인하고, E1 포함 앙상블 입력으로만 쓰는 편이 안전합니다.
- 근거: top1은 대부분 보존하면서 top3 diversity가 있습니다.
- 근거: topN 후보 다양성이 있어 1:1 앙상블 후보로 볼 수 있습니다.

## T1_FULL_HYDE_QE_BGE_GEMMA

- 기록 시각: `2026-06-01 21:30 UTC`
- 모델/기술: Qwen3-Embedding-8B + Qwen HyDE/QE count 5 + bge-reranker-v2-gemma full top100
- submission: `results/t1_full_qwen_hyde_qe_bge_gemma_submission.jsonl`
- voting: `results/t1_full_qwen_hyde_qe_bge_gemma_submission_voting.jsonl`
- scores: `results/t1_full_qwen_hyde_qe_bge_gemma_scores.csv`

### Submission 변화량

| 항목 | 값 |
| --- | ---: |
| candidate rows | 220 |
| skipped rows | 20 |
| skip ids match anchor | True |
| ordered top3 동일 | 50 / 220 |
| top1 동일 | 197 / 220 |
| top3 set 동일 | 80 / 220 |
| changed top3 | 170 |
| changed top1 | 23 |
| avg top3 overlap | 1.864 |
- changed eval_id sample: `0, 1, 3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 20, 21, 22, 23`

### Voting 파일 상태

| 항목 | 값 |
| --- | ---: |
| evals | 200 |
| rows | 20000 |
| min/max rows per eval | 100 / 100 |
| score fields | `bge_rerank_score, cosine_similarity, dense_score, expansion_dense_score, original_dense_score` |
- candidate_source: original:13070, original+expanded:6544, expanded:386
- match_type: original:13926, qe3:1180, qe4:1112, qe2:1100, qe1:950, qe5:930
- rerank_text_source: original_content:20000

### Anchor Voting TopN 비교

| 항목 | 값 |
| --- | ---: |
| common evals | 200 |
| avg topN overlap | 44.200 |
| min/max topN overlap | 10 / 73 |
| exact order | 0 |
| exact set | 0 |
| avg candidate-only docs | 55.800 |

### 1:1 앙상블 투입 판단

- 판정: **주의**
- 근거: top3 변경이 큽니다: 170 rows.
- 근거: topN 후보 다양성이 있어 1:1 앙상블 후보로 볼 수 있습니다.

### 추가 분석

이번 실험은 T1_full dense-only에 local BM25 sparse 후보를 더해, 원래 T1의 `hybrid + HyDE + QE` 신호에 가까워지는지 확인한 것입니다. 단, 구현은 Elasticsearch sparse가 아니라 로컬 BM25-style retriever이고, 이 시점의 구현은 sparse 30% / dense 70% score fusion이 아니라 sparse 후보 route-union 방식이었습니다. 따라서 T1을 완전히 복제한 실험은 아닙니다.

초기 산출물은 sparse 후보가 일반대화 skip row까지 되살리는 문제가 있었습니다. 이후 `results/t1_full_hybrid_qwen_hyde_qe_bm25_bge_gemma_skipfix_submission.jsonl` 및 skipfix voting/scores를 만들어 일반대화 20개를 다시 `topk=[]`로 맞췄고, 코드에도 같은 문제가 반복되지 않도록 sparse union 단계에 skip guard를 추가했습니다.

T1_full 대비 변화:

| 비교 | ordered top3 동일 | top1 동일 | top3 set 동일 | changed top3 | changed top1 | avg top3 overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T1_full vs E11 | 203/220 | 219/220 | 203/220 | 17 | 1 | 2.645 |
| E1 vs E11 | 50/220 | 198/220 | 81/220 | 170 | 22 | 1.886 |
| T1 original vs E11 | 80/220 | 200/220 | 113/220 | 140 | 20 | 2.123 |

현재 best인 `rank_score_e1_t1_a08_top1fixed`가 E1에서 바꾼 row는 59개입니다. E11이 E1에서 바꾼 row는 170개이며, 이 중 best 변화와 겹치는 row는 56개입니다. T1_full dense-only는 55개를 겹쳤으므로 sparse 추가로 best-change 재현이 1개 늘었지만, 동시에 extra change가 114개로 여전히 큽니다.

E1+E11 앙상블 산출물:

- raw: `results/rank_score_e1_t1full_hybrid_bm25_a08_w020_submission.jsonl`
- top1 fixed: `results/rank_score_e1_t1full_hybrid_bm25_a08_w020_top1fixed_submission.jsonl`
- scores: `results/rank_score_e1_t1full_hybrid_bm25_a08_w020_scores.csv`
- voting: `results/rank_score_e1_t1full_hybrid_bm25_a08_w020_submission_voting.jsonl`

E1+E11 top1fixed 비교:

| 비교 | ordered top3 동일 | top1 동일 | top3 set 동일 | changed top3 | changed top1 | avg top3 overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E1 vs E1+E11 | 175/220 | 220/220 | 181/220 | 45 | 0 | 2.536 |
| Best vs E1+E11 | 146/220 | 220/220 | 169/220 | 74 | 0 | 2.491 |

E1+E11 top1fixed는 best의 59개 변화 중 18개만 재현했습니다. E1+T1_full dense-only보다 변화량은 커졌지만, 원래 T1이 만든 best-change를 충분히 따라가지 못했습니다.

판단:

- E11 단독 제출은 위험합니다. E1 대비 top1 변경이 22개이고 sparse-only 후보가 top3에도 들어옵니다.
- `E1+E11 a08 w020 top1fixed`는 제출 가능 파일이지만, 현재 best를 넘길 가능성은 낮아 보입니다.
- E11은 top100 diversity가 크므로 최종 앙상블에서 낮은 weight 후보로는 쓸 수 있습니다. 다만 T1을 대체하는 주력 후보보다는, T1과 다른 sparse candidate pool을 제공하는 보조 후보로 보는 편이 맞습니다.

## 2026-06-02 T1 70/30 Hybrid 재현 패치

팀원 T1의 hybrid 설정이 sparse 30%, dense 70%로 확인되어 `rag_t1_full_hyde_qe.py`와 `query_expansion_retrieval.py`를 수정했습니다.

기존 E11은 sparse 후보를 dense/HyDE-QE 후보에 union한 뒤 route 우선순위로 후보 pool을 잘랐습니다. 새 패치는 sparse 후보가 있는 경우 query 내부에서 dense score와 sparse score를 각각 min-max 정규화하고, 아래 점수로 candidate pool을 자릅니다.

```text
hybrid_candidate_score = 0.7 * dense_norm + 0.3 * sparse_norm
```

추가 옵션:

- `--sparse-fusion-mode weighted`: 새 기본값입니다. dense 70%, sparse 30% weighted hybrid candidate selection을 사용합니다.
- `--sparse-fusion-mode route`: 과거 E11 route-union 방식을 재현합니다.
- `--hybrid-dense-weight 0.7`
- `--hybrid-sparse-weight 0.3`

권장 실행:

```bash
python rag_t1_full_hyde_qe.py \
  --qwen-rewrite-backend vllm \
  --hyde-qe-backend vllm \
  --original-candidate-n 100 \
  --expansion-candidate-n 20 \
  --sparse-candidate-n 100 \
  --sparse-fusion-mode weighted \
  --hybrid-dense-weight 0.7 \
  --hybrid-sparse-weight 0.3 \
  --max-candidates 220 \
  --qe-count 5 \
  --reranker-batch-size 2 \
  --output-path results/t1_full_hybrid70_30_qwen_hyde_qe_bm25_bge_gemma_submission.jsonl \
  --scores-path results/t1_full_hybrid70_30_qwen_hyde_qe_bm25_bge_gemma_scores.csv
```

이 패치 후의 산출물은 E12로 기록합니다. E12는 기존 E11보다 T1 설명에 더 가깝지만, sparse retriever 자체는 여전히 local BM25라 팀원 T1의 exact sparse 구현과 같다고 단정하면 안 됩니다.

### 추가 분석

- 최종 submission은 `220 rows`, 일반대화 skip은 `20 rows`로 E1과 일치합니다.
- voting은 `200 eval_id * top100 = 20,000 rows`로 정상 top100 구조입니다.
- scores도 `20,000 rows`이며 `bge_rerank_score`, `dense_score`, `original_dense_score`, `expansion_dense_score`를 모두 포함합니다.
- HyDE/QE cache는 `220 rows`이고, skip되지 않은 `200 rows`에 HyDE/QE가 생성됐습니다.
- QE 개수는 대부분 5개입니다. `197 rows`는 QE 5개, `3 rows`는 QE 4개, 일반대화 20개는 0개입니다.
- `results/hyde_qe_queries_qwen_qwen3-8b_qe5_multiturn_vllm.jsonl`은 예전 파일명으로 생성됐지만 실제 내용은 search 대상 row 전체입니다. 재사용을 위해 같은 내용을 `results/hyde_qe_queries_qwen_qwen3-8b_qe5_searchrows_vllm.jsonl`로 복사했습니다.

candidate source 분포:

| 구분 | rows |
| --- | ---: |
| `original` | 13,070 |
| `original+expanded` | 6,544 |
| `expanded` | 386 |

top3 source 분포:

| rank | 분포 |
| --- | --- |
| 1 | `original+expanded` 199, `original` 1 |
| 2 | `original+expanded` 181, `original` 17, `expanded` 2 |
| 3 | `original+expanded` 171, `original` 28, `expanded` 1 |

해석:

- HyDE/QE가 후보 pool에는 강하게 반영됐습니다.
- top3 대부분이 `original+expanded`라서 expanded query가 원문 후보를 reinforce하는 효과가 큽니다.
- 하지만 E1 대비 changed top3가 `170`, changed top1이 `23`이라 단독 제출은 위험합니다.
- 현재 best ensemble 대비도 changed top3가 `165`, changed top1이 `23`입니다.
- 원래 T1 top3-only와도 ordered top3 동일이 `79/220`에 그쳐, T1_full은 단순 복제가 아니라 훨씬 다른 후보를 만듭니다.

생성한 보수 후보:

- `results/t1_full_qwen_hyde_qe_bge_gemma_top1fixed_submission.jsonl`
- E1 top1을 고정하고 T1_full top2/top3만 반영합니다.
- E1 대비 changed top3 `163`, changed top1 `0`
- 현재 best 대비 changed top3 `155`, changed top1 `0`

판단:

- `T1_full` 단독 제출은 비추천입니다.
- `T1_full_top1fixed`도 changed top3가 너무 커서 바로 제출하기에는 공격적입니다.
- 앙상블 재료로는 매우 가치가 있습니다. top100 voting/scores가 정상이고 E1과 top100 overlap 평균이 `44.2`라 후보 diversity가 큽니다.
- 다음 단계는 `T1_full`을 E1에 낮은 weight로 넣은 Rank+score hybrid를 만들고, E1 top1 fixed 후 제출 후보를 평가하는 것입니다.
- 시작 weight는 기존 T1보다 더 낮게 둡니다. 기존 T1 top3-only는 `T1 weight 0.20`이 좋았지만, T1_full은 훨씬 공격적이므로 `0.05~0.12` 범위가 적절합니다.

## 2026-06-01 T1 vs T1_full 비교와 대체 실험

원래 T1은 top3-only 산출물이고, T1_full은 같은 계열을 top100 voting/scores까지 확장한 dense-only 재현 실험입니다. 둘은 같은 후보가 아니라 꽤 다른 후보로 봐야 합니다.

T1 원본과 T1_full 비교:

| 비교 | ordered top3 동일 | top1 동일 | top3 set 동일 | changed top3 | changed top1 | avg top3 overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T1 vs T1_full | 79/220 | 199/220 | 110/220 | 141 | 21 | 2.091 |
| E1 vs T1 원본 | 45/220 | 195/220 | 68/220 | 175 | 25 | 1.818 |
| E1 vs T1_full | 50/220 | 197/220 | 80/220 | 170 | 23 | 1.864 |

해석:

- T1_full은 T1을 완전히 복제한 것이 아니라, T1 계열의 새로운 full-rank 후보입니다.
- T1_full은 E1과도 T1 원본과도 많이 다릅니다.
- 다만 top1 변경이 크므로 단독 제출이나 높은 weight 앙상블은 위험합니다.

기존 best `E1+T1 a08 top1fixed`에서 T1을 T1_full(E9)으로 대체한 파일을 만들었습니다. 설정은 `E1 weight=5.0`, `alpha=0.8`, `rrf_k=60`이고, E1 top1을 복원했습니다.

| 파일 | E9 weight | E1 대비 changed top3/top1 | 현재 best 대비 changed top3/top1 | 판단 |
| --- | ---: | ---: | ---: | --- |
| `results/rank_score_e1_t1full_a08_w005_top1fixed_submission.jsonl` | 0.05 | 0 / 0 | 59 / 0 | E1과 동일. 제출 가치 없음 |
| `results/rank_score_e1_t1full_a08_w008_top1fixed_submission.jsonl` | 0.08 | 14 / 0 | 66 / 0 | 매우 보수적 |
| `results/rank_score_e1_t1full_a08_w010_top1fixed_submission.jsonl` | 0.10 | 20 / 0 | 71 / 0 | 보수 후보 |
| `results/rank_score_e1_t1full_a08_w012_top1fixed_submission.jsonl` | 0.12 | 22 / 0 | 70 / 0 | 보수 후보 |
| `results/rank_score_e1_t1full_a08_w015_top1fixed_submission.jsonl` | 0.15 | 24 / 0 | 72 / 0 | 보수 후보 |
| `results/rank_score_e1_t1full_a08_w020_top1fixed_submission.jsonl` | 0.20 | 28 / 0 | 74 / 0 | 대체 실험 제출 후보 |

판단:

- T1을 T1_full로 단순 대체하면 현재 best의 T1 신호를 그대로 대체한다기보다, E1에 가까운 별도 보정 후보가 됩니다.
- 기존 best는 E1 대비 changed top3가 `59`였고 MAP `0.9402`를 만들었습니다. T1_full 대체 후보는 최대 `28`개만 바꾸므로 상승폭은 더 작을 가능성이 큽니다.
- 그래도 top1을 바꾸지 않고 T1 원본과 다른 후보를 제공하므로, 제출 횟수 여유가 있으면 `w020` 하나를 확인할 가치는 있습니다.
- 우선순위는 `rank_score_e1_t1full_a08_w020_top1fixed` > `w015` > `w012`입니다. `w005`는 E1과 동일하므로 제외합니다.
- 더 유망한 방향은 T1을 T1_full로 완전히 대체하는 것보다, 현재 best `E1+T1 a08 top1fixed`에 T1_full을 낮은 weight로 추가해 T1 원본이 주는 좋은 top2/top3 신호를 유지하는 것입니다.

### T1_full 대체 제출 결과

`results/rank_score_e1_t1full_a08_w020_top1fixed_submission.jsonl` 리더보드 결과는 MAP `0.9356`, MRR `0.9394`로 E1 단독과 동일했습니다. 현재 best인 `results/rank_score_e1_t1_a08_top1fixed_submission.jsonl`의 MAP `0.9402`, MRR `0.9424`보다 낮습니다.

차이 분석:

| 비교 | ordered top3 동일 | changed top3 | top1 동일 | avg top3 overlap |
| --- | ---: | ---: | ---: | ---: |
| E1 vs best(E1+T1) | 161/220 | 59 | 220/220 | 2.559 |
| E1 vs E1+T1_full w020 | 192/220 | 28 | 220/220 | 2.627 |
| best(E1+T1) vs E1+T1_full w020 | 146/220 | 74 | 220/220 | 2.505 |

E1 기준 변경 row를 비교하면 best는 `59`개를 바꿨고, T1_full w020은 `28`개만 바꿨습니다. 두 실험이 공통으로 바꾼 row는 `10`개뿐이며, best가 바꿨지만 T1_full w020이 놓친 row가 `49`개입니다. 반대로 T1_full w020만 바꾼 row도 `18`개 있어, 기존 T1이 만든 유효한 top2/top3 보정 패턴을 T1_full이 그대로 재현하지 못했습니다.

해석:

- `T1_full`은 T1의 상위호환이 아니라 T1 계열의 별도 후보입니다.
- 기존 best의 상승은 T1 top3-only 산출물이 만든 특정 rank2/rank3 보정에서 나왔고, T1_full w020은 그 보정 row의 대부분을 복원하지 못했습니다.
- top1은 모두 E1로 고정되어 있으므로 MRR 개선 여지는 제한적이고, MAP는 top2/top3 보정 품질에 좌우됩니다.
- 이번 결과는 `T1_full`을 T1 대신 넣는 전략이 실패했다는 의미입니다. 다만 T1_full의 top100 후보 다양성은 남아 있으므로, 다음에 쓴다면 T1을 대체하지 말고 현재 best `E1+T1 a08 top1fixed`에 아주 낮은 weight로 추가하는 방식이 더 타당합니다.

## E10_E1_HYDE_QE_UNION

- 기록 시각: `2026-06-01 22:38 UTC`
- 모델/기술: BGE-M3 + Qwen rewrite + Qwen HyDE/QE count 5 + original top100 plus expansion top20 union + BGE reranker
- submission: `results/dense_bge_qwen_rewrite_bge_rerank_hyde_qe_union_submission.jsonl`
- voting: `results/dense_bge_qwen_rewrite_bge_rerank_hyde_qe_union_submission_voting.jsonl`
- scores: `results/dense_bge_qwen_rewrite_bge_rerank_hyde_qe_union_scores.csv`

### Submission 변화량

| 항목 | 값 |
| --- | ---: |
| candidate rows | 220 |
| skipped rows | 20 |
| skip ids match anchor | True |
| ordered top3 동일 | 218 / 220 |
| top1 동일 | 220 / 220 |
| top3 set 동일 | 218 / 220 |
| changed top3 | 2 |
| changed top1 | 0 |
| avg top3 overlap | 2.718 |
- changed eval_id sample: `206, 280`

### Voting 파일 상태

| 항목 | 값 |
| --- | ---: |
| evals | 200 |
| rows | 20000 |
| min/max rows per eval | 100 / 100 |
| score fields | `bge_rerank_score, cosine_similarity, dense_score, expansion_dense_score, original_dense_score` |
- candidate_source: original:12007, original+expanded:7060, expanded:933
- match_type: original:13050, hyde:1502, qe3:1147, qe4:1109, qe2:1102, qe1:1051
- rerank_text_source: original_content:20000

### Anchor Voting TopN 비교

| 항목 | 값 |
| --- | ---: |
| common evals | 200 |
| avg topN overlap | 95.335 |
| min/max topN overlap | 76 / 100 |
| exact order | 36 |
| exact set | 48 |
| avg candidate-only docs | 4.665 |

### 1:1 앙상블 투입 판단

- 판정: **후순위**
- 근거: top3 변화가 너무 작아 1:1 앙상블 개선 여지가 낮습니다.

### 추가 분석

`E10`은 E1 구조에 HyDE/QE 후보를 추가한 ablation입니다. 결과적으로 후보 pool은 넓어졌지만 BGE reranker가 최종 top3에서는 거의 E1을 유지했습니다.

현재 best와의 비교:

| 비교 | ordered top3 동일 | top1 동일 | top3 set 동일 | changed top3 | changed top1 | avg top3 overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E1 vs E10 | 218/220 | 220/220 | 218/220 | 2 | 0 | 2.718 |
| Best vs E10 | 159/220 | 220/220 | 181/220 | 61 | 0 | 2.550 |

top3 source 분포:

| rank | source 분포 | match_type 주요 분포 |
| --- | --- | --- |
| 1 | `original+expanded` 199, `original` 1 | hyde 58, original 31, qe1 28, qe2 23 |
| 2 | `original+expanded` 194, `original` 5, `expanded` 1 | hyde 56, original 41, qe2 24 |
| 3 | `original+expanded` 183, `original` 16, `expanded` 1 | original 48, hyde 47, qe1 25, qe4 25 |

changed eval_id:

- `206`: rank3가 기계 관련 문서에서 병렬 회로 문서로 바뀌었습니다. query가 `오토마톤의 특징`이라 둘 다 정답 가능성은 낮아 보이며, top1은 동일합니다.
- `280`: Dmitri Ivanovsky query에서 rank2가 인물 관련 generic 문서로 바뀌고 기존 rank2가 rank3로 밀렸습니다. top1은 동일하지만 rank2 변경이 유리하다고 보기 어렵습니다.

판단:

- 단독 제출 가치는 낮습니다. 바뀐 row가 2개뿐이고, 두 변경 모두 명확한 개선으로 보이지 않습니다.
- `top1fixed` 후처리를 만들었지만 E10은 이미 E1 top1과 완전히 같아서 `results/dense_bge_qwen_rewrite_bge_rerank_hyde_qe_union_top1fixed_submission.jsonl`은 원본 E10과 동일합니다.
- 앙상블 재료로도 E1과 top100 overlap 평균이 `95.335`라 diversity가 작습니다.
- 다만 HyDE/QE가 top100 후보를 약간 보강하므로, 특정 query rescue 분석에는 사용할 수 있습니다. 제출 후보 우선순위는 T1_full 계열보다 낮습니다.

## E11_T1_FULL_HYBRID_BM25

- 기록 시각: `2026-06-01 23:33 UTC`
- 모델/기술: Qwen3-Embedding-8B + local BM25 sparse + Qwen HyDE/QE count 5 + bge-reranker-v2-gemma
- submission: `results/t1_full_hybrid_qwen_hyde_qe_bm25_bge_gemma_skipfix_submission.jsonl`
- voting: `results/t1_full_hybrid_qwen_hyde_qe_bm25_bge_gemma_skipfix_submission_voting.jsonl`
- scores: `results/t1_full_hybrid_qwen_hyde_qe_bm25_bge_gemma_skipfix_scores.csv`
- 메모: T1_full에 local BM25 sparse 후보를 union해 원래 T1 hybrid 신호에 가까워지는지 검증. 원본 산출물은 sparse가 skip row를 되살리는 문제가 있어 skipfix 산출물을 기준으로 분석함.

### Submission 변화량

| 항목 | 값 |
| --- | ---: |
| candidate rows | 220 |
| skipped rows | 20 |
| skip ids match anchor | True |
| ordered top3 동일 | 50 / 220 |
| top1 동일 | 198 / 220 |
| top3 set 동일 | 81 / 220 |
| changed top3 | 170 |
| changed top1 | 22 |
| avg top3 overlap | 1.886 |
- changed eval_id sample: `0, 1, 3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 20, 21, 22, 23`

### Voting 파일 상태

| 항목 | 값 |
| --- | ---: |
| evals | 200 |
| rows | 20000 |
| min/max rows per eval | 100 / 100 |
| score fields | `bge_rerank_score, cosine_similarity, dense_score, expansion_dense_score, original_dense_score, sparse_score` |
- candidate_source: original:7071, sparse:4946, original+expanded:3711, original+expanded+sparse:2174, original+sparse:1832, expanded:238
- match_type: original:9693, sparse:4946, qe3:1057, qe4:974, qe2:955, qe1:837
- rerank_text_source: original_content:20000

### Anchor Voting TopN 비교

| 항목 | 값 |
| --- | ---: |
| common evals | 200 |
| avg topN overlap | 47.040 |
| min/max topN overlap | 10 / 75 |
| exact order | 0 |
| exact set | 0 |
| avg candidate-only docs | 52.960 |

### 1:1 앙상블 투입 판단

- 판정: **주의**
- 근거: top3 변경이 큽니다: 170 rows.
- 근거: topN 후보 다양성이 있어 1:1 앙상블 후보로 볼 수 있습니다.

## Confidence Gate 수동 판정

- 기록 시각: `2026-06-02 09:10 UTC`
- 기준 best: `results/rank_score_e1_t1_a08_top1fixed_submission.jsonl`
- 비교 파일:
  - `results/conf_gate_e1_t1_a08_m002_submission.jsonl`
  - `results/conf_gate_e1_t1_a08_m005_submission.jsonl`
  - `results/conf_gate_e1_t1_a08_m008_submission.jsonl`
- 상세 판정:
  - `reports/conf_gate_manual_judgment.md`
  - `reports/conf_gate_manual_judgment.csv`
  - `reports/conf_gate_best_diff_context.md`

정답 라벨이 없으므로 query와 top3 문서 내용을 직접 비교했습니다.
판정 기준은 생성 답변 품질이 아니라 MAP 관점의 top3 문서 적합성과 rank 순서입니다.

| variant | best가 더 적절 | gate가 더 적절 | 비슷/판단 어려움 | best와 다른 rows |
| --- | ---: | ---: | ---: | ---: |
| m002 | 13 | 4 | 1 | 18 |
| m005 | 5 | 2 | 0 | 7 |
| m008 | 3 | 2 | 0 | 5 |

해석:

- `m002`는 best 대비 top3를 가장 많이 바꿨지만, 직접 판정한 row 중 best가 더 적절한 경우가 훨씬 많았습니다. 공격적으로 바꾼 만큼 오답 후보를 끌어올리는 위험이 큽니다.
- `m005`는 변경 row가 줄었지만 best 우세가 `5/7`이라 제출 우선순위가 낮습니다.
- `m008`은 gate 우세 비율이 가장 낫지만 변경 row가 5개뿐이고, 그중 best 우세가 3개라 현재 best를 넘길 근거가 약합니다.

의사결정:

- 기존 confidence gate 3종은 현재 best를 개선할 가능성이 낮다고 판단합니다.
- 특히 `changed top3` 수만으로 제출 우선순위를 정하면 안 됩니다. 변경된 row에서 실제 문서 적합성이 좋아졌는지 확인해야 합니다.
- 다음 앙상블은 이 gate 파일을 제출하기보다, `best top1 fixed + T1 계열 보조` 구조는 유지하되 confidence gate 조건을 새로 설계하거나, 더 다양한 고품질 후보를 확보하는 쪽이 낫습니다.

## Per-query Confidence Gating + 제한적 Consensus Boost

- 기록 시각: `2026-06-02 09:30 UTC`
- 패치 파일: `ensemble_per_query_confidence_gating.py`
- 목적: 기존 Per-query confidence gating이 E1 margin만 보고 best의 top2/top3를 되돌리면서, 실제로는 best가 더 적절한 row까지 손상시키는 문제를 줄입니다.
- 방식: E1 margin이 커서 anchor로 되돌리려는 slot이라도, 별도 support voting 파일들이 base 후보를 충분히 지지하면 base 후보를 유지합니다.

추가 옵션:

```text
--support-voting NAME=path
--support-top-n
--consensus-min-support
--consensus-score-delta
```

생성한 후보:

| 파일 | support | best 대비 changed top3 | top1 변경 | 수동 판정상 changed row 품질 |
| --- | --- | ---: | ---: | --- |
| `results/conf_gate_cons_t2t3_e1_t1_a08_m005_s2_top5_d0_submission.jsonl` | T2, T3 top5 | 7 | 0 | m005와 동일. best 우세 5, gate 우세 2 |
| `results/conf_gate_cons_t2t3e12_e1_t1_a08_m005_s2_top5_d0_submission.jsonl` | T2, T3, E12 top5 | 5 | 0 | m008과 동일한 changed set. best 우세 3, gate 우세 2 |
| `results/conf_gate_cons_t2t3e12_e1_t1_a08_m005_s2_top5_d005_submission.jsonl` | T2, T3, E12 top5, score delta 0.05 | 5 | 0 | 위와 동일 |

해석:

- T2/T3만 support로 쓰면 consensus가 m005의 나쁜 변경을 걸러내지 못했습니다.
- E12까지 넣으면 changed row가 7개에서 5개로 줄어 m008과 비슷해졌지만, 여전히 직접 판정상 best 우세가 `3/5`입니다.
- 현재 구현의 consensus는 "여러 모델이 같은 문서를 봤는가"를 확인할 수 있지만, 그 지지가 실제 정답성 개선으로 이어지는지까지는 충분히 구분하지 못했습니다.

의사결정:

- 위 세 후보는 현재 best `0.9402 / 0.9424`를 넘길 근거가 약하므로 제출 보류합니다.
- 다음 단계는 단순 support count를 늘리는 것이 아니라, gate 후보가 best보다 좋은 row의 공통 조건을 찾는 쪽입니다.
- 현재 남은 제출을 아끼려면 T3 단순 추가보다, `best top1 fixed` 구조를 유지하면서 T1 후보를 대체하지 않는 낮은 weight 보조 후보 또는 더 정교한 row-level rescue 조건을 먼저 검증합니다.

### T2 제외 support 재실험

T2는 T3의 하위/근접 버전이고, 사용자가 T2 제외를 요청했으므로 support 모델을 `T3 + E6 + E7 + T4`로 바꿔 재실험했습니다.
여기서 support 모델은 최종 top3 후보를 직접 추가하는 모델이 아니라, E1로 되돌릴지 best의 변경을 유지할지 판단하는 보조 evidence입니다.

생성한 후보:

| 파일 | margin | support | best 대비 changed top3 | 수동 판정 |
| --- | ---: | --- | ---: | --- |
| `results/conf_gate_cons_t3e6e7t4_e1_t1_a08_m005_s2_top5_d0_submission.jsonl` | 0.05 | T3, E6, E7, T4 top5 | 3 (`69,273,304`) | gate 우세 2, best 우세 1 |
| `results/conf_gate_cons_t3e6e7t4_e1_t1_a08_m008_s2_top5_d0_submission.jsonl` | 0.08 | T3, E6, E7, T4 top5 | 2 (`273,304`) | gate 우세 2, best 우세 0 |
| `results/conf_gate_cons_t3e6e7t4_e1_t1_a08_m010_s2_top5_d0_submission.jsonl` | 0.10 | T3, E6, E7, T4 top5 | 2 (`273,304`) | gate 우세 2, best 우세 0 |

해석:

- T2/E12를 넣은 consensus보다 T3/E6/E7/T4 support가 더 좋았습니다.
- `m005` 계열은 row `69`까지 되돌리는데, 수동 판정상 이 row는 best가 더 적절해 보여 위험합니다.
- `m008`과 `m010`은 best 대비 `273`, `304`만 바꾸며 둘 다 수동 판정에서 gate가 더 좋아 보였던 row입니다.
- `m008`과 `m010`은 최종 top3가 동일하므로 둘 중 하나만 제출하면 됩니다.

의사결정:

- 새 1순위 제출 후보는 `results/conf_gate_cons_t3e6e7t4_e1_t1_a08_m008_s2_top5_d0_submission.jsonl`입니다.
- 이 후보는 top1을 유지하고, best 대비 2개 row만 바꾸므로 상승폭은 작을 수 있지만 제출 리스크도 낮습니다.
- 수동 판정이 ground truth와 어긋날 수 있으므로 낙관은 금물이지만, 이전 `m005/m008` 단독 gate보다 제출 근거는 훨씬 낫습니다.

## Best + 단일 후보 추가 실험

- 기록 시각: `2026-06-02 09:45 UTC`
- 기준 best: `results/rank_score_e1_t1_a08_top1fixed_submission.jsonl`
- 공통 설정: `E1 weight=5.0`, `T1 weight=0.20`, `alpha=0.8`, `rrf_k=60`, E1 top1 fixed
- 패치: `ensemble_rank_score_hybrid.py`에 `--top1-source-submission` 옵션을 추가해 최종 submission의 top1을 E1 기준으로 복원할 수 있게 했습니다.
- 상세 리포트:
  - `reports/best_plus_single_model_variants.md`
  - `reports/best_plus_single_model_variants.csv`

생성 파일:

| 후보 | 추가 weight | submission | best 대비 changed top3 | top1 변경 | 판단 |
| --- | ---: | --- | ---: | ---: | --- |
| T3 | 0.15 | `results/rank_score_best_plus_t3_a08_w015_top1fixed_submission.jsonl` | 6 | 0 | 기존 `rank_score_e1_t1_t3_a08_t3w015_top1fixed`와 동일. 제출 우선순위 낮음 |
| T3 | 0.08 | `results/rank_score_best_plus_t3_a08_w008_top1fixed_submission.jsonl` | 6 | 0 | w0.15와 최종 top3 동일 |
| E6 | 0.10 | `results/rank_score_best_plus_e6_a08_w010_top1fixed_submission.jsonl` | 18 | 0 | 너무 많이 흔들어 위험 |
| E6 | 0.05 | `results/rank_score_best_plus_e6_a08_w005_top1fixed_submission.jsonl` | 8 | 0 | 낮춰도 known bad-change row가 포함되어 후순위 |
| E7 | 0.10 | `results/rank_score_best_plus_e7_a08_w010_top1fixed_submission.jsonl` | 3 | 0 | row 95까지 추가 변경. 제출 가능성은 있으나 w0.05가 더 안전 |
| E7 | 0.05 | `results/rank_score_best_plus_e7_a08_w005_top1fixed_submission.jsonl` | 2 | 0 | 가장 보수적인 단일 후보 추가 실험 |
| T4 | 0.10 | `results/rank_score_best_plus_t4_a08_w010_top1fixed_submission.jsonl` | 11 | 0 | T4 리스크 대비 변경이 큼 |
| T4 | 0.05 | `results/rank_score_best_plus_t4_a08_w005_top1fixed_submission.jsonl` | 7 | 0 | 낮은 weight도 known best 우세 row 포함 |

해석:

- T3 추가는 새 다양성을 만들지 못했습니다. w0.08과 w0.15가 동일하고, 기존 T3 추가 실험과도 동일합니다.
- E6/T4는 낮은 weight에서도 best 대비 변경 row가 많고, 이미 수동 판정상 best가 더 나았던 row를 포함해 제출 우선순위가 낮습니다.
- E7은 w0.05에서 best 대비 2개 row만 바꾸며 top1을 유지합니다. row `25`는 E7 후보가 더 좋아 보이고, row `72`는 판단이 애매합니다. 공격성을 조금 높인 w0.10은 row `95`까지 추가로 바꾸며 이 row도 E7 후보가 나빠 보이지는 않습니다.

의사결정:

- 현재 제출 우선순위는 `conf_gate_cons_t3e6e7t4...m008`이 1순위, `rank_score_best_plus_e7_a08_w005_top1fixed`가 2순위입니다.
- 더 공격적으로 한 번 시도한다면 `rank_score_best_plus_e7_a08_w010_top1fixed`를 3순위로 둡니다.
- E6/T4 단일 추가와 T3 단순 추가는 이번 제출 라운드에서는 후순위입니다.

### E7 low-weight 제출 결과

`results/rank_score_best_plus_e7_a08_w010_top1fixed_submission.jsonl` 리더보드 결과는 public 기준 현재 best와 동일했습니다.

| 파일 | MAP | MRR | 해석 |
| --- | ---: | ---: | --- |
| `results/rank_score_best_plus_e7_a08_w010_top1fixed_submission.jsonl` | 0.9402 | 0.9424 | best와 동점 |

해석:

- E7 w0.10은 best 대비 `25,72,95` 세 row만 바꿨고 top1은 유지했습니다.
- 동점 결과는 해당 3개 변경이 public ground truth에서 점수 차이를 만들지 못했거나, 개선/손실이 서로 상쇄되었을 가능성을 의미합니다.
- E7 w0.05는 w0.10의 subset인 `25,72`만 바꾸므로, 추가 제출해도 새 정보를 많이 얻기 어렵습니다.

의사결정:

- `rank_score_best_plus_e7_a08_w005_top1fixed_submission.jsonl`은 제출 우선순위를 낮춥니다.
- 다음 제출은 미세 변경 후보보다, 기존 best를 만든 T1 신호를 조금 더 강하게 주는 `rank_score_e1_t1_a07_top1fixed_submission.jsonl` 또는 중간 weight 후보를 우선 검토합니다.

### Best + 단일 후보 추가 final 결과 회고

사용자가 아래 네 파일의 public/final 결과를 공유했습니다.

| 파일 | public MAP | public MRR | final MAP | final MRR | best 대비 changed top3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `results/rank_score_best_plus_e6_a08_w010_top1fixed_submission.jsonl` | 0.9402 | 0.9424 | 0.9000 | 0.9061 | 18 |
| `results/rank_score_best_plus_t4_a08_w010_top1fixed_submission.jsonl` | 0.9402 | 0.9424 | 0.9000 | 0.9061 | 11 |
| `results/rank_score_best_plus_t3_a08_w015_top1fixed_submission.jsonl` | 0.9402 | 0.9424 | 0.9000 | 0.9061 | 6 |
| `results/rank_score_best_plus_e7_a08_w010_top1fixed_submission.jsonl` | 0.9402 | 0.9424 | 0.9015 | 0.9061 | 3 |

해석:

- public에서는 네 후보가 모두 best와 동점이었습니다. 변경 row가 public scoring row에 없었거나, 변경된 row가 public ground truth상 점수 차이를 만들지 못한 것으로 보입니다.
- final에서는 E7 w0.10만 MAP가 `+0.0015` 높았습니다. E7 w0.10은 best 대비 `25,72,95` 세 row만 바꿨고, 이 중 하나 이상이 final ground truth에서 AP를 약간 개선했을 가능성이 큽니다.
- 네 후보 모두 final MRR이 `0.9061`로 같습니다. top1 fixed 때문에 top1은 바뀌지 않았고, 변경이 first relevant rank를 바꾸지 못했기 때문으로 해석합니다.
- E6/T4/T3는 더 많은 row를 바꿨지만 final MAP가 오르지 않았습니다. 변경 수가 많아도 정답 row를 맞히지 못하거나, 개선과 손실이 상쇄되면 점수는 움직이지 않습니다.

회고:

- E1 고가중치 + top1 fixed 접근은 public 하락을 막는 데는 효과적이었지만, final에서 MRR/큰 MAP 개선을 만들 수 있는 여지를 거의 막았습니다.
- 이전 전략은 "best를 흔들지 않는 안전성"에 너무 치우쳤고, final 관점에서는 top1 또는 top2를 바꿀 수 있는 더 공격적인 rescue 후보를 별도 트랙으로 실험했어야 합니다.
- 다만 raw E1+T1이 public에서 하락했던 경험 때문에 top1 fixed 자체가 완전히 잘못된 선택은 아니었습니다. 문제는 top1 fixed만 남기고, top1 교체를 허용하는 엄격한 gate 전략을 충분히 만들지 못한 점입니다.
