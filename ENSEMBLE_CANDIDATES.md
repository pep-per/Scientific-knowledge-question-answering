# Ensemble Candidates

이 문서는 지금까지 리더보드에서 MAP/MRR이 모두 `0.9`를 넘은 실험만 추려 앙상블 후보로 정리한 것입니다.
점수는 public leaderboard 제출 결과 기준입니다.

팀원 공유용 상세 설명은 `TEAM_ENSEMBLE_REPORT.md`에 정리했습니다.

## 현재 앙상블 결론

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

## 기술 요약

| 기술 | 의미 | 앙상블 관점 |
| --- | --- | --- |
| Dense retrieval | query와 문서를 embedding vector로 바꾼 뒤 cosine similarity로 후보를 찾는 방식 | sparse보다 점수가 크게 높았고, 현재 모든 고득점 조합의 기본 검색기입니다. |
| LLM router / routed retrieval | LLM이 query를 보고 검색 경로, 후보군, 또는 후보 추출 전략을 선택하는 방식 | embedding similarity와 다른 판단 기준을 줄 수 있어 diversity 후보가 됩니다. 다만 LLM이 전체 문서를 직접 비교하는 것은 아니므로 대개 reranker/검색 후보 생성과 함께 씁니다. |
| Query rewrite | 멀티턴 대화에서 검색용 standalone query를 LLM으로 재작성 | Qwen rewrite와 Upstage rewrite가 서로 다른 query를 만들 수 있어 앙상블 다양성에 도움될 수 있습니다. |
| Reranker | dense top-N 후보를 query-document pair 기준으로 다시 점수화해 top3 순서를 조정 | MAP/MRR 상승폭이 컸고, 현재 가장 중요한 성능 축입니다. |
| Skip rule / skipfix | 과학 상식이 아닌 일반대화는 `topk=[]`로 제출하는 rule-based 필터 | public 점수 상승폭이 컸지만 private 데이터가 달라지면 일반화 리스크가 있습니다. |
| BGE-M3 embedding | `BAAI/bge-m3`로 문서/query embedding 생성 | Qwen embedding과 점수는 같아도 일부 후보가 달라 앙상블 후보로 의미가 있습니다. |
| BGE reranker | `BAAI/bge-reranker-v2-m3`로 rerank | Qwen reranker보다 현재 corpus에서 top3 ranking이 좋아 최고 단일 모델 점수를 만들었습니다. |
| Document expansion | 문서별 synthetic text/view를 추가해 표현 차이로 놓치는 후보를 보강 | 현재는 단독 개선은 못 했지만 후보 다양성 분석과 보조 후보 생성 실험으로 유지할 가치가 있습니다. |

## Route Label / LLM Routed Retrieval

`route label`은 LLM이 query를 보고 붙이는 검색 실행용 메타데이터입니다. 최종 답이나 최종 `topk`가 아니라, 어떤 검색 경로를 쓸지 정하는 신호입니다.

예시 label:

| label | 의미 | 사용 방식 |
| --- | --- | --- |
| `is_science` | 과학 상식 검색이 필요한지 여부 | `False`면 최종 `topk=[]` 후보입니다. |
| `standalone_query` | 멀티턴 대화를 검색용 단일 query로 재작성한 결과 | dense retrieval/reranker 입력으로 사용합니다. |
| `retrieval_route` | 사용할 후보 생성 전략 | `dense`, `hyde`, `query_expansion`, `routed`, `hybrid` 등으로 분기합니다. |
| `rerank_depth` | reranker에 넘길 후보 수 | 예: 쉬운 query는 50, 애매한 query는 100~200. |
| `confidence` | route 판단의 확신도 | 낮으면 E1 기본 결과를 더 믿거나 후보 union을 넓힙니다. |

LLM routed retrieval은 보통 다음 순서로 구현합니다.

1. 입력 메시지를 LLM router에 전달합니다.
2. LLM이 `is_science`, `standalone_query`, `retrieval_route`, `confidence` 같은 label을 생성합니다.
3. `is_science=False`이면 검색하지 않고 최종 `topk=[]`로 둡니다.
4. `is_science=True`이면 label에 따라 dense retrieval, HyDE, query expansion, document expansion view 검색 등을 선택하거나 합칩니다.
5. 후보 문서는 기존 reranker로 다시 정렬합니다.
6. route label, 후보 수, 최종 top3를 파일로 남겨 앙상블 후보 분석에 사용합니다.

주의할 점:

- router가 있다고 해서 embedding이나 reranker가 없어지는 것은 아닙니다. router는 검색 경로를 고르는 단계이고, 실제 후보 검색/정렬은 별도 retriever/reranker가 담당합니다.
- GPT, Qwen 같은 LLM 모두 router로 쓸 수 있습니다. GPT는 API 비용이 들지만 prompt following이 안정적일 수 있고, Qwen은 로컬 실행이 가능하지만 환경/속도/파싱 관리가 필요합니다.
- route label은 반드시 audit 파일로 남겨야 합니다. 어떤 query가 일반대화로 skip됐는지, 어떤 query가 HyDE/QE로 갔는지 확인할 수 있어야 앙상블에 넣을지 판단할 수 있습니다.

## 0.9 이상 실험 목록

| ID | MAP | MRR | 모델 조합 | 사용 기술 | 앙상블 활용 판단 |
| --- | ---: | ---: | --- | --- | --- |
| E1 | 0.9356 | 0.9394 | BGE-M3 + Qwen rewrite + BGE reranker | Dense retrieval, Qwen rewrite, BGE rerank, skip rule | 현재 최고 기준 제출. 앙상블의 anchor로 사용합니다. |
| E2 | 0.9356 | 0.9394 | BGE-M3 + Qwen rewrite + BGE reranker | Original top100 + expansion top20 union, BGE rerank, skip rule | 최종 top3가 현재 최고와 동일했습니다. hard-vote 다양성은 낮지만 score/voting 분석용으로 유용합니다. |
| E3 | 0.9356 | 0.9394 | BGE-M3 + Qwen rewrite + BGE reranker | 초기 vLLM document expansion, BGE rerank, skip rule | 사용자가 "앞 실험과 차이 없음"으로 확인한 실험입니다. 실제 다양성은 낮을 가능성이 큽니다. |
| E4 | 0.9265 | 0.9303 | BGE-M3 + Qwen rewrite + BGE reranker | JSON-free line-format expansion, BGE rerank, skip rule | 점수는 낮지만 topk가 일부 달라 diversity 후보로 분석 가치가 있습니다. 단독 제출 후보는 아닙니다. |
| E5 | 0.9220 | 0.9273 | BGE-M3 + Qwen rewrite + BGE reranker | fallback parser로 repaired expansion, BGE rerank, skip rule | noisy expansion이 후보 pool을 흔들어 점수가 하락했습니다. 앙상블에는 매우 제한적으로만 사용합니다. |
| E6 | 0.9182 | 0.9212 | Qwen3-Embedding-8B + Qwen rewrite + Qwen3-Reranker-8B | Dense retrieval, Qwen rewrite, Qwen rerank, skipfix | BGE 계열 최고와 모델 계열이 달라 diversity가 좋습니다. 우선 앙상블 후보입니다. |
| E7 | 0.9182 | 0.9212 | BGE-M3 + Qwen rewrite + Qwen3-Reranker-8B | BGE dense retrieval, Qwen rewrite, Qwen rerank, skip rule | Qwen embedding 버전과 점수는 같지만 후보 일부가 다릅니다. soft/hard voting 후보로 의미가 있습니다. |
| E8 | 0.9152 | 0.9197 | Qwen3-Embedding-8B + Upstage rewrite + Qwen3-Reranker-8B | Dense retrieval, Upstage rewrite, Qwen rerank, skipfix | rewrite 모델이 달라 query diversity가 있습니다. Qwen rewrite와 비교용 앙상블 후보입니다. |

## 팀원 추가 후보

| ID | MAP | MRR | 모델 조합 | 사용 기술 | 앙상블 활용 판단 |
| --- | ---: | ---: | --- | --- | --- |
| T1 | 0.9311 | 0.9333 | Qwen3-Embedding-8B + bge-reranker-v2-gemma | Hybrid, HyDE ON, QE count 5 | 점수는 높지만 voting이 top3만 있어 후보 pool 확장 효과는 작습니다. top3 변화가 커서 1:1 제출은 주의합니다. |
| T2 | 0.9205 | TODO | Qwen2.5-7B-Instruct router + bge-reranker-v2-m3 | LLM routed retrieval, reranker `max_length` 384 -> 512 | embedding-only 검색과 다른 후보군을 줄 수 있습니다. 일부 science row가 비어 있어 E1 포함 앙상블 후보로만 사용합니다. |
| T3 | 0.9235 | TODO | Qwen2.5-7B-Instruct router + bge-reranker-v2-m3 | LLM routed retrieval, 내부 알고리즘 수정 | T2와 같은 routed 계열이지만 점수가 더 높고 top1 변화가 적습니다. T2보다 우선합니다. |
| T4 | 0.9182 | TODO | Qwen2.5-14B router + Qwen3-Embedding-8B + bge-reranker-v2-m3 | Router, dense retrieval, rerank | top100 diversity는 있으나 top3 변화가 커서 1:1 후보로는 후순위입니다. |

## 리더보드 미제출 신규 후보

| ID | MAP | MRR | 모델 조합 | 사용 기술 | 앙상블 활용 판단 |
| --- | ---: | ---: | --- | --- | --- |
| E9 | TODO | TODO | Qwen3-Embedding-8B + Qwen HyDE/QE + bge-reranker-v2-gemma | T1_full-style dense retrieval, HyDE 1 + QE 5, gemma LLM rerank, skip rule | 단독 top3 변화가 너무 커서 직접 제출은 위험합니다. T1 대체 실험 `rank_score_e1_t1full_a08_w020_top1fixed`는 MAP `0.9356`으로 E1과 동일했으므로, T1 대체보다는 현재 best에 아주 낮은 weight로 추가하는 후보로만 봅니다. |
| E10 | TODO | TODO | BGE-M3 + Qwen rewrite + Qwen HyDE/QE + BGE reranker | E1 original top100 + HyDE/QE top20 union, BGE rerank, skip rule | E1과 top3가 2개만 달라 단독 제출/앙상블 개선 여지는 낮습니다. 특정 query rescue 분석용 후보입니다. |
| E11 | TODO | TODO | Qwen3-Embedding-8B + local BM25 sparse + Qwen HyDE/QE + bge-reranker-v2-gemma | T1_full-style dense retrieval에 sparse 후보 route-union, gemma LLM rerank, skipfix | 팀원 T1의 sparse 30% / dense 70% score fusion과는 다른 과거 구현입니다. T1 대체 후보로 보지 않고 참고용 diversity 후보로만 봅니다. |
| E12 | TODO | TODO | Qwen3-Embedding-8B + local BM25 sparse + Qwen HyDE/QE + bge-reranker-v2-gemma | T1_full-style dense retrieval, sparse 30% / dense 70% weighted hybrid candidate selection, gemma LLM rerank, skipfix | 팀원 T1 hybrid 설정에 더 가까운 수정 실험입니다. 산출 후 E1/best 대비 변화량을 보고 T1 대체가 아니라 best에 낮은 weight로 추가할지 판단합니다. |

## 제출 파일 매핑

| ID | submission |
| --- | --- |
| E1 | `results/dense_bge_qwen_rewrite_bge_rerank_vllm_submission.jsonl` |
| E2 | `results/dense_bge_qwen_rewrite_bge_rerank_expansion_union20_submission.jsonl` |
| E3 | `results/dense_bge_qwen_rewrite_bge_rerank_expansion_vllm_submission.jsonl` |
| E4 | `results/dense_bge_qwen_rewrite_bge_rerank_expansion_line_submission.jsonl` |
| E5 | `results/dense_bge_qwen_rewrite_bge_rerank_expansion_repaired_submission.jsonl` |
| E6 | `results/dense_qwen_rewrite_rerank_skipfix_submission.jsonl` |
| E7 | `results/dense_bge_qwen_rewrite_rerank_submission.jsonl` |
| E8 | `results/dense_upstage_rewrite_rerank_skipfix_submission.jsonl` |
| T1 | `results/ensemble_candidates/normalized/T1_best_gpt4o_MAP0.9311_submission.jsonl` |
| T2 | `results/ensemble_candidates/normalized/T2_reranker_routed_maxlen512_submission.jsonl` |
| T3 | `results/ensemble_candidates/normalized/T3_reranker_routed_260527_submission.jsonl` |
| T4 | `results/ensemble_candidates/normalized/T4_reranker_output_0529_02_submission.jsonl` |
| E9 | `results/t1_full_qwen_hyde_qe_bge_gemma_submission.jsonl` |
| E10 | `results/dense_bge_qwen_rewrite_bge_rerank_hyde_qe_union_submission.jsonl` |
| E11 | `results/t1_full_hybrid_qwen_hyde_qe_bm25_bge_gemma_skipfix_submission.jsonl` |
| E12 | `results/t1_full_hybrid70_30_qwen_hyde_qe_bm25_bge_gemma_submission.jsonl` |

## 파일별 보조 산출물

| ID | scores / voting |
| --- | --- |
| E1 | `results/dense_bge_qwen_rewrite_bge_rerank_vllm_scores.csv`, `results/dense_bge_qwen_rewrite_bge_rerank_vllm_submission_voting.jsonl` |
| E2 | `results/dense_bge_qwen_rewrite_bge_rerank_expansion_union20_scores.csv`, `results/dense_bge_qwen_rewrite_bge_rerank_expansion_union20_submission_voting.jsonl` |
| E3 | `results/dense_bge_qwen_rewrite_bge_rerank_expansion_vllm_scores.csv`, `results/dense_bge_qwen_rewrite_bge_rerank_expansion_vllm_submission_voting.jsonl` |
| E4 | `results/dense_bge_qwen_rewrite_bge_rerank_expansion_line_scores.csv`, `results/dense_bge_qwen_rewrite_bge_rerank_expansion_line_submission_voting.jsonl` |
| E5 | `results/dense_bge_qwen_rewrite_bge_rerank_expansion_repaired_scores.csv`, `results/dense_bge_qwen_rewrite_bge_rerank_expansion_repaired_submission_voting.jsonl` |
| E6 | `results/dense_qwen_rewrite_rerank_skipfix_scores.csv`, `results/dense_qwen_rewrite_rerank_skipfix_submission_voting.jsonl` |
| E7 | `results/dense_bge_qwen_rewrite_rerank_scores.csv`, `results/dense_bge_qwen_rewrite_rerank_submission_voting.jsonl` |
| E8 | `results/dense_upstage_rewrite_rerank_skipfix_scores.csv`, `results/dense_upstage_rewrite_rerank_skipfix_submission_voting.jsonl` |
| T1 | `results/ensemble_candidates/best_gpt4o_MAP0.9311_scores.csv`, `results/ensemble_candidates/best_gpt4o_MAP0.9311_voting.jsonl` |
| T2 | `results/ensemble_candidates/reranker_routed_scores_maxlen512.csv`, `results/ensemble_candidates/reranker_routed_submission_maxlen512_voting.jsonl` |
| T3 | `results/ensemble_candidates/reranker_routed_scores-260527.csv`, `results/ensemble_candidates/reranker_routed_submission_voting-260527.jsonl` |
| T4 | `results/ensemble_candidates/reranker_scores_0529_02.csv`, `results/ensemble_candidates/normalized/T4_reranker_output_0529_02_voting.jsonl` |
| E9 | `results/t1_full_qwen_hyde_qe_bge_gemma_scores.csv`, `results/t1_full_qwen_hyde_qe_bge_gemma_submission_voting.jsonl` |
| E10 | `results/dense_bge_qwen_rewrite_bge_rerank_hyde_qe_union_scores.csv`, `results/dense_bge_qwen_rewrite_bge_rerank_hyde_qe_union_submission_voting.jsonl` |
| E11 | `results/t1_full_hybrid_qwen_hyde_qe_bm25_bge_gemma_skipfix_scores.csv`, `results/t1_full_hybrid_qwen_hyde_qe_bm25_bge_gemma_skipfix_submission_voting.jsonl` |
| E12 | `results/t1_full_hybrid70_30_qwen_hyde_qe_bm25_bge_gemma_scores.csv`, `results/t1_full_hybrid70_30_qwen_hyde_qe_bm25_bge_gemma_submission_voting.jsonl` |

## 앙상블 우선순위

1. Anchor:
   E1

2. Diversity 후보:
   E6, E7, E8, T2, T3

3. Expansion 계열 후보:
   E4, E5

4. 팀원 후보 중 조건부 후보:
   T1, T4

5. 낮은 weight diversity 후보:
   E9, E11

6. 중복 가능성이 큰 후보:
   E2, E3

현재 점수와 다양성을 같이 보면, 우선은 `BGE+BGE reranker 최고 조합`을 anchor로 두되 E1 top3를 크게 흔들지 않는 방식으로만 섞는 것이 합리적입니다.
Document expansion 계열은 점수 개선보다 "현재 최고가 놓치는 query에서 새 후보를 가져오는지"를 확인한 뒤 부분적으로 쓰는 편이 좋습니다.

## Voting 파일 상태

위 표에 나열된 `submission_voting.jsonl` 파일은 모두 일반대화 후보 row를 제거한 상태입니다.
각 파일은 과학 질문 `200개 * top100 = 20,000 rows` 구조로 맞춰져 있습니다.
따라서 E1~E8을 그대로 soft voting에 넣을 때는 row 수 불일치 문제가 없습니다.
다만 최종 제출 파일은 eval 전체 `220 rows`가 필요하므로, voting 결과를 제출 파일로 저장한 뒤 일반대화 `20 rows`는 `topk=[]`로 다시 채워야 합니다.

## Rank + Score Hybrid

`ensemble_rank_score_hybrid.py`는 RRF rank fusion과 query별 normalized score soft voting을 섞어 최종 후보를 정렬합니다.

```text
final_score = alpha * normalized_rrf_score + (1 - alpha) * normalized_soft_score
```

기본 실행:

```bash
python ensemble_rank_score_hybrid.py \
  --preset core \
  --rrf-k 60 \
  --alpha 0.6 \
  --output-path results/ensemble_rank_score_hybrid_core_submission.jsonl \
  --scores-path results/ensemble_rank_score_hybrid_core_scores.csv \
  --voting-path results/ensemble_rank_score_hybrid_core_submission_voting.jsonl
```

기본 `core` preset은 E1, E6, E7, E8을 사용합니다.
Expansion 계열까지 넣으려면 `--preset core_expansion`을 사용합니다.
팀원 후보를 보려면 `--preset team`, 1차 필터링을 반영한 팀원 후보만 보려면 `--preset team_filtered`를 사용합니다.

주의: E1+E6 RRF-only 제출은 MAP `0.9273`, MRR `0.9288`로 하락했습니다. E1보다 약한 후보가 RRF consensus로 E1 top2/top3를 밀어내는 경우가 많았기 때문에, 단순 RRF-only보다 E1 보존형 gating 또는 낮은 후보 weight를 우선합니다.

## E1 보존형 Gate

`ensemble_e1_preserving_gate.py`는 E1을 기본 제출로 유지하고, 매우 제한적인 조건에서만 E1 rank3를 교체합니다. 이 방식은 RRF를 전체 재정렬에 쓰지 않고, 교체 후보의 보조 점수로만 사용합니다.

주요 규칙:

- E1 top1/top2는 고정
- 교체 대상은 E1 rank3만 허용
- 후보 문서는 다른 모델 topK 안에 있으면서 E1 top20 안에도 있어야 함
- 여러 모델이 동시에 민 후보를 우선

예시 실행:

```bash
python ensemble_e1_preserving_gate.py \
  --models E4,T3,T2 \
  --other-top-k 5 \
  --anchor-max-rank 20 \
  --min-other-support 2 \
  --output-path results/e1_gate_e4_t3_t2_top5_support2_rank3_submission.jsonl \
  --scores-path results/e1_gate_e4_t3_t2_top5_support2_rank3_scores.csv \
  --diagnostics-path results/e1_gate_e4_t3_t2_top5_support2_rank3_diagnostics.csv
```

이 방식은 top1을 바꾸지 않으면서 약 `18`개 row의 rank3만 바꾸는 보수형 앙상블입니다.

## 현재 Best Ensemble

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

```bash
python ensemble_rank_score_hybrid.py \
  --preset team_filtered \
  --rrf-k 60 \
  --alpha 0.6 \
  --output-path results/ensemble_rank_score_hybrid_team_filtered_submission.jsonl \
  --scores-path results/ensemble_rank_score_hybrid_team_filtered_scores.csv \
  --voting-path results/ensemble_rank_score_hybrid_team_filtered_submission_voting.jsonl
```

## 주의점

- `skipfix` 제출 파일은 public eval의 일반대화 row를 rule-based로 비운 결과입니다. private 데이터가 다르면 동일한 rule이 항상 맞는다고 보장할 수 없습니다.
- voting 중간 파일은 과학 질문 후보만 담을 수 있지만, 최종 제출 파일은 일반대화 row까지 포함해 `220 rows`로 맞춥니다.
- 팀원 후보 T2/T3/T4는 voting 파일에서 일부 science eval_id도 비어 있습니다. E1을 포함한 앙상블에서는 E1 후보로 보완되지만, 해당 파일만 단독 제출로 변환하는 것은 피합니다.
- 점수가 같은 파일이라도 top3가 완전히 같으면 hard voting에는 기여하지 않습니다. 이 경우 `scores.csv`로 후보 pool diversity를 보는 편이 낫습니다.
- Expansion repaired/line 실험은 0.9 이상이지만 현재 최고보다 낮습니다. 전체 반영보다 특정 query 분석 후 제한적으로 쓰는 것이 안전합니다.
