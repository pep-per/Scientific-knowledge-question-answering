# 과학 상식 QA RAG 검색 시스템 고도화

## 한 줄 소개

과학 상식 문서 약 4,200개에서 질문에 맞는 reference document top3를 찾아야 하는 RAG/IR 과제에서, dense retrieval, query rewrite, reranker, 평가 구조 기반 skip rule, 앙상블을 설계해 public MAP를 `0.7053`에서 `0.9402`까지 개선했습니다.

## 프로젝트 개요

| 항목 | 내용 |
| --- | --- |
| 유형 | RAG, Information Retrieval, Retrieval Reranking |
| 목표 | 사용자 질문 또는 멀티턴 대화에 적합한 과학 상식 reference document top3 검색 |
| 데이터 | 과학 상식 문서 약 4,200개, 평가 질의 220개 |
| 평가 지표 | MAP, MRR |
| 최종 public 성과 | MAP `0.9402`, MRR `0.9424` |
| 주요 기술 | Dense retrieval, standalone query rewrite, cross-encoder reranking, vLLM, rank/score ensemble |

## 나의 역할

팀에서 **RAG retrieval/reranking 실험 리드 및 앙상블 전략 설계**를 담당했습니다.

- Sparse baseline을 분석하고 dense retrieval 중심 구조로 전환
- Qwen/BGE embedding, Qwen/BGE reranker 성능 비교
- 멀티턴 입력을 검색용 standalone query로 변환하는 rewrite 전략 설계
- retriever, query rewrite, reranker를 분리해 ablation 실험 설계 및 병목 분석
- 평가 로직을 분석해 비과학 일반대화 `topk=[]` skip rule 적용
- vLLM/flash-attn/CUDA 환경 분리 및 실행 트러블슈팅
- document expansion, HyDE/QE, routed retrieval 실험 분석
- 팀원 모델 산출물을 포함한 rank/score hybrid ensemble 설계
- 실험별 top1/top3 변화량, skip row, voting 파일 검증 및 기록

## 핵심 문제 정의

이번 과제는 답변 텍스트 생성보다 **올바른 reference 문서를 top3 안에 넣고, 그 순서를 잘 맞추는 것**이 중요했습니다.

평가 로직상:

- 과학 질문: 정답 문서가 `topk[:3]` 안에 있으면 점수 상승
- 비과학 일반대화: 검색 결과가 비어 있는 `topk=[]`일 때 점수 획득
- 멀티턴 대화: 이전 문맥을 반영한 standalone query 추출 필요

따라서 시스템 설계의 핵심을 다음 네 가지로 잡았습니다.

1. 자연어 질문에 강한 dense retriever 구축
2. 멀티턴 query rewrite로 검색 입력 정제
3. cross-encoder reranker로 top3 순서 개선
4. 비과학 대화는 검색하지 않도록 high-precision skip 처리

## 최종 시스템 구조

```text
user messages
  -> non-science skip rule
  -> Qwen standalone query rewrite
  -> BGE-M3 dense retrieval
  -> top-N candidate documents
  -> BGE reranker-v2-m3
  -> doc_id top3
  -> E1 + T1 rank/score hybrid ensemble
```

## 성능 개선 과정

| 단계 | 전략 | MAP | MRR | 핵심 의미 |
| --- | --- | ---: | ---: | --- |
| 1 | Elasticsearch BM25/nori baseline | 0.7053 | 0.7106 | sparse 기준선 |
| 2 | Upstage rewrite + sparse | 0.7144 | 0.7197 | standalone query rewrite 효과 확인 |
| 3 | Qwen3 dense retrieval | 0.8250 | 0.8258 | 자연어 과학 질문에서 dense retrieval 우세 |
| 4 | Dense + Qwen reranker | 0.8879 | 0.8924 | 후보 재정렬로 큰 폭 개선 |
| 5 | Qwen rewrite/rerank + skip rule | 0.9182 | 0.9212 | 평가 구조 기반 비과학 대화 제거 |
| 6 | BGE-M3 + Qwen rewrite + BGE reranker | 0.9356 | 0.9394 | 최고 단일 모델 |
| 7 | E1 + T1 rank/score hybrid top1 fixed | 0.9402 | 0.9424 | 최고 public ensemble |

주요 개선폭:

- Sparse to dense retrieval: MAP `+0.1106`
- Reranker 적용: MAP `+0.0614`
- 일반대화 skip 보강: MAP `+0.0273`
- BGE reranker 도입: MAP `+0.0174`
- Ensemble 적용: MAP `+0.0046`

## 모델 실험 설계

성능 개선은 단순히 모델을 한 번에 교체하는 방식이 아니라, RAG pipeline을 `retriever`, `query rewrite`, `reranker` 단계로 나누고 각 단계의 기여도를 따로 확인하는 ablation 방식으로 진행했습니다.

| 실험 축 | 비교한 모델/방식 | 확인한 내용 |
| --- | --- | --- |
| Retriever | BM25/nori, Qwen3-Embedding-8B, BGE-M3 | sparse에서 dense retrieval로 전환할 때 가장 큰 recall 개선이 발생했습니다. Qwen과 BGE embedding은 후보 구성이 달라져 앙상블 후보 다양성에도 영향을 줬습니다. |
| Query rewrite | No rewrite, Upstage Solar rewrite, Qwen rewrite | LLM을 검색 여부 판단에 쓰는 것보다, 멀티턴 대화를 standalone query로 정제하는 역할에 제한했을 때 안정적으로 점수가 올랐습니다. |
| Reranker | Qwen3-Reranker-8B, BGE-reranker-v2-m3, bge-reranker-v2-gemma | 최종 top3 순서를 결정하는 단계라 MAP/MRR에 가장 직접적인 영향을 줬습니다. BGE-reranker-v2-m3가 최고 단일 모델 성능을 만들었습니다. |
| Query expansion | HyDE/QE, document expansion, synthetic view | recall 보강 가능성은 있었지만 noisy expansion이 candidate pool을 오염시킬 수 있어, 최종적으로는 보조 후보로만 제한하는 방향이 적합하다고 판단했습니다. |
| Ensemble | RRF-only, rank/score hybrid, top1 fixed | 단순히 다양한 모델을 섞는 것보다, 강한 E1 모델의 top1을 유지하고 다른 모델의 top2/top3 신호만 제한적으로 반영하는 전략이 가장 효과적이었습니다. |

이 방식으로 각 점수 상승이 어느 구성요소에서 발생했는지 분리해 해석할 수 있었습니다. 예를 들어 dense retriever는 후보 recall을 크게 끌어올렸고, reranker는 그 후보 중 정답 문서를 top3 앞쪽으로 재배치하는 데 기여했습니다. Query rewrite는 전체 질의보다 멀티턴 질의에서 더 명확한 역할을 했고, skip rule은 모델 성능이 아니라 평가 구조를 반영한 시스템 설계 개선이었습니다.

## 주요 기술 선택과 판단

### Dense Retrieval

BM25/nori sparse 검색은 정확한 단어 매칭에는 강하지만, 평가 질문은 자연어 과학 질문 형태였습니다. 문서도 설명형 지식 문장이었기 때문에 의미 유사도 기반 dense retrieval이 더 적합하다고 판단했습니다.

결과적으로 Qwen3-Embedding-8B dense retrieval은 sparse 최고 점수 대비 MAP를 크게 개선했고, 이후 모든 고득점 실험의 기반이 되었습니다.

### Standalone Query Rewrite

LLM에게 검색 여부까지 판단하게 했을 때는 점수가 오히려 낮았습니다. LLM이 보유 corpus의 문서 분포를 모르기 때문에 과학 질문을 검색하지 않거나, 검색에 불리한 query로 바꿀 수 있었기 때문입니다.

그래서 LLM은 검색 여부 판단이 아니라 **멀티턴 대화를 검색용 standalone query로 바꾸는 역할**에 제한했습니다. 최종 계열에서는 `Qwen/Qwen3-8B`를 rewrite 모델로 사용했습니다.

### Reranker

Dense retriever는 후보 recall을 담당하고, reranker는 최종 top3 순서를 결정합니다. MAP/MRR은 top3 순서에 민감하기 때문에 reranker 품질이 핵심이었습니다.

실험 결과 embedding 모델 교체보다 reranker 교체가 더 큰 성능 변화를 만들었습니다.

- Qwen reranker 계열: MAP `0.9182`
- BGE reranker-v2-m3 계열: MAP `0.9356`

이를 통해 최종 ranking 품질은 retriever보다 reranker의 query-document relevance 판단에 크게 좌우된다고 분석했습니다.

## 평가 구조 기반 Skip Rule

평가 로직을 확인한 결과, 비과학 일반대화는 검색 결과가 없어야 점수를 받는 구조였습니다. 전체 220개 평가 row 중 일반대화 20개를 확인했고, 해당 row를 `topk=[]`로 제출하도록 skip rule을 적용했습니다.

이후 모든 제출 파일에서 다음을 검증했습니다.

- 최종 submission이 220 rows인지
- 일반대화 20개가 `topk=[]`인지
- voting 중간 파일에 일반대화 row가 없어도 최종 제출에서 복원되는지

이 작업은 단순 후처리가 아니라, 평가 metric을 시스템 설계에 반영한 핵심 개선이었습니다.

## 앙상블 전략

최고 단일 모델 E1은 `BGE-M3 + Qwen rewrite + BGE reranker` 조합이었습니다. 팀원 후보 T1은 `Qwen3 embedding + bge-reranker-v2-gemma + HyDE/QE + hybrid retrieval`을 사용해 E1과 다른 ranking 신호를 제공했습니다.

초기에는 RRF-only로 여러 모델을 섞었지만, 약한 후보가 E1의 좋은 top3를 밀어내 public 점수가 하락했습니다. 이후 전략을 수정했습니다.

- E1 top1은 유지
- T1의 ranking 신호는 top2/top3 보정에만 사용
- RRF rank score와 query별 normalized score를 결합
- 최종 top1은 E1 결과로 복원

| 실험 | MAP | MRR | 해석 |
| --- | ---: | ---: | --- |
| E1 single | 0.9356 | 0.9394 | 최고 단일 모델 |
| E1+T1 raw hybrid | 0.9311 | 0.9333 | top1 변경 허용 시 하락 |
| E1+T1 top1 fixed | 0.9402 | 0.9424 | 최고 public 점수 |

이 실험을 통해 강한 anchor 모델이 있을 때는 단순히 다양성을 많이 섞는 것보다, 신뢰도 높은 top1을 보존하고 다른 모델의 보정 신호를 제한적으로 반영하는 것이 효과적임을 확인했습니다.

## 트러블슈팅 경험

### vLLM / FlashAttention 환경 분리

대회 환경은 Docker 기반 GPU 학습 환경으로, Docker 설치나 CUDA driver 재설치가 불가능했습니다. 또한 `/opt/conda`의 검증된 PyTorch/CUDA stack을 건드리면 GPU 학습 환경이 깨질 수 있어 실험 환경을 분리했습니다.

- 기본 실험용 `.venv`
- flash-attn 테스트용 `.venv_flash_test`
- vLLM 실행용 `.venv_vllm`

해결한 문제:

- flash-attn 설치 중 `nvcc`, `CUDA_HOME` 문제
- vLLM 실행 중 tokenizer/transformers 호환 문제
- Triton runtime compile 시 C compiler 탐색 실패
- `ziglang`, gcc wrapper, `CC` 환경변수 설정으로 vLLM 실행 안정화

### Document Expansion 실패 분석

문서 표현을 늘려 dense recall을 높이기 위해 document expansion을 시도했습니다. 원문 문서는 그대로 보존하고, Qwen LLM으로 생성한 synthetic view를 원본 `doc_id`에 매핑한 뒤 검색 보조 후보로 사용했습니다.

초기 문제:

- vLLM 대량 생성에서 strict JSON 파싱 실패
- 빈 expansion 대량 발생
- prompt leakage
- noisy question expansion이 candidate pool 오염

개선:

- raw output 저장
- fallback parser 구현
- JSON-free line-format prompt 적용
- meta text filter 추가
- original top100 보존, expansion top20만 union

결과:

- repaired expansion: MAP `0.9220`
- line-format expansion: MAP `0.9265`
- original top100 + expansion top20 union: MAP `0.9356`, 단 E1과 top3 동일

결론적으로 document expansion은 단독 성능 개선에는 실패했습니다. 하지만 LLM-generated synthetic text가 원문 후보를 대체하면 candidate pool을 오염시킬 수 있고, expansion은 recall 보조로 제한해야 한다는 인사이트를 얻었습니다.

## Public/Final 차이와 회고

Public leaderboard 결과를 기준으로 앙상블 전략을 조정하면서, 전략 선택이 public subset에 과적합되는 현상이 있었습니다.

- E1+T1 top1 fixed는 public에서 가장 높았지만 final에서는 기대만큼 일반화되지 않음
- RRF E1+E6는 public에서는 낮았지만 final MAP/MRR은 더 높게 나타남

이는 모델 파라미터 학습 과적합이라기보다, leaderboard feedback을 기반으로 한 **strategy-level overfitting**으로 분석했습니다.

개선하려면 내부 validation split 또는 수동 라벨링된 검증셋을 만들어 public 점수만이 아니라 row-level 변화와 validation 점수를 함께 기준으로 제출 전략을 선택해야 한다고 판단했습니다.

## AI 직무 역량 관점에서 어필할 수 있는 부분

- RAG/IR 문제를 metric 관점에서 재정의하고 검색 중심으로 최적화
- Sparse, dense, reranker, rewrite, ensemble을 실험적으로 비교
- leaderboard 점수뿐 아니라 top1/top3 변화량, skip row, voting 후보 분포를 분석
- vLLM, CUDA/PyTorch, tokenizer 호환 문제를 해결하며 GPU inference 환경 구성
- 실패한 document expansion 실험에서도 원인 분석과 후속 전략 도출
- 팀원 모델 산출물을 통합해 앙상블 후보로 평가하고 최종 제출 전략 수립

## 아쉬웠던 점과 개선 방향

아쉬웠던 점:

- 별도 validation set 없이 public leaderboard 피드백에 의존
- 후반 앙상블이 public 안정성 중심으로 보수화
- top1/top2 rescue gate 실험 부족
- 외부 데이터 기반 reranker 학습을 시도하지 못함

개선 방향:

- 외부 과학 QA 데이터로 retriever/reranker 추가 학습
- hard negative mining을 통한 corpus-specific reranker fine-tuning
- 비과학 대화 skip을 rule-based에서 classifier 기반으로 개선
- query type별 routing 전략 도입
- chunk 기반 원문 세분화 검색 실험
- 수동 라벨링 validation set으로 public/final 과적합 완화

## 이력서/포트폴리오용 요약 문장

> 과학 상식 QA RAG 대회에서 sparse baseline을 dense retrieval + reranker 기반 구조로 전환하고, query rewrite, 평가 구조 기반 skip rule, rank/score hybrid ensemble을 설계해 public MAP를 `0.7053`에서 `0.9402`까지 개선했습니다.

## 면접에서 강조할 포인트

- “LLM으로 답변을 잘 생성하는 문제”가 아니라 “정답 reference를 잘 찾는 ranking 문제”로 재정의한 점
- 평가 metric을 분석해 비과학 대화 skip rule을 설계한 점
- reranker 교체가 embedding 교체보다 더 큰 효과를 냈다는 실험적 판단
- vLLM 환경 구축과 document expansion 실패 분석을 통해 실험 재현성과 문제 해결력을 보인 점
- public/final 차이를 통해 validation 없는 leaderboard tuning의 위험을 회고한 점
