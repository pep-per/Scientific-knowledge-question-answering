# RAG 경진대회 발표 초안

이 문서는 발표 자료로 옮기기 쉽게 `슬라이드 내용`과 `발표 스크립트`를 분리해 정리한 초안입니다.
슬라이드 제목은 그대로 써도 되고, 발표 시간에 맞춰 일부를 합쳐도 됩니다.

## 1. 문제 정의: 답변 생성보다 Reference Retrieval

### 슬라이드 내용

- 과학 상식 RAG 시스템 구축 대회
- 입력: 단일 질문 또는 멀티턴 대화 메시지
- 출력: 질문에 적합한 reference document top3
- 평가: 변형 MAP/MRR
- 핵심: 정답을 생성하는 것보다, 정답 근거 문서를 정확히 찾고 순서화하는 문제

### 발표 스크립트

이번 대회는 일반적인 모델 학습 대회라기보다 RAG 파이프라인을 설계하는 대회였습니다.
문서는 약 4,200개 정도의 과학 상식 문서가 주어졌고, 입력은 사용자 질문 또는 멀티턴 대화 형태였습니다.
우리가 제출해야 하는 것은 최종 답변 자체보다, 질문에 적합한 문서 `top3`였습니다.

평가 지표는 MAP와 MRR이었고, 특히 MAP는 top3 안에 정답 문서가 얼마나 앞쪽에 잘 배치되는지를 봅니다.
따라서 이번 프로젝트의 핵심은 LLM으로 그럴듯한 답을 쓰는 것이 아니라, retriever와 reranker가 올바른 reference를 얼마나 잘 찾고 정렬하는지였습니다.

## 2. 평가 구조에서 발견한 중요한 단서

### 슬라이드 내용

- 과학 질문: 정답 document가 존재, top3 순서가 중요
- 비과학 일반대화: 검색 결과가 없어야 1점
- eval 전체 220개 중 일반대화 20개 확인
- public/private가 같은 `eval.jsonl`의 subset으로 구성된 것으로 파악
- 비과학 대화는 `topk=[]`로 skip 처리

### 발표 스크립트

평가 코드를 보면 과학 질문과 일반대화가 다르게 채점됩니다.
과학 질문은 정답 문서를 top3 안에 넣어야 점수가 오르지만, 일반대화는 오히려 문서를 검색하지 않아야 1점입니다.
즉 일반대화에 아무 문서나 넣으면 그 row는 0점이 됩니다.

EDA를 하면서 eval 데이터 안에 일반대화가 20개 있다는 것을 확인했고, public과 private가 완전히 다른 데이터가 아니라 같은 `eval.jsonl`에서 나뉜 subset으로 보였습니다.
그래서 일반대화로 판단되는 row는 미리 `topk=[]`로 제출하도록 skip rule을 만들었습니다.
이 skip rule은 점수 상승에 상당히 크게 기여했습니다.

## 3. 전체 점수 개선 흐름

### 슬라이드 내용

| 단계 | 전략 | MAP | MRR |
| --- | --- | ---: | ---: |
| Sparse baseline | BM25/nori | 0.7053 | 0.7106 |
| Sparse + rewrite | Upstage rewrite-only | 0.7144 | 0.7197 |
| Dense baseline | Qwen3-Embedding-8B | 0.8250 | 0.8258 |
| Dense + reranker | Qwen reranker | 0.8879 | 0.8924 |
| Skipfix | Qwen rewrite/rerank + skip | 0.9182 | 0.9212 |
| Best single | BGE-M3 + Qwen rewrite + BGE reranker | 0.9356 | 0.9394 |
| Best ensemble | E1 + T1 top1 fixed | 0.9402 | 0.9424 |

### 발표 스크립트

점수 개선은 크게 네 단계로 진행됐습니다.
첫 번째는 sparse baseline에서 dense retrieval로 넘어간 단계입니다.
BM25/nori 기반 sparse 검색은 MAP 0.7053이었는데, Qwen3 embedding 기반 dense retrieval만으로 0.8250까지 올랐습니다.

두 번째는 reranker를 붙인 단계입니다.
Dense 검색은 후보를 잘 가져오지만 top3 순서까지 완벽하지는 않았습니다.
Dense top100 후보를 reranker로 재정렬하자 MAP가 0.8879까지 올랐습니다.

세 번째는 일반대화 skip rule입니다.
비과학 대화를 `topk=[]`로 확실히 제거하면서 Qwen rewrite/rerank 계열이 0.9182까지 올라갔습니다.

마지막은 reranker 교체와 앙상블입니다.
BGE reranker를 붙인 단일 모델이 0.9356을 만들었고, 이후 팀원 후보 T1과 rank+score hybrid 앙상블을 하면서 최종 public best 0.9402까지 올렸습니다.

## 4. Baseline 분석: Sparse보다 Dense가 강했던 이유

### 슬라이드 내용

- BM25/nori sparse: 정확 키워드 매칭 중심
- 입력 질문은 자연어 과학 질문
- 문서도 설명형 지식 문장
- Dense embedding이 의미 유사도 포착에 유리
- 결과: sparse 최고 0.7144 → dense baseline 0.8250

### 발표 스크립트

처음에는 Elasticsearch 기반 sparse 검색을 사용했습니다.
하지만 질문이 짧은 키워드가 아니라 자연어 질문 형태였고, 문서도 과학 개념을 설명하는 문장들이었습니다.
이런 경우 정확히 같은 단어가 없어도 의미가 가까운 문서를 찾아야 합니다.

그래서 dense retrieval이 훨씬 강했습니다.
Qwen3-Embedding-8B로 query와 문서를 벡터화하고 cosine similarity로 top-k를 뽑는 방식만 적용해도 sparse rewrite 최고 점수 0.7144에서 dense baseline 0.8250으로 크게 상승했습니다.
이때부터 전략의 중심을 sparse 검색이 아니라 dense retrieval과 reranking으로 전환했습니다.

## 5. Standalone Query 전략

### 슬라이드 내용

- 멀티턴 대화는 그대로 검색하면 지시어/대명사가 남음
- LLM을 검색 여부 판단이 아니라 query rewrite에 제한적으로 사용
- Upstage rewrite: dense에서 +0.0015
- Qwen rewrite: Upstage보다 소폭 우세
- 최종 전략: 멀티턴 중심 rewrite, 검색은 거의 항상 수행

### 발표 스크립트

대회 설명에서 멀티턴 대화의 standalone query 추출이 중요하다고 강조되어 있었습니다.
다만 초기에 LLM에게 “검색이 필요한지”까지 판단하게 했을 때는 점수가 오히려 떨어졌습니다.
LLM은 우리가 가진 문서 corpus를 모르기 때문에, 과학 질문인데도 검색하지 않는 판단을 하거나, 검색에 불리한 query를 만들 수 있었습니다.

그래서 LLM의 역할을 줄였습니다.
검색 여부 판단은 rule 기반으로 처리하고, LLM은 멀티턴 대화를 검색용 단일 질문으로 바꾸는 데만 사용했습니다.
Upstage rewrite도 효과가 있었지만, 이후 로컬 Qwen rewrite가 조금 더 좋은 결과를 냈습니다.
최종적으로는 Qwen rewrite를 사용하고, 특히 멀티턴 query를 안정적으로 단일 검색 문장으로 바꾸는 데 집중했습니다.

## 6. 비과학 대화 Skip Rule

### 슬라이드 내용

- 평가상 일반대화는 `topk=[]`가 정답
- eval 내 일반대화 20개 확인
- skip row 전문을 별도 report로 검토
- skipfix 효과:
  - Upstage rewrite/rerank: 0.8879 → 0.9152
  - Qwen rewrite/rerank: 0.8909 → 0.9182
- 최종 submission은 항상 220 rows 유지

### 발표 스크립트

일반대화 skip은 이번 대회에서 매우 중요한 포인트였습니다.
처음에는 모든 질문에 대해 문서를 검색했지만, 평가 코드를 보면 정답 문서가 없는 일반대화는 검색 결과가 비어 있어야 점수를 받습니다.

그래서 일반대화 패턴을 확인하고, skip된 row의 대화 전문을 report로 남겨 검증했습니다.
이후 submission에서는 일반대화 20개를 `topk=[]`로 맞췄고, voting 중간 파일은 과학 질문 200개만 포함하더라도 최종 제출 파일은 다시 220 rows로 복원했습니다.

이 작업만으로도 reranker 계열 점수가 크게 올랐습니다.
단순한 후처리처럼 보이지만, 평가 구조를 정확히 이해한 것이 점수 상승으로 이어진 사례였습니다.

## 7. Reranker 전략: 가장 큰 성능 축

### 슬라이드 내용

- Dense retriever: 후보 recall 담당
- Reranker: 후보 top100 중 top3 순서 재정렬
- Qwen3-Reranker-8B: 0.8879
- Qwen rewrite + skipfix: 0.9182
- BGE reranker-v2-m3 교체: 0.9356
- 핵심 기여: embedding보다 reranker ranking 신호

### 발표 스크립트

Dense retriever는 후보를 넓게 가져오는 역할이고, reranker는 그 후보 중 실제 top3를 정하는 역할입니다.
MAP와 MRR은 top3 순서에 민감하기 때문에 reranker가 매우 중요했습니다.

처음 Qwen3 reranker를 붙였을 때도 큰 폭의 개선이 있었습니다.
이후 embedding만 Qwen에서 BGE-M3로 바꿨을 때는 점수가 거의 변하지 않았습니다.
하지만 같은 BGE-M3 후보군에서 reranker를 Qwen reranker에서 BGE reranker-v2-m3로 바꾸자 MAP가 0.9182에서 0.9356으로 크게 올랐습니다.

그래서 최종 단일 모델의 핵심은 “BGE-M3 embedding” 자체보다 “BGE reranker가 top3 순서를 더 잘 잡았다”는 점으로 해석했습니다.

## 8. Best 단독 모델 전략

### 슬라이드 내용

- E1: BGE-M3 embedding + Qwen rewrite + BGE reranker + skip rule
- 후보 생성: dense top100
- 재정렬: BGE reranker-v2-m3
- 일반대화: skip rule로 `topk=[]`
- public MAP/MRR: 0.9356 / 0.9394
- vLLM은 성능 기여보다 실행 backend 역할

### 발표 스크립트

최고 단일 모델인 E1은 BGE-M3 embedding으로 후보를 만들고, Qwen으로 standalone query를 만든 뒤, BGE reranker-v2-m3로 dense top100 후보를 다시 정렬하는 구조였습니다.

여기서 vLLM backend도 사용했지만, 점수 상승의 직접 원인을 vLLM이라고 보지는 않았습니다.
vLLM은 주로 실행 속도와 대량 추론 가능성에 영향을 주는 backend입니다.
점수 상승의 핵심은 Qwen reranker에서 BGE reranker로 바꿨을 때 top3 ranking이 크게 달라진 부분이었습니다.

이 단일 모델이 public MAP 0.9356, MRR 0.9394를 기록했고, 이후 앙상블의 anchor가 되었습니다.

## 9. 모델 선택 기준

### 슬라이드 내용

- Qwen3-Embedding-8B
  - 강한 dense baseline
  - 초기 0.8250 달성
- BGE-M3
  - multilingual dense retrieval
  - Qwen과 다른 후보 다양성 확보
- Qwen rewrite
  - 로컬 실행 가능
  - Upstage보다 소폭 우세
- BGE reranker-v2-m3
  - 최종 top3 ranking에서 가장 큰 개선

### 발표 스크립트

모델 선택은 단순히 leaderboard에서 유명한 모델을 고른 것이 아니라, 역할별로 실험해가며 정했습니다.
Embedding 모델은 후보를 얼마나 잘 가져오는지가 중요했습니다.
Qwen3 embedding은 초기 dense baseline을 크게 올려줬고, BGE-M3는 Qwen과 다른 후보를 만들어 앙상블 다양성도 줄 수 있었습니다.

Query rewrite는 Upstage API도 실험했지만, Qwen rewrite가 조금 더 높았고 로컬에서 실행할 수 있다는 장점도 있었습니다.

가장 결정적이었던 것은 reranker입니다.
BGE reranker-v2-m3가 Qwen reranker보다 이번 corpus에서 top3 순서를 더 잘 잡았고, 최고 단일 모델 점수를 만들었습니다.

## 10. Query Expansion / HyDE 시도

### 슬라이드 내용

- HyDE: query에 대한 가상 답변/문맥 생성 후 검색
- QE count 5: query 변형 5개 생성
- 팀원 T1:
  - Qwen3 embedding
  - bge-reranker-v2-gemma
  - hybrid + HyDE ON + QE count 5
  - MAP 0.9311
- 우리도 T1_full, E1_HyDE_QE 실험
- 단독 대체보다는 앙상블 보정 신호로 유효

### 발표 스크립트

팀원 실험 중 T1은 HyDE와 query expansion을 사용했습니다.
HyDE는 질문에 대한 가상의 답변이나 문맥을 만들어 검색에 활용하는 방식이고, QE는 하나의 질문을 여러 표현으로 확장하는 방식입니다.
T1은 Qwen3 embedding, bge-reranker-v2-gemma, hybrid retrieval, HyDE, QE count 5를 사용했고 MAP 0.9311을 기록했습니다.

T1의 HyDE/QE/gemma reranker 신호는 E1의 top2/top3를 보완하는 데 효과가 있었고, 최종 best ensemble의 핵심 재료가 됐습니다.

## 11. Document Expansion 실험과 실패

### 슬라이드 내용

- 목표: 문서 표현을 늘려 dense recall 보강
- 방식:
  - 원문 보존
  - synthetic view 추가
  - original top100 + expansion top20 union
- 문제:
  - JSON 파싱 실패
  - prompt leakage
  - noisy question expansion
  - candidate pool 잠식
- 결과:
  - repaired expansion: 0.9220
  - line-format expansion: 0.9265
  - union20: 0.9356, 단 E1과 top3 동일

### 발표 스크립트

Document expansion은 문서 자체를 LLM으로 재작성해서, 사용자가 다른 표현으로 질문해도 같은 문서가 검색되도록 하려는 실험이었습니다.
처음에는 LLM이 JSON으로 expansion을 생성하게 했는데, vLLM 대량 생성에서 JSON이 깨지는 문제가 많이 발생했습니다.
큰따옴표 escape 문제, 닫히지 않은 bracket, prompt 일부가 출력에 섞이는 prompt leakage 등이 있었습니다.

이를 해결하기 위해 raw output을 저장하고 fallback parser를 만들었고, 이후에는 LLM이 JSON을 직접 쓰지 않도록 line-format으로 바꿨습니다.
하지만 점수는 오히려 최고 단일 모델보다 낮았습니다.
원인은 expansion이 original 후보를 보강하기보다, noisy한 question expansion이 후보 pool을 잠식했기 때문으로 봤습니다.

결국 original top100을 항상 보존하고 expansion top20만 union하는 방식으로 바꾸자 점수 하락은 막았지만, 최종 top3가 E1과 완전히 같아져 개선도 없었습니다.
이 실험은 실패였지만, synthetic text는 원문 후보를 대체하면 위험하고 recall 보조로만 제한해야 한다는 중요한 교훈을 줬습니다.

## 12. vLLM 사용 이유와 성능 해석

### 슬라이드 내용

- vLLM은 모델이 아니라 inference backend
- 사용 목적:
  - Qwen rewrite 대량 생성
  - document expansion 생성
  - BGE reranker 실행 속도 개선
- 점수 상승의 직접 원인은 모델/전략 변화로 분리해서 해석
- vLLM 설치 과정은 트러블슈팅 파트에서 별도 설명

### 발표 스크립트

vLLM은 새로운 retrieval 모델이나 reranker 모델이 아니라, 모델을 더 빠르게 실행하기 위한 inference backend입니다.
이번 프로젝트에서는 Qwen rewrite, document expansion 같은 대량 생성 작업과 BGE reranker 실행에서 속도를 줄이기 위해 사용했습니다.

다만 점수 해석에서는 vLLM 자체와 모델 선택을 분리했습니다.
예를 들어 최고 단일 모델 점수 상승은 vLLM 때문이라기보다 BGE reranker-v2-m3가 top3 ranking을 더 잘 잡았기 때문으로 해석했습니다.
vLLM 설치와 환경 문제는 뒤쪽 트러블슈팅 슬라이드에서 따로 설명하겠습니다.

## 13. EDA와 검증 루틴

### 슬라이드 내용

- skip row 검증
  - 일반대화 20개
  - 최종 submission 220 rows 확인
- 후보 비교
  - ordered top3 동일 수
  - top1 동일 수
  - changed top3 row
  - top100 overlap
- expansion 분석
  - expansion-only 후보 rank 분포
  - candidate_source / match_type
- 앙상블 전 diversity 필터

### 발표 스크립트

점수만 보고 제출하면 왜 올랐는지, 왜 떨어졌는지 알기 어렵습니다.
그래서 각 실험마다 EDA 루틴을 만들었습니다.

먼저 최종 submission이 220 rows인지, 일반대화 20개가 제대로 `topk=[]`인지 확인했습니다.
또 모델 간 ordered top3가 몇 개 같은지, top1이 몇 개 같은지, top3가 바뀐 row가 어디인지 비교했습니다.

Document expansion에서는 expansion 후보가 실제 reranker top3까지 올라오는지 확인했습니다.
결과적으로 expansion-only 후보는 top10에는 일부 들어왔지만 top3까지 올라온 경우가 없었고, 이 때문에 단독 성능 개선이 어렵다는 결론을 냈습니다.

앙상블에서도 마찬가지로, 새 후보를 바로 섞기 전에 E1과 얼마나 다르고, best가 바꾼 row를 얼마나 재현하는지 먼저 확인했습니다.

## 14. 팀원 모델과 앙상블 후보

### 슬라이드 내용

| 후보 | 전략 | MAP | 역할 |
| --- | --- | ---: | --- |
| E1 | BGE-M3 + Qwen rewrite + BGE reranker | 0.9356 | anchor |
| T1 | Qwen3 embedding + gemma reranker + HyDE/QE + hybrid | 0.9311 | best 앙상블 보조 |
| T2 | Qwen2.5 router + BGE reranker, maxlen 512 | 0.9205 | routed diversity |
| T3 | Qwen2.5 router + BGE reranker, 내부 알고리즘 수정 | 0.9235 | routed diversity |
| T4 | Qwen2.5-14B router + Qwen embedding + BGE reranker | 0.9182 | router diversity |

### 발표 스크립트

앙상블에는 여러 팀원의 모델을 후보로 넣었습니다.
특히 T1은 단독 점수도 높고 E1과 구조가 달랐습니다.
T1은 Qwen3 embedding, bge-reranker-v2-gemma, HyDE/QE, hybrid retrieval을 사용했고 MAP 0.9311을 기록했습니다.

T2, T3, T4는 LLM router를 사용한 계열이었습니다.
LLM router는 query를 보고 어떤 검색 경로를 사용할지 정하는 역할입니다.
다만 router가 있다고 해서 embedding이나 reranker가 사라지는 것은 아니고, 최종 후보 정렬에는 여전히 retriever와 reranker가 필요했습니다.

팀원 후보는 모두 E1보다 낮았지만, 서로 다른 검색 경로와 reranking 신호를 제공할 수 있어 앙상블 후보로 분석했습니다.

## 15. 앙상블 전략의 진화

### 슬라이드 내용

1. RRF-only
   - E1+E6: 0.9273 하락
   - 약한 후보가 E1 top3를 밀어냄
2. E1 rank3-only gate
   - 0.9356, 변화 부족
3. Rank + score hybrid
   - RRF + query별 normalized score
4. E1+T1 raw
   - 0.9311, top1 변경으로 하락
5. E1+T1 top1 fixed
   - 0.9402, 최종 public best

### 발표 스크립트

앙상블은 처음부터 잘 된 것이 아니었습니다.
처음에는 RRF-only로 여러 모델을 섞으면 diversity가 좋아져 점수가 오를 것이라고 생각했습니다.
하지만 E1+E6 RRF-only는 MAP 0.9273으로 크게 하락했습니다.
E6가 E1보다 약한데도 rank만 보고 합산하다 보니 E1의 좋은 top3가 많이 밀려났기 때문입니다.

그 다음에는 E1을 거의 유지하고 rank3만 바꾸는 gate를 만들었습니다.
이 방식은 하락하지 않았지만 너무 보수적이라 점수도 오르지 않았습니다.

최종적으로 RRF rank score와 query별 normalized soft score를 섞는 Rank + score hybrid를 사용했습니다.
그리고 E1 top1은 유지하고, T1의 신호를 top2/top3에만 반영했을 때 MAP 0.9402로 최고 public 점수를 얻었습니다.

## 16. Best Ensemble 상세

### 슬라이드 내용

- 조합: E1 + T1
- 방식:
  - weighted RRF
  - query별 score normalization
  - rank + score hybrid
  - 최종 top1은 E1로 복원
- 결과:
  - E1 단독: 0.9356 / 0.9394
  - E1+T1 raw: 0.9311 / 0.9333
  - E1+T1 top1fixed: 0.9402 / 0.9424
- 해석:
  - T1은 top1 대체에는 위험
  - top2/top3 보정에는 유효

### 발표 스크립트

Best ensemble은 E1과 T1을 섞은 것입니다.
E1은 가장 강한 단일 모델이고, T1은 팀원 후보 중 가장 점수가 높으며 HyDE/QE/gemma reranker라는 다른 신호를 갖고 있었습니다.

처음에는 top1 변경도 허용했는데 점수가 0.9311로 떨어졌습니다.
이 결과를 보고 E1 top1은 매우 신뢰도가 높고, 다른 후보가 top1을 바꾸면 손실이 크다고 판단했습니다.

그래서 같은 앙상블 결과에서 top1만 E1로 복원했습니다.
그러자 E1의 강한 top1은 유지하면서 T1이 top2/top3를 보완했고, MAP 0.9402, MRR 0.9424까지 올랐습니다.

## 17. 앙상블 전략의 한계

### 슬라이드 내용

- Top1 fixed는 public 안정성에 강함
- 하지만 MRR/final 큰 개선을 제한
- Public best와 final best가 달라짐
- Best + 단일 후보 추가:
  - public은 모두 best와 동점
  - final은 E7 w0.10만 MAP 소폭 우세
  - MRR은 모두 동일
- RRF E1+E6:
  - public: 0.9273 / 0.9288
  - final: 0.9091 / 0.9152
- 결론:
  - public 점수에 맞춘 보수 전략이 final에 과적합될 수 있음
  - 공격적 rescue track이 필요했음

### 발표 스크립트

앙상블의 한계도 분명했습니다.
Top1 fixed 전략은 public에서 하락을 막는 데는 매우 효과적이었습니다.
하지만 MRR은 첫 번째 relevant document 위치에 민감하기 때문에, top1을 항상 고정하면 MRR을 크게 올리기 어렵습니다.

이후 best에 E6, T4, T3, E7을 낮은 weight로 추가한 실험을 했는데, public에서는 모두 best와 동점이었습니다.
Final에서는 E7 w0.10만 MAP가 아주 조금 높았고, MRR은 모두 같았습니다.

반대로 `rrf_e1_e6_submission`은 public에서는 0.9273으로 크게 낮았지만, final에서는 MAP 0.9091, MRR 0.9152를 기록했습니다.
이 값은 public best였던 E1+T1 top1fixed 계열의 final보다 높았습니다.

이 현상은 public leaderboard에 맞춰 전략을 고른 결과가 final subset에는 과적합될 수 있음을 보여줍니다.
우리는 public에서 top1 변경이 손실로 보였기 때문에 top1 fixed를 강하게 선택했지만, final에는 오히려 E6나 RRF가 바꾼 top1/top2가 정답에 더 가까운 row가 있었던 것으로 해석됩니다.
즉 public에서 위험해 보였던 diversity가 final에서는 rescue 역할을 한 것입니다.

따라서 후반 전략은 안전성에 너무 치우쳤습니다.
Public 방어용 top1 fixed track은 유지하되, 별도로 top1/top2 교체를 엄격히 허용하는 공격적 rescue track을 병렬로 가져갔어야 했습니다.

## 18. Public/Final 차이와 과적합 분석

### 슬라이드 내용

- 대표 비교:
  - Public best `E1+T1 top1fixed`: public 0.9402 / 0.9424, final 약 0.9000 / 0.9061
  - `RRF E1+E6`: public 0.9273 / 0.9288, final 0.9091 / 0.9152
- Public과 final은 같은 `eval.jsonl`의 서로 다른 subset으로 추정
- 모델 학습 과적합은 아님
- 제출/전략 선택이 public subset에 과적합
- 과적합 원인:
  - public 점수 피드백을 기준으로 앙상블 방식 선택
  - top1 변경을 과도하게 억제
  - skip rule도 eval row 패턴에 맞춘 rule 성격
  - 별도 labeled validation 부재
- final에서 RRF가 더 높았던 이유:
  - 더 많은 row/top1을 바꿔 final 정답 row를 일부 rescue

### 발표 스크립트

Public 점수와 final 점수가 달라진 이유는 모델이 학습 데이터에 overfitting된 것이라기보다는, 제출 전략이 public subset에 overfitting된 것으로 보는 것이 맞습니다.
우리는 별도의 모델 학습을 한 것이 아니라, 여러 제출 결과를 보고 어떤 후처리와 앙상블이 좋은지 선택했습니다.
그런데 그 선택 기준이 public leaderboard였기 때문에, public subset에서 손실이 적은 방향으로 전략이 점점 보수화됐습니다.

대표적으로 public best였던 E1+T1 top1fixed는 public에서 MAP 0.9402, MRR 0.9424였지만 final에서는 약 0.9000, 0.9061 수준으로 떨어졌습니다.
반면 RRF E1+E6는 public에서 0.9273, 0.9288로 낮았지만 final에서는 0.9091, 0.9152로 더 높았습니다.
즉 public에서 낮다고 버린 공격적 diversity 전략이 final subset에서는 오히려 더 잘 맞았습니다.

대표적인 예가 top1 fixed입니다.
Public에서는 top1을 바꾸면 점수가 떨어졌기 때문에 E1 top1을 강하게 고정했습니다.
하지만 final subset에서는 일부 row에서 다른 모델이 top1 또는 top2를 더 잘 맞췄을 수 있습니다.
이 경우 top1 fixed는 public에는 안전하지만 final에는 개선 기회를 막습니다.

RRF E1+E6가 좋은 반례입니다.
이 파일은 public에서는 낮았지만 final MAP/MRR은 더 높았습니다.
RRF가 public에서는 E1의 좋은 후보를 밀어내 손실을 만들었지만, final에서는 E6가 가져온 다른 후보가 일부 정답 row를 구제했을 가능성이 큽니다.

결론적으로 과적합은 모델 파라미터 수준이 아니라, leaderboard feedback을 이용한 의사결정 수준에서 발생했습니다.
이를 막으려면 public 점수만 보지 않고, 내부 validation split이나 수동 라벨링된 검증셋을 따로 만들어 전략을 선택했어야 합니다.

## 19. vLLM 설치와 환경 트러블슈팅

### 슬라이드 내용

- 설치가 어려웠던 이유:
  - AI Stages 환경은 Docker/CUDA 재설치 불가
  - `/opt/conda`의 검증된 PyTorch/CUDA stack 보호 필요
  - 기본 torch 2.1.0 기반 환경
- 별도 환경 분리:
  - 기본 실험: `.venv`
  - flash-attn 테스트: `.venv_flash_test`
  - vLLM 실행: `.venv_vllm`
- 주요 오류:
  - flash-attn: `nvcc`, `CUDA_HOME` 문제
  - vLLM: tokenizer/transformers 호환 문제
  - Triton: C compiler 탐색 실패
- 해결:
  - vLLM 전용 venv 구성
  - `transformers`, `tokenizers` 버전 고정
  - `ziglang`, `gcc` wrapper 설치
  - `CC` 환경변수 지정

### 발표 스크립트

vLLM을 설치하는 과정은 생각보다 까다로웠습니다.
대회 서버는 일반 VM이 아니라 Docker 기반 GPU 학습 환경이었고, Docker 설치나 CUDA driver 재설치는 할 수 없었습니다.
또 `/opt/conda`에 이미 검증된 PyTorch/CUDA stack이 있었기 때문에, 여기에 패키지를 무리하게 올리면 기존 GPU 학습 환경을 망가뜨릴 위험이 있었습니다.

그래서 기본 실험 환경, FlashAttention 테스트 환경, vLLM 실행 환경을 분리했습니다.
처음 flash-attn을 설치할 때는 `nvcc`와 `CUDA_HOME` 문제로 실패했고, vLLM 실행 시에는 Qwen tokenizer와 transformers 버전 호환 문제가 있었습니다.
이후 BGE reranker를 vLLM으로 실행할 때는 Triton이 C compiler를 찾지 못하는 오류도 발생했습니다.

해결은 vLLM 전용 가상환경을 따로 만들고, vLLM에 맞는 `transformers`와 `tokenizers` 버전을 고정하는 방식으로 진행했습니다.
또 Triton 런타임 컴파일을 위해 `ziglang`과 gcc wrapper를 설치하고, 실행 전 `CC` 환경변수를 지정해 compiler 탐색 문제를 해결했습니다.

이 과정을 통해 기본 CUDA stack을 건드리지 않으면서도 vLLM을 사용할 수 있었습니다.
다만 vLLM은 성능을 올리는 모델이 아니라 실행 속도와 대량 추론을 가능하게 해주는 backend라는 점을 분리해서 해석했습니다.


## 20. 대회에서 얻은 인사이트

### 슬라이드 내용

- RAG 대회에서는 생성보다 retrieval/ranking이 핵심
- Dense retrieval은 자연어 과학 질문에 강함
- Reranker 선택이 top3 성능을 크게 좌우
- 평가 코드를 읽으면 전략이 바뀜
- LLM은 만능 judge가 아니라 제한된 역할에 써야 함
- 앙상블은 모델 수보다 anchor 보존과 row-level 변화 분석이 중요
- Public leaderboard 최적화와 final 일반화는 다를 수 있음

### 발표 스크립트

가장 큰 인사이트는 RAG에서 LLM 답변 생성보다 retrieval과 ranking이 훨씬 중요할 수 있다는 점입니다.
이번 대회는 top3 reference를 평가했기 때문에, 좋은 답변을 생성하는 LLM보다 좋은 후보를 찾고 순서화하는 retriever/reranker가 점수를 만들었습니다.

또 하나는 평가 코드를 정확히 읽는 것이 중요하다는 점입니다.
일반대화는 검색하지 않아야 점수를 받는다는 사실을 알고 나서 skip rule을 만들었고, 이것이 큰 점수 상승으로 이어졌습니다.

마지막으로 앙상블은 단순히 모델을 많이 섞는 것이 아니었습니다.
강한 anchor가 있을 때는 약한 모델이 좋은 후보를 밀어낼 수 있기 때문에, row-level로 무엇이 바뀌는지 분석하면서 제한적으로 섞어야 했습니다.

또 public leaderboard에서 좋아 보이는 전략이 final에서도 항상 좋은 것은 아니라는 점을 배웠습니다.
특히 public 점수만 보고 top1 fixed를 강하게 선택하면, final에서 필요한 다양성까지 제거할 수 있습니다.

## 21. 회고와 개선 방향

### 슬라이드 내용

- 잘한 점
  - 평가 구조 기반 skip rule
  - dense/reranker 중심 전략 전환
  - 실험 로그와 비교 지표 정리
  - 팀원 후보까지 앙상블 후보로 통합
- 아쉬운 점
  - 후반 앙상블이 너무 보수적
  - top1 rescue gate 실험 부족
  - document expansion을 늦게 구조적으로 정리
  - T1_full 재현에 시간 소모
  - public leaderboard 피드백에 전략이 과적합
- 개선 방향
  - offline labeled validation 구축
  - confidence 기반 top1/top2 rescue
  - query type별 route
  - expansion type별 ablation
  - 외부 과학 QA 데이터로 retriever/reranker 학습 또는 hard-negative mining
  - 비과학 대화 classifier를 rule-based에서 학습 기반으로 개선

### 발표 스크립트

잘한 점은 평가 구조를 빠르게 파악하고, dense retrieval과 reranker 중심으로 전략을 전환한 것입니다.
또 실험 로그를 남기면서 어떤 변경이 어떤 점수로 이어졌는지 계속 추적했기 때문에, 팀원 후보까지 앙상블에 체계적으로 넣을 수 있었습니다.

아쉬운 점은 후반 앙상블이 너무 보수적이었다는 것입니다.
E1 top1 fixed 전략은 public에서는 안정적이었지만, final에서 더 큰 개선을 만들기 위해서는 top1이나 top2를 엄격한 조건으로 바꾸는 rescue gate를 더 실험했어야 합니다.

Document expansion도 처음에는 전체 문서를 LLM으로 많이 늘리는 방향으로 접근했지만, 나중에야 candidate pool 잠식 문제가 핵심이라는 것을 알았습니다.
또 public leaderboard 피드백에 맞춰 전략을 고르다 보니, final에서는 오히려 더 다양한 후보를 허용한 RRF 계열이 높게 나오는 현상도 있었습니다.
이 부분은 내부 validation이 없었기 때문에 생긴 전략 선택 과적합이라고 봅니다.

개선 방향으로는 먼저 작은 validation set을 만들고, query type별로 어떤 전략이 맞는지 더 일찍 분리해서 실험해야 합니다.
가능했다면 외부 과학 QA 데이터나 유사한 과학 상식 문서를 활용해 embedding 모델이나 reranker를 추가 학습했으면 더 좋았을 것 같습니다.
특히 정답 문서와 헷갈리는 hard negative를 구성해서 reranker를 학습했다면, 단순 후보 재정렬보다 더 corpus에 맞는 ranking을 만들 수 있었을 것입니다.
또 일반대화 skip도 rule-based에 의존하기보다, 외부 대화 데이터와 과학 QA 데이터를 섞어 binary classifier를 학습했다면 private 일반화 리스크를 줄일 수 있었을 것 같습니다.

## 22. 마무리 메시지

### 슬라이드 내용

- 최종 전략:
  - 강한 dense retriever
  - corpus에 맞는 reranker
  - 제한적 standalone rewrite
  - 평가 구조 기반 skip rule
  - anchor 보존형 앙상블
- 핵심 교훈:
  - RAG 성능은 “무엇을 생성하느냐”보다 “무엇을 근거로 고르느냐”에서 결정됨

### 발표 스크립트

정리하면, 최종 성능은 강한 dense retriever, corpus에 잘 맞는 reranker, 제한적인 query rewrite, 평가 구조를 반영한 skip rule, 그리고 anchor를 보존하는 앙상블이 합쳐져 만들어졌습니다.

이번 대회를 통해 RAG 시스템에서 가장 중요한 것은 LLM이 멋진 문장을 생성하는 것이 아니라, 어떤 문서를 근거로 선택할지 결정하는 과정이라는 것을 배웠습니다.
특히 retrieval과 reranking의 작은 차이가 최종 MAP와 MRR을 크게 바꾸는 것을 직접 확인할 수 있었습니다.

발표의 마지막 메시지는 이렇게 가져가면 좋겠습니다.
“RAG의 품질은 답변 생성 이전에, 올바른 reference를 찾고 그 순서를 신뢰할 수 있게 만드는 데서 시작된다.”
