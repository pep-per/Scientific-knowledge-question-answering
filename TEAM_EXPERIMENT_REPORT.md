# RAG 실험 결과 공유

작성일: 2026-05-27  
최종 업데이트: 2026-06-02

## 요약

이번 실험의 핵심 결론은 세 가지입니다.

1. 현재 점수는 답변 생성보다 `topk` 문서 검색 순위에 의해 결정됩니다.
2. BM25/nori sparse보다 dense retrieval이 훨씬 강했습니다.
3. 현재 최고 단일 제출 후보는 `BGE-M3 dense retrieval + Qwen rewrite + BGE reranker + 보수적 일반대화 skip` 계열입니다.
4. 현재 최고 전체 제출 후보는 E1 단일 모델에 T1 ranking 신호를 제한적으로 섞은 `E1+T1 top1fixed` 앙상블입니다.

대회 metric상 과학 상식 질문은 `topk[:3]` 안에 정답 문서가 들어가야 하고, 일반대화는 `topk=[]`일 때만 점수를 받습니다. 따라서 LLM 답변 생성보다 검색 문서 순위와 일반대화 제외가 점수에 직접 연결됩니다.

## 리더보드 추이

| 순서 | 실험 | 필요하다고 본 이유 | MAP | MRR | MAP 변화 | 해석 |
| ---: | --- | --- | ---: | ---: | ---: | --- |
| 1 | Elasticsearch BM25/nori sparse baseline | 원본 baseline 성능 기준점 확인 | 0.7053 | 0.7106 | - | sparse 단독 기준점 |
| 2 | Upstage가 검색 여부까지 판단 | LLM이 검색 필요 여부를 잘 고를 수 있는지 확인 | 0.6795 | 0.6864 | -0.0258 | LLM 검색 여부 판단은 손해 |
| 3 | ES sparse + Upstage rewrite-only | LLM은 검색 판단 대신 멀티턴 query 재작성에만 쓰는 효과 확인 | 0.7144 | 0.7197 | +0.0091 | sparse에서는 rewrite가 유효 |
| 4 | Qwen3-Embedding-8B dense-only | 의미 기반 검색이 자연어 과학 질문에 더 맞는지 확인 | 0.8250 | 0.8258 | +0.1106 | 가장 큰 구조적 개선 |
| 5 | Dense + Upstage rewrite | sparse에서 좋았던 rewrite가 dense에서도 유효한지 확인 | 0.8265 | 0.8273 | +0.0015 | dense에서는 개선폭이 작지만 양수 |
| 6 | Dense + Upstage rewrite + Qwen3-Reranker-8B | dense 후보 안에서 top3 순서를 더 정교하게 맞추기 위함 | 0.8879 | 0.8924 | +0.0614 | reranker가 큰 폭으로 개선 |
| 7 | candidate_n 20/75/100 비교 | reranker 후보 수 민감도 확인 | 0.8879 | 0.8924 | 0.0000 | 20~100 구간은 public 점수 차이 없음 |
| 8 | Dense + Qwen rewrite + Qwen reranker | Upstage API 없이 local Qwen rewrite로 대체 가능한지 확인 | 0.8909 | 0.8939 | +0.0030 | Qwen rewrite가 Upstage rewrite보다 약간 높음 |
| 9 | Dense + Upstage rewrite + reranker + skipfix | 일반대화 5개 추가 제외 효과 확인 | 0.9152 | 0.9197 | +0.0273 | skip rule 효과 큼 |
| 10 | Dense + Qwen rewrite + reranker + skipfix | Qwen rewrite 우세가 skipfix 후에도 유지되는지 확인 | 0.9182 | 0.9212 | +0.0030 | 이전 최고 단일 모델 점수 |
| 11 | BGE-M3 embedding + Qwen rewrite + Qwen reranker + skipfix | 임베딩 모델 다양화가 앙상블 후보가 되는지 확인 | 0.9182 | 0.9212 | 0.0000 | 점수는 같지만 후보 일부가 달라짐 |
| 12 | BGE-M3 embedding + Qwen rewrite + BGE reranker + skipfix | reranker까지 BGE 계열로 바꾸면 ranking 신호가 달라지는지 확인 | 0.9356 | 0.9394 | +0.0174 | 최고 단일 모델 |
| 13 | E1+T1 Rank+score hybrid top1fixed | E1 top1은 유지하고 T1의 HyDE/QE/gemma reranker 신호로 top2/top3만 보완 | 0.9402 | 0.9424 | +0.0046 | 현재 최고 전체 제출 |

변화량은 바로 앞의 주요 비교 대상 기준입니다. 예를 들어 dense-only의 `+0.1106`은 sparse rewrite-only 대비 개선폭이고, reranker의 `+0.0614`는 dense + Upstage rewrite 대비 개선폭입니다.

## 실험별 핵심 분석

### 1. LLM 검색 여부 판단은 위험

`rag_with_upstage.py`는 Upstage Solar에게 검색 여부와 query 생성을 맡겼지만, sparse baseline보다 낮았습니다. LLM은 우리 corpus의 실제 문서 분포를 모르기 때문에 과학 질문을 검색하지 않거나, 검색에 불리한 query로 바꿀 수 있습니다.

전략적으로 LLM에게 “검색할지 말지”를 전부 맡기기보다, 거의 항상 검색하고 확실한 일반대화만 제외하는 쪽이 안전합니다.

### 2. Query rewrite는 제한적으로 유효

Upstage rewrite-only는 sparse에서 `+0.0091`, dense에서 `+0.0015` 개선을 만들었습니다. dense는 의미 유사도에 강해서 rewrite 개선폭이 작았지만, 멀티턴의 지시어를 검색용 standalone query로 정리하는 효과는 있었습니다.

Qwen rewrite는 skip rule 보강 전과 후 모두 Upstage rewrite + reranker보다 약간 높았습니다. 동일한 dense 모델, reranker, skip rule을 쓰고 rewrite 모델만 달라진 비교라서, 현재 public 평가 기준으로는 Qwen rewrite가 Solar rewrite보다 약간 우세하다고 볼 수 있습니다.

### 3. Dense retrieval이 현재 주력

Qwen3-Embedding-8B dense-only는 sparse rewrite-only 대비 MAP를 `+0.1106` 올렸습니다. 질문과 문서가 자연어 과학 상식 형태라 단어 매칭보다 의미 매칭이 훨씬 잘 맞는 것으로 보입니다.

현재는 Elasticsearch sparse를 메인으로 두기보다, Qwen dense retrieval을 메인 retriever로 유지하는 것이 좋습니다.

### 4. Reranker 효과가 큼

Qwen3-Reranker-8B를 붙이자 MAP가 `0.8265`에서 `0.8879`로 올랐습니다. 이는 dense top-N 후보 안에는 정답 문서가 들어오는 경우가 많고, 병목이 최종 top3 순서였다는 의미입니다.

candidate_n은 20, 75, 100 모두 public 점수가 같았습니다. 실행 비용을 줄이려면 candidate_n 20 또는 50도 후보가 될 수 있지만, 최종 제출 안정성 관점에서는 50~100을 유지하는 편이 무난합니다.

### 5. 일반대화 skip이 큰 개선 포인트

대회 metric은 일반대화 ground truth에서 `topk=[]`이면 1점, 문서를 하나라도 내면 0점입니다. 기존 skip rule은 15개만 제외했고, 추가로 일반대화로 보이는 5개가 검색되고 있었습니다.

이 5개를 `topk=[]`로 바꾼 skipfix 제출은 MAP `0.9152`, MRR `0.9197`로 크게 올랐습니다. 다만 이 방식은 현재 공개 eval 문장에 맞춘 rule 성격이 강하므로 private 평가 데이터가 다를 경우 일반화 리스크가 있습니다.

## 현재 추천 제출 후보

1. `results/rank_score_e1_t1_a08_top1fixed_submission.jsonl`
   - 현재 확인된 최고 전체 점수: MAP `0.9402`, MRR `0.9424`
   - E1 top1은 유지하고 T1의 top2/top3 보정 신호만 반영한 앙상블입니다.

2. `results/dense_bge_qwen_rewrite_bge_rerank_vllm_submission.jsonl`
   - 현재 확인된 최고 단일 모델 점수: MAP `0.9356`, MRR `0.9394`
   - BGE-M3 dense + Qwen rewrite + BGE reranker + skipfix

3. `results/dense_qwen_rewrite_rerank_skipfix_submission.jsonl`
   - 비교 기준 점수: MAP `0.9182`, MRR `0.9212`
   - Qwen rewrite + Qwen dense + Qwen reranker + skipfix
   - BGE reranker 계열이 private에서 흔들릴 경우를 대비한 강한 백업입니다.

4. `results/dense_upstage_rewrite_rerank_skipfix_submission.jsonl`
   - 비교 기준 점수: MAP `0.9152`, MRR `0.9197`
   - Upstage rewrite + Qwen dense + Qwen reranker + skipfix
   - rewrite 모델 다양성 확인용 기준선입니다.

## 코드 정리 상태

최고 점수 실험을 git에 올릴 때 실험 파일 여러 개가 서로 의존하지 않도록 공통 모듈을 분리했습니다.

- `rag_shared.py`: 데이터 경로, jsonl/csv 저장, 일반대화 skip rule
- `dense_retrieval.py`: Qwen embedding 기반 dense retrieval과 문서 임베딩 cache
- `qwen_rewrite.py`: Qwen standalone query rewrite와 rewrite cache
- `qwen_rerank.py`: Qwen reranker와 rerank 결과 생성
- `bge_retrieval.py`: BGE-M3 embedding 기반 dense retrieval과 문서 임베딩 cache
- `bge_rerank.py`: BGE reranker와 rerank 결과 생성
- `upstage_rewrite.py`: Upstage/Solar rewrite-only 기능

최고 단일 모델 경로인 `rag_dense_bge_qwen_rewrite_bge_rerank.py`는 다른 실험 스크립트를 import하지 않고, 위 공통 모듈만 사용합니다.
따라서 최종 제출용으로는 `rag_dense_bge_qwen_rewrite_bge_rerank.py`, `rag_shared.py`, `bge_retrieval.py`, `qwen_rewrite.py`, `bge_rerank.py`, `requirements.txt`를 핵심 파일로 보면 됩니다.

## 다음 전략

우선순위는 아래 순서가 좋습니다.

1. BGE reranker 조합을 현재 1순위 제출 후보로 유지
   - 이전 최고였던 Qwen reranker skipfix보다 MAP `+0.0174`, MRR `+0.0182` 높았습니다.
   - 같은 BGE-M3 embedding과 Qwen rewrite에서 reranker만 바꾼 비교라, 핵심 기여는 BGE reranker로 보는 것이 타당합니다.
   - Qwen reranker skipfix는 private 안정성 비교용 백업으로 유지합니다.

2. 일반대화 skip rule 정리
   - public 점수만 보면 효과가 매우 크지만, private 데이터가 다르면 문장 하드코딩은 위험합니다.
   - 최종 코드는 특정 eval 문장 암기보다 “인사”, “대화 종료”, “감정 호소”, “모델 정체성/능력 질문”, “감사/사과” 같은 intent 기반 high-precision rule로 정리하는 것이 좋습니다.

3. Qwen rewrite prompt ablation
   - rewrite가 멀티턴에만 적용되고 있으므로 비용이 낮습니다.
   - 단, 단일턴까지 rewrite하는 `--rewrite-all`은 원문 핵심어를 손상시킬 수 있어 별도 실험으로만 봅니다.

4. Reranker 후보 수 비용 최적화
   - public에서는 candidate_n 20/75/100이 같았습니다.
   - 속도/VRAM이 중요하면 20 또는 50을 쓰고, 최종 안정성은 50~100을 권장합니다.

5. Sparse hybrid는 후순위
   - sparse 단독 점수가 낮고, 영문/고유명사 query에서도 dense가 한국어 번역/음역 문서를 더 잘 찾는 사례가 있었습니다.
   - sparse를 쓴다면 sparse-only route가 아니라 dense 후보에 sparse 후보를 조금 union한 뒤 reranker로 재정렬하는 방식이 안전합니다.

6. BGE embedding ablation
   - `rag_dense_bge_qwen_rewrite_rerank.py`를 추가했습니다.
   - Qwen rewrite와 Qwen reranker는 유지하고 임베딩 모델만 `BAAI/bge-m3`로 바꾸는 실험입니다.
   - 리더보드 점수는 Qwen embedding 최고 조합과 동일한 MAP `0.9182`, MRR `0.9212`였습니다.
   - 제출 파일은 완전히 같지 않습니다. Qwen 최고 제출과 비교했을 때 ordered top3가 다른 row는 37개이고, top1이 다른 row는 2개입니다.
   - 즉 BGE가 일부 다른 후보를 가져오긴 했지만, public score에 영향을 주는 정답 위치는 바꾸지 못했습니다.
   - 단일 점수 개선은 없었지만, 다른 후보를 가져오는 row가 있으므로 앙상블 diversity 후보로는 남길 수 있습니다.

7. Document expansion
   - 문서 전체를 새 문서처럼 재작성하기보다, 각 문서가 검색될 만한 질문/키워드/표현 변형을 생성해 원본 `doc_id`에 붙이는 방식이 안전합니다.
   - 검색 recall을 올리는 보조 텍스트로만 사용하고, 최종 reranker 판단은 원문 `content` 기준으로 유지합니다.
   - 전체 4,272개 문서 생성 전에 50개 샘플로 생성 품질과 후보 recall 변화를 먼저 확인합니다.
   - 현재 `.venv`로 실험 가능하며, `flash-attn`/`vllm` 설치를 시도할 때만 별도 임시 venv를 사용합니다.

8. vLLM 대응
   - vLLM은 기존 transformers 코드를 자동으로 빠르게 만드는 플러그인이 아니라 별도 generation backend입니다.
   - query rewrite 경로에는 선택 옵션을 추가했고, 기본값은 기존 재현성을 위해 `transformers`로 유지했습니다.
   - reranker는 yes/no logits를 직접 쓰는 구조라 우선 transformers로 유지합니다.
   - 앞으로 document expansion처럼 생성량이 큰 코드는 `transformers`/`vllm` backend 선택 구조로 작성합니다.
   - vLLM은 `/data/ephemeral/home/.venv_vllm`에 별도 설치했으며, 기존 `/opt/conda`와 기본 `.venv`는 변경하지 않았습니다.

9. BGE reranker ablation
   - `rag_dense_bge_qwen_rewrite_bge_rerank.py`를 추가했습니다.
   - BGE-M3 embedding 후보군에 `BAAI/bge-reranker-v2-m3`를 붙여 Qwen reranker와 다른 ranking 신호를 만드는지 확인합니다.
   - 리더보드 결과 MAP `0.9356`, MRR `0.9394`로 최고 단일 모델 점수입니다.
   - vLLM pooling/classify 지원 환경에서는 `--bge-reranker-backend vllm` 옵션으로 실험할 수 있게 열어두었습니다.

### 6. BGE embedding ablation 결과

BGE-M3는 Qwen3-Embedding-8B를 대체하는 retriever 후보로 실험했습니다. Qwen rewrite, Qwen3-Reranker-8B, 일반대화 skip rule은 그대로 유지했습니다.

결과:

```text
Qwen3-Embedding-8B + Qwen reranker + Qwen rewrite + skipfix: MAP 0.9182, MRR 0.9212
BGE-M3 + Qwen reranker + Qwen rewrite + skipfix:             MAP 0.9182, MRR 0.9212
```

파일 비교:

- 일반대화 skip row는 둘 다 20개로 동일합니다.
- ordered top3가 완전히 같은 row는 183/220개입니다.
- top1이 같은 row는 218/220개입니다.
- top3 set이 같은 row는 185/220개입니다.
- 검색 대상 200개 기준으로는 top1이 198개 동일합니다.

해석:

- 점수가 같은 이유는 BGE와 Qwen이 최종 top1/top3의 핵심 정답 위치를 거의 바꾸지 못했기 때문입니다.
- 바뀐 37개도 대부분 top2/top3 변경이고, MRR에 직접 영향을 주는 top1 변경은 2개뿐이었습니다.
- Qwen reranker가 최종 순서를 강하게 정렬하기 때문에, retriever가 달라져도 top100 안의 강한 후보가 비슷하면 최종 top3가 수렴할 수 있습니다.
- 따라서 BGE는 단일 제출 개선보다는 Qwen 결과와 다른 후보가 필요한 fusion/앙상블 후보로 보는 것이 적절합니다.

## 모델/기술별 차이

### Sparse 검색: BM25/nori

BM25/nori는 임베딩 모델이 아니라 키워드 기반 검색기입니다. 정확히 겹치는 단어와 형태소 분석 결과에 민감합니다. 한국어 문서에서 영문 용어가 번역/음역되어 있으면 직접 매칭이 약해질 수 있습니다.

이번 실험에서는 sparse 단독이 dense보다 크게 낮았으므로 메인 retriever로 쓰기보다, 나중에 후보 보강용으로만 검토하는 것이 좋습니다.

### Dense 임베딩: Qwen3-Embedding-8B

Qwen3-Embedding-8B는 query와 document를 각각 벡터로 만드는 bi-encoder입니다. 문서 임베딩을 한 번 캐시한 뒤 query embedding과 cosine similarity를 계산해 후보를 뽑습니다.

이 단계가 sparse 대비 가장 큰 구조적 개선을 만들었습니다. 즉 현재 시스템의 1차 성능은 좋은 embedding retriever가 좌우합니다.

### Query rewrite: Upstage Solar vs Qwen

Solar rewrite는 sparse와 dense 모두에서 도움이 됐지만, 검색 여부 판단까지 맡겼을 때는 성능이 떨어졌습니다. 따라서 Solar는 “검색할지 말지”보다 “멀티턴을 standalone query로 바꾸는 역할”에 제한하는 것이 좋습니다.

Qwen rewrite는 동일 downstream 조건에서 Solar rewrite보다 약간 높았습니다. 가능한 이유는 Qwen embedding/reranker와 같은 계열이라 표현 방식이 더 잘 맞거나, 현재 prompt에서 핵심 용어 보존과 JSON-only 출력이 더 안정적으로 작동했기 때문입니다.

다만 차이는 MAP `+0.0030` 수준이라 “Qwen이 항상 Solar보다 rewrite를 잘한다”가 아니라 “현재 corpus와 public 리더보드 조건에서는 Qwen rewrite가 약간 더 좋았다”로 보는 것이 정확합니다.

### Reranker: Qwen3-Reranker-8B

Reranker는 dense가 뽑은 후보 문서들을 query-document pair로 다시 읽고 관련도를 재점수화합니다. Dense retriever가 후보를 잘 모아오면, reranker는 top3 순서를 직접 개선할 수 있습니다.

이번 실험에서 reranker는 dense rewrite 대비 MAP `+0.0614`를 만들었습니다. dense 이후 가장 큰 개선 축입니다.

### Reranker: BGE-Reranker-v2-m3

BGE-M3 embedding에 Qwen reranker를 붙였을 때는 MAP `0.9182`, MRR `0.9212`로 Qwen embedding 최고 조합과 같았습니다.
하지만 reranker까지 `BAAI/bge-reranker-v2-m3`로 바꾸자 MAP `0.9356`, MRR `0.9394`로 올랐습니다.

가장 큰 기여는 vLLM 자체보다 BGE reranker의 ranking 신호로 봅니다. 세 제출 모두 일반대화 skip row가 같고, BGE embedding + Qwen reranker에서 BGE embedding + BGE reranker로 바꿨을 때 ordered top3가 `40/220`개만 같을 정도로 최종 순서가 많이 달라졌습니다. vLLM은 실행 backend라 속도와 실행 가능성에 더 관련이 크며, 순수 성능 효과를 보려면 같은 BGE reranker를 transformers backend로도 제출해 비교해야 합니다.

## 주의할 점

- `answer` 필드는 현재 리더보드 점수에 직접 쓰이지 않는 것으로 보입니다. 답변 생성 LLM보다 topk ranking을 먼저 최적화해야 합니다.
- 과학 질문을 잘못 `topk=[]`로 만들면 해당 row 점수가 0이 됩니다. skip rule은 넓히기보다 high-precision으로 유지해야 합니다.
- private 리더보드가 같은 `eval.jsonl`의 다른 subset인지, 별도 hidden eval인지에 따라 skipfix의 일반화 성능이 달라질 수 있습니다.
- Qwen rewrite를 `--recompute-rewrite`로 다시 만들면 query가 달라질 수 있습니다. 제출 재현성을 위해 rewrite cache를 보존하는 것이 좋습니다.
- 임베딩 모델을 바꾸면 문서 임베딩 cache도 다시 만들어야 합니다. query rewrite만 바꾸는 경우에는 기존 dense doc cache를 재사용해도 됩니다.

## 대안 모델/방법

- Reranker:
  - 우선순위: `BAAI/bge-reranker-v2-m3`
  - 강한 백업: `Qwen/Qwen3-Reranker-8B`
  - OOM 또는 속도 문제: `Qwen/Qwen3-Reranker-0.6B`

- Embedding:
  - 현재 최고 단일 모델 조합: `BAAI/bge-m3`
  - 강한 백업: `Qwen/Qwen3-Embedding-8B`
  - 가벼운 smoke test: `Qwen/Qwen3-Embedding-0.6B`
  - 다른 embedding 모델은 diversity 목적의 앙상블 후보로는 가능하지만, 현재는 BGE/Qwen reranker 비교와 skip rule 일반화가 우선입니다.

- Query rewrite:
  - Qwen rewrite는 최고 단일 모델 anchor에 포함되어 있고 API 의존도가 없습니다.
  - Upstage rewrite는 안정적인 비교 기준선입니다.
  - rewrite는 검색 여부 판단이 아니라 standalone query 생성에만 제한적으로 쓰는 것이 좋습니다.

## 결론

현재 가장 효과적인 단일 모델 방향은 “BGE-M3 dense retrieval로 후보를 모으고, BGE reranker로 top3 순서를 다듬고, 일반대화는 보수적으로 skip하는 것”입니다. Rewrite는 현재 Qwen이 Solar보다 약간 우세합니다.

현재 가장 효과적인 전체 제출 방향은 “강한 E1 단일 모델을 anchor로 두고, E1 top1은 고정한 채 T1의 HyDE/QE/gemma reranker 신호로 top2/top3만 보정하는 것”입니다. 단순 RRF-only는 E1의 좋은 후보를 과하게 밀어내 하락했고, rank3-only gate는 너무 보수적이라 점수 변화가 없었습니다. 따라서 앞으로의 앙상블은 `Rank+score hybrid + E1 top1 fixed`를 기본으로 두고, 새 후보는 T1을 대체하기보다 낮은 weight로 추가하는 방향이 안전합니다.
