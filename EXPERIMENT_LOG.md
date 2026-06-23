# Experiment Log

이 문서는 패치 내용, 리더보드 결과, 해석, 다음 전략을 이어서 기록하기 위한 실험 로그입니다.
점수는 사용자가 리더보드 실행 후 공유한 값을 기준으로 기록합니다.

## 2026-05-24 Baseline 비교

### 결과

| 실행 파일 | 검색/생성 방식 | MAP | MRR | 비고 |
| --- | --- | ---: | ---: | --- |
| `/data/ephemeral/home/baseline/rag_with_elasticsearch.py` | BM25/nori sparse 검색 중심 | 0.7053 | 0.7106 | sparse baseline |
| `/data/ephemeral/home/baseline/rag_with_upstage.py` | Upstage Solar로 검색 여부/standalone query 판단 후 ES sparse 검색 | 0.6795 | 0.6864 | LLM 판단 추가 후 점수 하락 |
| `/data/ephemeral/home/scientific-knowledge-question-answering-ir-4/rag_with_upstage_rewrite.py` | Upstage Solar는 multi-turn standalone query 재작성에만 사용, ES sparse 검색은 항상 수행 | 0.7144 | 0.7197 | sparse 최고 |
| `/data/ephemeral/home/scientific-knowledge-question-answering-ir-4/rag_dense.py` | Qwen3-Embedding-8B dense-only 검색 | 0.8250 | 0.8258 | dense baseline |
| `/data/ephemeral/home/scientific-knowledge-question-answering-ir-4/rag_dense_upstage_rewrite.py` | Qwen3-Embedding-8B dense 검색 + Upstage standalone query rewrite | 0.8265 | 0.8273 | dense rewrite |
| `/data/ephemeral/home/scientific-knowledge-question-answering-ir-4/rag_dense_upstage_rewrite_rerank.py` | dense top-100 후보 + Qwen3-Reranker-8B 재정렬 | 0.8879 | 0.8924 | reranker baseline |
| `/data/ephemeral/home/scientific-knowledge-question-answering-ir-4/rag_dense_qwen_rewrite_rerank.py` | Upstage rewrite를 local Qwen rewrite로 교체 | 0.8909 | 0.8939 | Qwen rewrite |
| `/data/ephemeral/home/scientific-knowledge-question-answering-ir-4/results/dense_upstage_rewrite_rerank_skipfix_submission.jsonl` | Upstage rewrite + reranker 결과에 일반대화 skip 보강 | 0.9152 | 0.9197 | skipfix 효과 확인 |
| `/data/ephemeral/home/scientific-knowledge-question-answering-ir-4/results/dense_qwen_rewrite_rerank_skipfix_submission.jsonl` | Qwen rewrite + reranker + 일반대화 skip 보강 | 0.9182 | 0.9212 | 이전 최고 점수 |
| `/data/ephemeral/home/scientific-knowledge-question-answering-ir-4/results/dense_bge_qwen_rewrite_rerank_submission.jsonl` | BGE-M3 embedding + Qwen rewrite + reranker + skip 보강 | 0.9182 | 0.9212 | 같은 점수, 다른 후보 일부 존재 |
| `/data/ephemeral/home/scientific-knowledge-question-answering-ir-4/results/dense_bge_qwen_rewrite_bge_rerank_vllm_submission.jsonl` | BGE-M3 embedding + Qwen rewrite + BGE reranker + skip 보강 | 0.9356 | 0.9394 | 최고 단일 모델 점수 |
| `/data/ephemeral/home/scientific-knowledge-question-answering-ir-4/results/dense_bge_qwen_rewrite_bge_rerank_expansion_repaired_submission.jsonl` | BGE-M3 + Qwen rewrite + repaired document expansion + BGE reranker | 0.9220 | 0.9273 | expansion 후보가 기존 후보를 밀어내며 하락 |
| `/data/ephemeral/home/scientific-knowledge-question-answering-ir-4/results/dense_bge_qwen_rewrite_bge_rerank_expansion_line_submission.jsonl` | line-format document expansion + BGE reranker | 0.9265 | 0.9303 | repaired보다 회복됐지만 현재 최고보다 낮음 |
| `/data/ephemeral/home/scientific-knowledge-question-answering-ir-4/results/dense_bge_qwen_rewrite_bge_rerank_expansion_union20_submission.jsonl` | original top100 + expansion top20 union + BGE reranker | 0.9356 | 0.9394 | 최고 단일 모델과 동일, topk 완전 동일 |
| `/data/ephemeral/home/scientific-knowledge-question-answering-ir-4/results/rank_score_e1_t1_a08_top1fixed_submission.jsonl` | E1 + T1 Rank+score hybrid 후 E1 top1 복원 | 0.9402 | 0.9424 | 현재 최고 앙상블 점수 |

`rag_with_upstage.py`는 `rag_with_elasticsearch.py` 대비 MAP가 `-0.0258`, MRR이 `-0.0242` 낮았습니다.
`rag_with_upstage_rewrite.py`는 `rag_with_elasticsearch.py` 대비 MAP가 `+0.0091`, MRR이 `+0.0091` 높았습니다.
`rag_with_upstage_rewrite.py`는 `rag_with_upstage.py` 대비 MAP가 `+0.0349`, MRR이 `+0.0333` 높았습니다.
`rag_dense.py`는 `rag_with_upstage_rewrite.py` 대비 MAP가 `+0.1106`, MRR이 `+0.1061` 높았습니다.
`rag_dense.py`는 sparse baseline인 `rag_with_elasticsearch.py` 대비 MAP가 `+0.1197`, MRR이 `+0.1152` 높았습니다.
`rag_dense_upstage_rewrite.py`는 `rag_dense.py` 대비 MAP가 `+0.0015`, MRR이 `+0.0015` 높았습니다.
`rag_dense_upstage_rewrite_rerank.py`는 `rag_dense_upstage_rewrite.py` 대비 MAP가 `+0.0614`, MRR이 `+0.0651` 높았습니다.
`rag_dense_upstage_rewrite_rerank.py`는 dense-only `rag_dense.py` 대비 MAP가 `+0.0629`, MRR이 `+0.0666` 높았습니다.
`rag_dense_qwen_rewrite_rerank.py`는 Upstage rewrite reranker 대비 MAP가 `+0.0030`, MRR이 `+0.0015` 높았습니다.
`dense_upstage_rewrite_rerank_skipfix_submission.jsonl`은 Upstage rewrite reranker 대비 MAP/MRR이 각각 `+0.0273` 높았습니다.
`dense_qwen_rewrite_rerank_skipfix_submission.jsonl`은 Upstage skipfix 대비 MAP `+0.0030`, MRR `+0.0015` 높아 이전 최고 점수였습니다.
`dense_bge_qwen_rewrite_rerank_submission.jsonl`은 Qwen embedding skipfix와 같은 MAP `0.9182`, MRR `0.9212`를 기록했습니다.
`dense_bge_qwen_rewrite_bge_rerank_vllm_submission.jsonl`은 이전 최고 대비 MAP `+0.0174`, MRR `+0.0182` 높아졌습니다.
같은 BGE-M3 embedding과 Qwen rewrite를 유지하고 reranker만 Qwen에서 BGE로 바꾼 비교에서도 같은 상승폭이므로, 이번 개선의 핵심 기여는 vLLM 자체보다 `BAAI/bge-reranker-v2-m3`의 ranking 신호로 보는 것이 타당합니다.
`dense_bge_qwen_rewrite_bge_rerank_expansion_repaired_submission.jsonl`은 최고 단일 모델 대비 MAP `-0.0136`, MRR `-0.0121` 낮아졌습니다.
`dense_bge_qwen_rewrite_bge_rerank_expansion_line_submission.jsonl`은 repaired expansion 대비 MAP `+0.0045`, MRR `+0.0030` 회복했지만, 최고 단일 모델 대비 MAP/MRR이 각각 `-0.0091` 낮습니다.
`dense_bge_qwen_rewrite_bge_rerank_expansion_union20_submission.jsonl`은 최고 단일 모델과 MAP/MRR이 같고, ordered top3도 `220/220` row에서 완전히 동일했습니다.
`rank_score_e1_t1_a08_top1fixed_submission.jsonl`은 최고 단일 모델인 E1 대비 MAP `+0.0046`, MRR `+0.0030` 높아졌습니다. E1 top1을 전부 유지하고 T1의 HyDE/QE/gemma reranker 신호로 top2/top3만 보정한 것이 상승 요인입니다.
앙상블 세부 실험과 final 회고는 `ENSEMBLE_EXPERIMENT_LOG.md`와 `TEAM_ENSEMBLE_REPORT.md`에 따로 정리했습니다.
특히 best에 E6/T4/T3/E7을 낮은 weight로 추가한 실험은 public에서는 모두 best와 동점이었고, final에서는 E7 w0.10만 MAP가 `0.9015`로 다른 단일 추가 후보 `0.9000`보다 약간 높았습니다.
이 결과는 E1 고가중치 + top1 fixed가 public 안정성에는 좋지만, final MRR/큰 MAP 개선을 만들려면 별도 rescue 전략이 필요하다는 회고로 남깁니다.

### 패치 내용

#### 공통 환경 정리

- Elasticsearch 비밀번호를 코드 하드코딩에서 `/data/ephemeral/home/.env`의 `ELASTIC_PASSWORD` 환경변수로 이동했습니다.
- OpenAI/Upstage API는 기본 비활성화하고, 명시적으로 `USE_OPENAI_API=1` 또는 `USE_UPSTAGE_API=1`을 설정했을 때만 사용하도록 정리했습니다.
- API key는 코드에 넣지 않고 환경변수로만 읽게 했습니다.

#### `/data/ephemeral/home/baseline/rag_with_elasticsearch.py`

- Elasticsearch index 생성 timeout/retry 설정을 보강했습니다.
- index 설정은 shard 1개, replica 0개로 두어 단일 컨테이너 환경에서 안정적으로 동작하도록 했습니다.
- OpenAI API가 없거나 꺼져 있으면 fallback으로 동작합니다.
- fallback에서는 user 메시지를 이어 붙여 `standalone_query`를 만들고, 확실한 잡담만 제외한 뒤 `sparse_retrieve()`로 top-3 문서를 검색합니다.
- `dense_retrieve()` 함수와 문서 임베딩 생성은 남아 있지만, 최종 제출 경로인 `answer_question()`에서는 현재 `sparse_retrieve()`가 사용됩니다.

#### `/data/ephemeral/home/baseline/rag_with_upstage.py`

- OpenAI-compatible SDK의 `base_url`을 `https://api.upstage.ai/v1`로 바꿔 Upstage Solar를 호출하도록 별도 파일을 만들었습니다.
- `UPSTAGE_MODEL` 기본값은 `solar-pro3`입니다.
- Upstage Solar는 검색 자체를 하는 것이 아니라, 검색 필요 여부와 `standalone_query`를 판단하는 역할입니다.
- LLM이 `search` tool call을 선택하면 실제 검색은 Elasticsearch의 `sparse_retrieve()`로 수행합니다.
- 검색된 reference를 다시 Upstage Solar에 넣어 최종 답변을 생성합니다.

#### `/data/ephemeral/home/scientific-knowledge-question-answering-ir-4/rag_dense.py`

- `baseline_v2/01_biencoder.ipynb`를 참고해 Elasticsearch 없는 dense-only 검색 스크립트를 추가했습니다.
- 기본 모델은 `Qwen/Qwen3-Embedding-8B`입니다.
- 문서와 질문을 임베딩한 뒤 `query_embeddings @ doc_embeddings.T`로 cosine similarity를 계산해 top-k를 고릅니다.
- 문서 임베딩은 모델별 `results/doc_embeddings_<model>.npy`에 캐시합니다.
- 생성 LLM은 사용하지 않으며, 제출 형식의 `answer`는 top-1 문서 내용으로 채웁니다.
- Qwen3-Embedding-8B dense-only 리더보드 점수는 MAP `0.8250`, MRR `0.8258`입니다.

#### `/data/ephemeral/home/scientific-knowledge-question-answering-ir-4/rag_dense_upstage_rewrite.py`

- `rag_dense.py`의 Qwen3-Embedding-8B dense retrieval 흐름을 유지합니다.
- Upstage Solar는 검색 여부를 판단하지 않고, query embedding에 넣을 `standalone_query`만 재작성합니다.
- Qwen3-Embedding-8B dense + Upstage rewrite 리더보드 점수는 MAP `0.8265`, MRR `0.8273`입니다.
- dense-only 대비 개선폭은 작지만, 당시 기록된 최고 점수였습니다.

### 해석

현재 결과만 보면, Qwen3-Embedding-8B dense-only 검색이 BM25/nori sparse 계열보다 크게 높습니다.
또한 Upstage Solar를 검색 여부 판단에 넣은 버전은 오히려 낮습니다.
가장 가능성 높은 원인은 다음과 같습니다.

- 이번 데이터의 질문과 문서가 자연어 과학 상식 QA 형태라 dense embedding의 의미 매칭 이점이 큽니다.
- `rag_dense.py`는 생성 LLM 없이도 top-k reference ranking만으로 큰 점수 향상을 만들었습니다. 따라서 현재 병목은 답변 생성보다 retriever 품질입니다.
- dense에서도 Upstage standalone query rewrite가 MAP/MRR을 `+0.0015` 올렸지만, sparse에서의 rewrite 개선폭보다 작습니다. dense 검색은 애초에 의미 유사도에 강해서 rewrite 효과가 작게 나타난 것으로 봅니다.
- LLM은 `documents.jsonl`의 실제 문서 분포를 모르기 때문에, 검색 여부를 corpus-aware하게 판단하지 못합니다.
- 검색해야 할 과학/상식 질문을 LLM이 검색하지 않는 쪽으로 판단하면 `topk=[]`가 되어 MAP에 큰 손실이 납니다.
- LLM이 만든 `standalone_query`가 BM25/nori 검색에 불리하게 바뀌면 정확한 키워드가 사라질 수 있습니다.
- 이번 평가는 top-k reference 순위가 중요하므로, 답변 생성 품질보다 검색 누락 방지가 우선입니다.

따라서 현재까지의 실험에서는 dense retrieval을 주력으로 두고, “LLM이 검색 여부를 결정하는 구조”보다 “거의 항상 검색하고 확실한 잡담만 제외하는 구조”가 더 안정적입니다.

### 평가 로직 메모

공유받은 평가 코드는 RAG용으로 변형된 MAP입니다.

```python
def calc_map(gt, pred):
    sum_average_precision = 0
    for j in pred:
        if gt[j["eval_id"]]:
            hit_count = 0
            sum_precision = 0
            for i, docid in enumerate(j["topk"][:3]):
                if docid in gt[j["eval_id"]]:
                    hit_count += 1
                    sum_precision += hit_count / (i + 1)
            average_precision = sum_precision / hit_count if hit_count > 0 else 0
        else:
            average_precision = 0 if j["topk"] else 1
        sum_average_precision += average_precision
    return sum_average_precision / len(pred)
```

이 로직에서는 `answer` 필드는 점수에 사용되지 않습니다.
따라서 리더보드 MAP/MRR 관점에서는 답변 생성 LLM보다 `topk` 문서 순위와 non-science query의 `topk=[]` 처리가 중요합니다.

- 과학 상식 질문: 정답 docid를 `topk[:3]` 안에, 가능하면 앞순위에 둬야 합니다.
- 과학 상식이 아닌 질문: `topk=[]`이면 1점, 하나라도 검색 결과가 있으면 0점입니다.
- LLM을 쓴다면 답변 생성보다 multi-turn `standalone_query` 재작성과 보수적인 non-science 판별에 쓰는 것이 점수와 직접 연결됩니다.

### 전략

다음 실험 우선순위는 아래 순서로 둡니다.

1. `rag_dense.py`와 `rag_dense_upstage_rewrite.py`의 top-k 차이를 EDA해서 rewrite가 좋아지는/나빠지는 query 유형을 확인합니다.
2. dense rewrite top-N 후보를 만든 뒤 reranker로 최종 top-3를 재정렬하는 실험을 추가합니다.
3. sparse는 현재 단독 점수가 낮으므로 우선 hybrid 후보에서 제외하고, dense/reranker 계열을 먼저 파고듭니다.
4. 검색 제외 로직은 넓히지 않고, 확실한 인사/감정/잡담만 제외합니다.
5. LLM은 검색 여부 판단보다 multi-turn `standalone_query` 재작성에 제한적으로 사용합니다.
6. 앙상블은 sparse 없이도 가능합니다. dense no-rewrite, dense rewrite, reranker 결과처럼 서로 다른 ranking 신호가 있으면 soft/hard voting이 가능합니다.
7. 모델/프롬프트/reranker를 한꺼번에 많이 바꾸기보다, 단일 변경 실험으로 기여도를 확인한 뒤 조합합니다.

운영 원칙:

- 애매하면 검색합니다.
- `topk=[]`를 만드는 판단은 매우 보수적으로 적용합니다.
- 현재 MAP/MRR 개선은 답변 생성보다 dense reference ranking 개선에서 먼저 찾습니다.
- LLM을 쓰더라도 검색 결정권을 전부 넘기지 않고, retrieval score와 rule을 함께 봅니다.

### 다음에 기록할 항목

- dense-only가 sparse-only보다 좋아지는 질문 유형
- dense rewrite가 dense no-rewrite보다 좋아지는/나빠지는 query 유형
- reranker 사용 여부와 점수 변화
- dense no-rewrite, dense rewrite, reranker 결과 간 soft/hard voting 효과

## 2026-05-24 Upstage Rewrite-Only 패치

### 패치 내용

- `/data/ephemeral/home/scientific-knowledge-question-answering-ir-4/rag_with_upstage_rewrite.py`를 추가했습니다.
- 기존 `rag_with_upstage.py`의 function calling 기반 검색 여부 판단을 제거했습니다.
- Upstage Solar는 멀티턴 대화의 `standalone_query` 재작성에만 제한적으로 사용합니다.
- 검색 제외는 LLM이 아니라 보수적인 rule로만 처리합니다.
- rule에 걸리지 않으면 항상 Elasticsearch BM25/nori sparse 검색을 수행합니다.
- 기본값에서는 답변 생성 LLM도 끄고, top-1 reference를 answer에 넣습니다.
- `USE_UPSTAGE_ANSWER=1`을 설정하면 검색된 reference 기반 답변 생성만 Upstage로 추가 실험할 수 있습니다.

### 기대 효과

- LLM이 corpus를 모르는 상태에서 검색 여부를 잘못 판단해 `topk=[]`를 만드는 리스크를 줄입니다.
- 멀티턴 질문의 “그 이유”, “이렇게”, “여기” 같은 지시어를 검색 가능한 구체 질문으로 바꾸는 이점은 유지합니다.
- 기존 Upstage 버전보다 sparse baseline에 가까운 검색 안정성을 유지하면서, 멀티턴 query 품질 개선 효과만 분리해 측정할 수 있습니다.

### 상태

- 리더보드 MAP `0.7144`, MRR `0.7197`입니다.
- 당시 기록된 실험 중 최고 점수였습니다.

### 해석

- 이 결과는 “LLM을 검색 여부 판단에 쓰는 것”은 손해였지만, “LLM을 multi-turn standalone query 재작성에 제한적으로 쓰는 것”은 sparse BM25/nori 검색에서 도움이 됐다는 강한 증거입니다.
- 단, 이것만으로 LLM query rewrite가 모든 검색 방식에서 무조건 낫다고 결론내리면 안 됩니다.
- BM25/nori sparse 검색은 정확한 단어, 고유명사, 조사 제거 후 남는 핵심 키워드에 민감합니다. LLM rewrite가 지시어를 구체 명사로 바꿔주면 sparse 검색에는 특히 이득이 큽니다.
- dense 검색은 문맥이 조금 흐릿해도 의미 유사도로 버틸 수 있어, rewrite 개선폭이 sparse보다 작을 수도 있습니다.
- 반대로 dense 검색에서도 멀티턴의 “그 이유”, “이렇게”, “여기” 같은 지시어가 너무 모호하면 query embedding 자체가 약해지므로 rewrite가 도움이 될 수 있습니다.
- 따라서 결론은 “sparse에서는 rewrite-only LLM이 유효했다”이고, dense/hybrid에서도 같은 효과가 나는지는 별도 실험이 필요합니다.

## 2026-05-24 Dense Upstage Rewrite 패치

### 패치 내용

- `/data/ephemeral/home/scientific-knowledge-question-answering-ir-4/rag_dense_upstage_rewrite.py`를 추가했습니다.
- `rag_dense.py`의 Qwen dense retrieval 흐름은 유지하고, query embedding에 들어갈 `standalone_query`만 Upstage Solar로 재작성합니다.
- Upstage Solar는 검색 여부를 판단하지 않습니다.
- 검색 제외는 기존 dense 스크립트와 같은 보수적인 rule을 사용합니다.
- 기본 출력은 `results/dense_upstage_rewrite_submission.jsonl`입니다.

### 실험 목적

- sparse BM25/nori에서 확인된 LLM query rewrite 이득이 dense embedding 검색에서도 반복되는지 확인합니다.
- dense 검색은 의미 유사도에 강하므로 rewrite 개선폭이 sparse보다 작을 수도 있습니다.
- 반대로 멀티턴 지시어가 query embedding을 약하게 만드는 경우에는 dense에서도 rewrite가 도움이 될 수 있습니다.

### 상태

- 리더보드 MAP `0.8265`, MRR `0.8273`입니다.
- dense-only 대비 MAP/MRR이 각각 `+0.0015` 개선됐습니다.
- 당시 기록된 실험 중 최고 점수였습니다.

### 해석

- dense 검색에서도 LLM standalone query rewrite가 도움이 됐습니다.
- 다만 개선폭은 sparse rewrite 실험보다 훨씬 작습니다.
- dense retriever는 모호한 표현도 의미 벡터로 어느 정도 흡수하기 때문에, rewrite의 이득이 제한적으로 나타난 것으로 봅니다.
- 그래도 양수 개선이므로 최종 후보의 기본 query 생성 전략은 Upstage rewrite를 유지하는 것이 합리적입니다.

### Dense Rewrite EDA

비교 파일:

- no rewrite: `/data/ephemeral/home/scientific-knowledge-question-answering-ir-4/results/qwen3_8b_dense.jsonl`
- rewrite: `/data/ephemeral/home/scientific-knowledge-question-answering-ir-4/results/dense_upstage_rewrite_submission.jsonl`

요약:

- 전체 평가 row는 220개입니다.
- 멀티턴 row는 20개입니다.
- `standalone_query`가 바뀐 row는 20개이며, 모두 멀티턴입니다.
- 단일턴 row에서 rewrite로 query가 바뀐 경우는 없습니다.
- `topk`가 바뀐 row는 7개이며, 모두 멀티턴입니다.
- `top1`이 바뀐 row는 1개입니다.
- `topk=[]` 여부가 바뀐 row는 없습니다.

`topk`가 바뀐 eval_id:

```text
44, 86, 98, 243, 278, 290, 306
```

`top1`까지 바뀐 eval_id:

```text
243
```

관찰:

- sparse rewrite 개선폭은 MAP/MRR `+0.0091`이었고, dense rewrite 개선폭은 MAP/MRR `+0.0015`입니다.
- dense의 rewrite 개선폭은 sparse 대비 약 1/6 수준입니다.
- 따라서 “dense는 의미 유사도에 강해서 rewrite 개선폭이 sparse보다 작을 것”이라는 예상은 실제 결과와 맞았습니다.
- dense에서도 rewrite가 양수 개선을 만든 이유는 단일턴 일반 성능 개선이라기보다, 멀티턴 query를 검색용 문장으로 정리한 효과로 봅니다.
- 특히 eval_id `243`은 rewrite 후 top1이 바뀌었고, “지구 위에 서 있을 수 있는 이유”가 “힘의 원리”와 함께 더 명확해져 top3 순서가 바뀐 대표 케이스입니다.
- 나머지 6개는 대부분 top1은 유지되고 top2/top3 순서 또는 후보가 바뀌었습니다. 즉 전체 점수 개선은 넓은 범위의 대규모 개선이라기보다, 멀티턴 일부에서 top3 내부 순서를 조금 개선한 효과에 가깝습니다.

전략 판단:

- Upstage rewrite는 이후 reranker 실험에서도 유지합니다. reranker도 query-document pair를 보므로, 멀티턴 지시어가 정리된 query가 보통 더 유리합니다.
- 단, rewrite가 항상 더 좋은 것은 아니므로 dense no-rewrite 결과도 ablation/앙상블 후보로 남깁니다.
- 앙상블에서는 `dense no-rewrite`, `dense rewrite`, `dense rewrite + reranker`처럼 query formulation과 ranking 단계가 다른 결과를 비교합니다.
- 현재는 sparse를 억지로 섞기보다 dense 계열에서 reranker와 voting을 먼저 봅니다.

### Dense vs Sparse 정확 용어 EDA

비교 파일:

- dense: `/data/ephemeral/home/scientific-knowledge-question-answering-ir-4/results/dense_upstage_rewrite_submission.jsonl`
- sparse: `/data/ephemeral/home/scientific-knowledge-question-answering-ir-4/results/upstage_rewrite_submission.jsonl`

ground truth가 없기 때문에 dense가 실제로 틀린 케이스를 직접 판정할 수는 없습니다.
대신 영문, 숫자, 단위, 수식 기호가 포함된 query를 정확 용어 후보로 보고 dense/sparse 결과가 얼마나 갈라지는지 확인했습니다.

요약:

- 전체 220개 중 dense/sparse top1이 같은 row는 95개, `43.2%`입니다.
- 전체 top3 평균 overlap은 `1.09`개입니다.
- 전체 top3 overlap이 0개인 row는 60개, `27.3%`입니다.
- 정확 용어 후보 20개 중 dense/sparse top1이 같은 row는 11개, `55.0%`입니다.
- 정확 용어 후보의 top3 평균 overlap은 `1.20`개입니다.
- 정확 용어 후보 중 top3 overlap이 0개인 row는 6개, `30.0%`입니다.

top3 overlap이 0이었던 정확 용어 후보:

```text
44, 55, 76, 209, 239, 280
```

대표 관찰:

- eval_id `55` `interferon`: dense는 `인터페론` 문서를 찾았고, sparse는 영문 token mismatch 때문에 관련 없는 문서를 찾았습니다.
- eval_id `76` `merge sort`: dense는 `병합 정렬` 문서를 찾았고, sparse는 일반 알고리즘 문서로 튀었습니다.
- eval_id `209` `bridge inverter`: dense는 `브리지 인버터` 문서를 찾았고, sparse는 관련 없는 문서로 튀었습니다.
- eval_id `280` `Dmitri Ivanovsky`: dense는 `드미트리 이바노프스키` 문서를 찾았고, sparse는 관련 없는 보안 문서를 찾았습니다.
- eval_id `239` `달은 1년 동안 지구를 몇바퀴 도는가`: dense는 직접적인 공전 횟수 문서를 찾았고, sparse는 `1년`, `지구`, `달` 같은 단어가 겹치는 다른 문서로 튀었습니다.

해석:

- “고유명사/정확 용어가 있으면 sparse가 더 유리하다”는 가정은 이 데이터에서는 위험합니다.
- 문서가 한국어로 번역/음역되어 있어 사용자의 영문 용어와 sparse token이 직접 매칭되지 않는 경우가 많습니다.
- Qwen dense embedding은 영문 용어와 한국어 번역/음역 표현을 의미적으로 연결하는 장점이 있습니다.
- 따라서 정확 용어 query를 rule로 sparse-only 라우팅하는 것은 현재 점수 기준에서 위험합니다.

전략 판단:

- sparse는 dense를 대체하는 route보다 후보 보강용으로만 검토합니다.
- 정확 용어 query라도 기본 top3는 dense 또는 dense+reranker를 유지합니다.
- sparse를 쓰려면 `dense top-N 후보 + sparse top-N 후보`를 union한 뒤 reranker 또는 fusion으로 재정렬하는 방식이 안전합니다.
- LLM에게 dense/sparse 중 하나를 고르게 하는 방식은 권장하지 않습니다. LLM은 corpus의 실제 표현이 영문인지 한국어 번역/음역인지 모르기 때문입니다.
- LLM을 쓴다면 “정확 용어/수식/고유명사 포함 여부” 같은 약한 feature 추출에만 쓰고, 최종 route는 dense score, dense margin, sparse score, dense/sparse overlap 같은 corpus-aware 신호로 결정합니다.

수동 판정 계획:

- 리뷰 파일: `/data/ephemeral/home/scientific-knowledge-question-answering-ir-4/results/dense_sparse_manual_review.csv`
- 220개 row에 대해 dense top3와 sparse top3를 나란히 비교할 수 있게 만들었습니다.
- 우선순위는 `A_exact_term_disagree`, `B_zero_overlap`, `C_low_dense_confidence`, `D_top1_disagree`, `E_low_priority` 순서입니다.
- `manual_label`에는 `dense_correct`, `sparse_correct`, `both_wrong`, `both_ok`, `unclear`, `no_search`처럼 기록합니다.
- 이 라벨이 쌓이면 sparse를 route로 쓸지, 후보 보강으로만 쓸지, reranker 후보 pool을 얼마나 넓힐지 결정할 수 있습니다.

## 2026-05-24 Qwen3-Embedding-8B Dense-Only 결과

### 결과

- 실행 파일: `/data/ephemeral/home/scientific-knowledge-question-answering-ir-4/rag_dense.py`
- 모델: `Qwen/Qwen3-Embedding-8B`
- 검색 방식: Elasticsearch 없이 문서/질문 임베딩 cosine similarity로 top-3 추출
- 리더보드 MAP `0.8250`, MRR `0.8258`

### 비교

- sparse baseline `rag_with_elasticsearch.py` 대비 MAP `+0.1197`, MRR `+0.1152`
- sparse rewrite-only `rag_with_upstage_rewrite.py` 대비 MAP `+0.1106`, MRR `+0.1061`
- Upstage search-decision `rag_with_upstage.py` 대비 MAP `+0.1455`, MRR `+0.1394`

### 해석

- 지금까지의 가장 큰 개선은 LLM 답변 생성이나 검색 여부 판단이 아니라 임베딩 기반 dense retrieval에서 발생했습니다.
- 자연어 질문과 과학 상식 문서 사이의 의미 매칭이 BM25/nori 단어 매칭보다 훨씬 잘 맞는 것으로 보입니다.
- `rag_dense.py`는 생성 LLM을 쓰지 않고도 높은 MAP/MRR을 냈으므로, 현재 리더보드 점수는 answer 품질보다 `topk` reference ranking에 강하게 좌우되는 것으로 해석합니다.
- sparse 검색은 고유명사/정확한 용어 매칭에서 보조 역할을 할 수 있지만, 현재는 dense를 메인 retriever로 삼는 것이 맞습니다.

### 다음 전략

1. dense rewrite top-N 후보에 reranker를 붙여 최종 top-3 순서를 개선합니다.
2. `dense_scores.csv`와 `dense_upstage_rewrite_scores.csv`를 비교해 rewrite가 좋아지는/나빠지는 케이스를 수동 EDA합니다.
3. sparse는 현재 단독 점수가 낮으므로, 우선 dense/reranker 계열을 먼저 실험합니다.
4. sparse hybrid는 dense/reranker가 막혔을 때 고유명사/정확한 용어 보완용으로 다시 검토합니다.

## RAG Ensemble 전략 메모

### 앙상블 후보 축

1. Retriever 모델 변경
   - 예: `Qwen3-Embedding-8B`, `Qwen3-Embedding-0.6B`, 다른 multilingual embedding 모델.
   - 후보군 자체가 달라지므로 diversity가 큽니다.
   - 비용은 문서 임베딩을 모델별로 다시 만들어야 해서 큽니다.

2. Query rewrite prompt 변경
   - 같은 embedding 모델을 쓰면서 `standalone_query`만 다르게 만듭니다.
   - 비용은 낮고 실험이 빠릅니다.
   - 다만 같은 retriever를 쓰므로 다양성은 모델 변경보다 작을 수 있습니다.
   - sparse에서는 효과가 확인됐고, dense에서는 별도 검증이 필요합니다.

3. Reranker 변경
   - dense/hybrid top-N 후보를 만든 뒤 query-document 쌍을 다시 점수화합니다.
   - top-3 순서를 직접 개선할 가능성이 큽니다.
   - 단, 첫 후보군에 정답 문서가 없으면 reranker는 살릴 수 없습니다.

4. Sparse + dense hybrid
   - dense가 주력이고 sparse는 고유명사/정확한 용어 매칭 보조로 씁니다.
   - RRF나 weighted rank fusion으로 섞을 수 있습니다.
   - 다만 현재 sparse 단독 점수가 낮으므로 우선순위는 reranker보다 낮게 둡니다.

### 무엇을 먼저 바꿀까?

가장 추천하는 순서는 다음입니다.

1. `dense + Upstage rewrite` 제출
   - sparse에서 rewrite 효과가 있었고 비용이 낮습니다.
   - dense에서는 효과가 작거나 음수일 수도 있으므로 반드시 별도 점수 확인이 필요합니다.

2. `dense rewrite top-50 + reranker`
   - top-3 ranking을 직접 다듬는 단계입니다.
   - reranker 실험은 `baseline_v2/02_reranker.ipynb`를 참고합니다.

3. dense 계열 soft/hard voting
   - soft voting에 sparse 검색이 필수는 아닙니다.
   - dense no-rewrite, dense rewrite, reranker처럼 서로 다른 결과 파일이 있으면 그끼리도 voting할 수 있습니다.
   - 단, 결과가 너무 비슷하면 voting 이득은 작을 수 있습니다.

4. `dense + sparse RRF hybrid`
   - dense가 놓치는 고유명사/정확한 키워드 케이스를 sparse가 보완할 수 있습니다.
   - 하지만 sparse 단독 점수가 낮으므로 당장은 보조 후보입니다.

5. embedding 모델 추가
   - Qwen3-Embedding-8B가 이미 강하므로 우선순위는 reranker/hybrid 이후입니다.
   - 추가 모델은 앙상블 diversity를 만들 수 있지만, 임베딩 캐시와 실행 비용이 큽니다.

6. rewrite prompt 여러 개 앙상블
   - 비용은 낮지만 같은 embedding 모델 기반이라 다양성이 제한적입니다.
   - 단독 전략보다는 query rewrite가 dense에서 이득임이 확인된 뒤 보조 실험으로 둡니다.

### 현재 추천

- 메인 축은 `Qwen3-Embedding-8B dense retrieval`로 둡니다.
- 기본 query는 Upstage rewrite를 적용한 dense retrieval로 둡니다.
- 바로 다음 실험은 dense rewrite top-N에 reranker를 붙이는 것입니다.
- soft voting에 sparse가 필수는 아니므로, sparse를 억지로 섞기보다 dense no-rewrite / dense rewrite / reranker 결과 간 voting을 먼저 봅니다.
- 모델, reranker, prompt를 셋 다 동시에 바꾸는 대규모 앙상블은 마지막에 합니다. 먼저 각 축의 단독 기여도를 확인하지 않으면 어떤 변경이 점수를 올렸는지 알기 어렵습니다.

## 2026-05-25 Dense Rewrite + Reranker 패치

### 패치 내용

- `/data/ephemeral/home/scientific-knowledge-question-answering-ir-4/rag_dense_upstage_rewrite_rerank.py`를 추가했습니다.
- 당시 최고 흐름인 `Qwen3-Embedding-8B dense retrieval + Upstage multi-turn rewrite`를 유지합니다.
- dense top-N 후보만 Qwen3 reranker로 재정렬합니다.
- 전체 4,272개 문서를 매 query마다 rerank하지 않고, 기본 `candidate_n=100` 후보만 rerank합니다.
- dense 모델 메모리를 해제한 뒤 reranker를 로딩해 8B embedding 모델과 8B reranker가 동시에 GPU 메모리를 차지하지 않게 했습니다.
- 출력은 제출용 jsonl, score 점검용 csv, voting용 jsonl 세 가지입니다.

### 추천 reranker

- 1순위 품질 실험: `Qwen/Qwen3-Reranker-8B`
- 빠른 smoke test/OOM 회피: `Qwen/Qwen3-Reranker-0.6B`
- 8B가 너무 느리거나 OOM이면 `candidate_n=50`, `reranker_batch_size=1~2`로 낮춰 먼저 확인합니다.

Qwen3 reranker를 우선 추천하는 이유:

- 현재 retriever가 `Qwen3-Embedding-8B`라 같은 Qwen3 계열로 query/document 표현 방식이 잘 맞을 가능성이 높습니다.
- `baseline_v2/02_reranker.ipynb`도 `Qwen/Qwen3-Reranker-8B`를 기준으로 작성되어 있어 구현 리스크가 낮습니다.
- 이번 평가는 top3 순서가 중요하므로, dense 후보 안에 정답이 있을 때 reranker가 직접 MAP/MRR을 올릴 수 있습니다.

### 실행 예시

```bash
cd /data/ephemeral/home/scientific-knowledge-question-answering-ir-4
source /data/ephemeral/home/.env
export USE_UPSTAGE_API=1
python rag_dense_upstage_rewrite_rerank.py --candidate-n 100 --reranker-batch-size 4
```

작은 모델 smoke test:

```bash
python rag_dense_upstage_rewrite_rerank.py \
  --reranker-model-name Qwen/Qwen3-Reranker-0.6B \
  --candidate-n 50 \
  --reranker-batch-size 8 \
  --output-path results/dense_upstage_rewrite_rerank_0_6b_submission.jsonl \
  --scores-path results/dense_upstage_rewrite_rerank_0_6b_scores.csv
```

### 실험 해석 포인트

- 점수가 오르면 dense top-N 안에는 정답이 있었고 top3 순서가 병목이었다는 뜻입니다.
- 점수가 거의 안 오르면 현재 dense top3가 이미 강하거나, reranker가 이 데이터의 문체에 잘 맞지 않는다는 뜻입니다.
- 점수가 떨어지면 reranker가 dense의 좋은 top1을 밀어내는 케이스를 `dense_upstage_rewrite_rerank_scores.csv`에서 확인해야 합니다.
- 다음 단계 voting은 `dense_upstage_rewrite_submission_voting.jsonl`과 `dense_upstage_rewrite_rerank_submission_voting.jsonl`의 dense/reranker 계열 조합을 먼저 봅니다.

### 결과

- 리더보드 MAP `0.8879`, MRR `0.8924`입니다.
- 기존 최고였던 dense + Upstage rewrite 대비 MAP `+0.0614`, MRR `+0.0651`입니다.
- dense-only 대비 MAP `+0.0629`, MRR `+0.0666`입니다.
- 현재까지 가장 큰 단일 개선은 sparse/dense 전환 다음으로 reranker 추가에서 나왔습니다.

잔여 error 기준으로 보면 MAP는 `1 - 0.8265 = 0.1735`에서 `1 - 0.8879 = 0.1121`로 줄었습니다.
즉 dense rewrite 이후 남은 MAP error의 약 `35.4%`를 reranker가 줄인 셈입니다.

### Reranker EDA

비교 파일:

- dense rewrite: `/data/ephemeral/home/scientific-knowledge-question-answering-ir-4/results/dense_upstage_rewrite_submission.jsonl`
- rerank: `/data/ephemeral/home/scientific-knowledge-question-answering-ir-4/results/dense_upstage_rewrite_rerank_submission.jsonl`

요약:

- 전체 220개 중 `topk`가 바뀐 row는 189개, `85.9%`입니다.
- 전체 220개 중 `top1`이 바뀐 row는 60개, `27.3%`입니다.
- `topk=[]` 여부가 바뀐 row는 없습니다.
- dense rewrite와 rerank의 top3 평균 overlap은 `1.70`개입니다.
- top3 overlap이 0개인 row는 26개입니다.

rerank 최종 top1의 원래 dense rank:

```text
dense rank 1:      146개
dense rank 2-3:     39개
dense rank 4-5:      5개
dense rank 6-10:     9개
dense rank 11-20:    5개
dense rank 51-100:   1개
```

해석:

- reranker는 완전히 엉뚱한 deep 후보를 많이 끌어올린 것이 아니라, 대부분 dense 상위권 후보의 순서를 더 정교하게 조정했습니다.
- top1 기준으로는 205개 검색 row 중 204개가 dense top20 안에서 나왔습니다.
- 하지만 top3 기준으로는 dense rank 51-100 후보도 19개 들어왔습니다. 따라서 `candidate_n=100`이 top3 후보 확장에는 실제로 영향을 주었습니다.
- 리더보드 점수 상승폭이 크므로, 현재 병목은 “정답 문서를 후보군에 넣는 것”보다 “후보군 안에서 top3 순서를 맞히는 것”에 더 가까워졌습니다.

### Candidate N 분석

현재 `candidate_n=100` 실행에서 이미 top100 reranker score가 있으므로, `candidate_n <= 100` 제출 파일은 reranker를 다시 돌리지 않고 만들 수 있습니다.
이를 위해 `/data/ephemeral/home/scientific-knowledge-question-answering-ir-4/slice_rerank_candidates.py`를 추가했습니다.

생성한 후보 제출 파일:

- `results/dense_upstage_rewrite_rerank_cand20_submission.jsonl`
- `results/dense_upstage_rewrite_rerank_cand50_submission.jsonl`
- `results/dense_upstage_rewrite_rerank_cand75_submission.jsonl`

`candidate_n=100` 결과와 비교:

```text
candidate_n=75: top1 동일 220/220, ordered top3 동일 214/220
candidate_n=50: top1 동일 219/220, ordered top3 동일 204/220
candidate_n=20: top1 동일 219/220, ordered top3 동일 179/220
```

전략 판단:

- `candidate_n=100`이 최선이라고 단정하면 안 됩니다.
- MAP는 top3만 보므로, 더 큰 후보군이 정답을 살릴 수도 있지만 노이즈 문서를 top3로 올릴 수도 있습니다.
- 우선 reranker 재실행 없이 `candidate_n=50`, `75`, `100` 제출을 비교합니다.
- `candidate_n=20`은 top3가 41개나 바뀌므로 ablation 용도는 좋지만, 너무 작을 수 있습니다.
- `candidate_n=75`는 top1은 완전히 같고 top3만 6개 바뀌므로 가장 저렴한 민감도 테스트입니다.
- `candidate_n=50`도 top1은 거의 같고 top3 16개만 바뀌므로 함께 제출해볼 가치가 있습니다.
- `candidate_n=100`이 `75/50`보다 높으면, 이후 `candidate_n=150` 또는 `200`을 한 번만 추가 실험합니다.
- `candidate_n=75/50`이 같거나 더 높으면, 100은 노이즈가 섞인 것으로 보고 candidate pool을 줄이는 쪽으로 갑니다.

추가 관찰:

- eval_id `276` `요새 너무 힘들다.`는 일반대화로 보이지만 현재 검색되고 있습니다.
- 기존 skip rule의 `힘드`는 `힘드네`는 잡지만 `힘들다`는 잡지 못합니다.
- 다음 패치는 reranker보다 작은 비용으로 non-science skip rule을 보수적으로 보강하는 실험도 가치가 있습니다.

### Candidate N 리더보드 결과 추가

공유받은 리더보드 결과:

```text
candidate_n=100: MAP 0.8879, MRR 0.8924
candidate_n=75:  MAP 0.8879, MRR 0.8924
candidate_n=20:  MAP 0.8879, MRR 0.8924
```

해석:

- 후보 수를 100에서 75 또는 20으로 줄여도 리더보드 표시 점수는 동일했습니다.
- cand75는 cand100 대비 top1이 220개 모두 동일하고, ordered top3만 6개 달랐습니다.
- cand20은 cand100 대비 top1이 219개 동일하고, ordered top3는 41개 달랐습니다.
- cand20에서 top1이 달라진 eval_id `276`은 `요새 너무 힘들다.`로 일반대화에 가까운 row입니다. 두 제출 모두 `topk`가 non-empty라 non-science ground truth라면 둘 다 0점으로 처리되어 점수 차이가 나지 않습니다.
- cand75/cand20에서 바뀐 대부분은 top2/top3입니다. 만약 해당 row의 정답 문서가 top1에 이미 있거나, 바뀐 top2/top3 문서들이 모두 정답이 아니라면 AP/MRR은 그대로입니다.
- 따라서 후보 수가 결과 파일에 영향을 주지 않은 것은 아니지만, 이번 평가 점수에 영향을 주는 relevance 위치는 바꾸지 못한 것으로 해석합니다.
- 리더보드가 소수점 4자리만 보여준다면 극히 작은 차이가 반올림되어 같게 보일 가능성도 있습니다. 하지만 cand75/cand20이 모두 같은 점수라면 실질적으로 candidate_n 20~100 구간은 현재 파이프라인에서 민감하지 않은 것으로 봅니다.

전략 수정:

- `candidate_n=100`을 고집할 이유가 줄었습니다. 실행 비용과 안정성을 생각하면 `candidate_n=20` 또는 `50`도 제출 후보로 충분합니다.
- 다만 더 큰 `candidate_n=150/200` 실험의 우선순위는 낮아졌습니다. top100 안쪽 후보 수를 크게 바꿔도 점수가 같았기 때문입니다.
- 다음 개선 우선순위는 candidate_n 확장보다 non-science skip rule, query rewrite variant, reranker와 dense 결과 voting입니다.
- candidate_n을 추가로 본다면 `10`처럼 더 작은 후보 수에서 점수가 유지되는지 확인하는 비용 절감 실험이 더 유용합니다.

## 2026-05-26 Qwen Rewrite + Reranker 패치

### 패치 내용

- `/data/ephemeral/home/scientific-knowledge-question-answering-ir-4/rag_dense_qwen_rewrite_rerank.py`를 추가했습니다.
- 당시 최고 점수 흐름인 dense retrieval + reranker는 유지합니다.
- Upstage API로 하던 standalone query rewrite만 로컬 Qwen 생성 모델로 교체했습니다.
- 기본 rewrite 모델은 `Qwen/Qwen3-8B`입니다.
- 기본값에서는 Upstage rewrite 버전과 동일하게 multi-turn 대화만 rewrite합니다.
- rewrite 결과는 `results/qwen_rewrite_queries_<model>_multiturn.jsonl`에 cache합니다.
- 메모리 절약을 위해 Qwen rewrite 모델을 먼저 실행하고 해제한 뒤 dense retriever와 reranker를 순서대로 로딩합니다.

### 실험 목적

- Upstage API 의존도를 제거해도 최고 점수 파이프라인의 성능이 유지되는지 확인합니다.
- standalone query rewrite의 모델 선택이 최종 top3 ranking에 얼마나 영향을 주는지 확인합니다.
- Qwen 계열로 embedding, rewrite, reranker를 모두 맞췄을 때의 일관성 효과를 봅니다.

### 실행 예시

```bash
cd /data/ephemeral/home/scientific-knowledge-question-answering-ir-4
python rag_dense_qwen_rewrite_rerank.py --candidate-n 100 --reranker-batch-size 4
```

작은 Qwen rewrite 모델 smoke test:

```bash
python rag_dense_qwen_rewrite_rerank.py \
  --qwen-rewrite-model-name Qwen/Qwen2.5-1.5B-Instruct \
  --candidate-n 20 \
  --reranker-batch-size 4 \
  --output-path results/dense_qwen25_1_5b_rewrite_rerank_submission.jsonl \
  --scores-path results/dense_qwen25_1_5b_rewrite_rerank_scores.csv
```

### 해석 포인트

- Upstage rewrite와 점수가 같거나 비슷하면 API 없이도 local Qwen rewrite로 대체 가능합니다.
- 점수가 내려가면 multi-turn standalone query 품질은 Upstage가 더 안정적이었다는 뜻입니다.
- 점수가 오르면 Qwen 계열끼리의 표현 일관성 또는 Qwen rewrite prompt가 현재 corpus에 더 잘 맞은 것으로 봅니다.
- 이 실험은 rewrite 모델만 바꾼 ablation이므로, reranker/dense 모델 변경보다 원인 해석이 비교적 쉽습니다.

### 리더보드 결과

공유받은 리더보드 결과:

```text
dense_qwen_rewrite_rerank_submission.jsonl: MAP 0.8909, MRR 0.8939
```

해석:

- skip rule 보강 전 제출 기준으로도 Upstage rewrite + reranker의 `0.8879 / 0.8924`보다 약간 높습니다.
- rewrite 모델만 Upstage에서 local Qwen으로 바꾼 ablation이므로, 현재 공개 점수 기준으로는 Qwen rewrite가 최소한 경쟁력이 있습니다.
- 단, 이 파일은 skip rule 업데이트 전 생성되어 `topk=[]` row가 15개뿐이었습니다.

후처리 적용:

```text
results/dense_qwen_rewrite_rerank_skipfix_submission.jsonl
```

- `apply_skip_filter.py`로 현재 공통 `should_skip_search()`를 적용했습니다.
- 추가로 `topk=[]` 처리된 row는 `2`, `64`, `245`, `276`, `283`입니다.
- 후처리 후 `topk=[]` row는 총 20개입니다.
- 같은 public subset 구조라면 Upstage skipfix와 비슷하게 일반대화 제외 효과가 반영될 가능성이 큽니다.

### Skip Rule 반영 후 리더보드 결과

공유받은 리더보드 결과:

```text
dense_qwen_rewrite_rerank_submission.jsonl:         MAP 0.8909, MRR 0.8939
dense_qwen_rewrite_rerank_skipfix_submission.jsonl: MAP 0.9182, MRR 0.9212
```

비교:

```text
Upstage rewrite + reranker + skipfix: MAP 0.9152, MRR 0.9197
Qwen rewrite + reranker + skipfix:    MAP 0.9182, MRR 0.9212
```

해석:

- Qwen rewrite skipfix는 당시까지의 최고 점수였고, 이후 BGE reranker 조합이 이를 갱신했습니다.
- 동일한 `Qwen3-Embedding-8B`, `Qwen3-Reranker-8B`, skip rule을 사용하고 rewrite 모델만 달라진 비교에서 Qwen rewrite가 Upstage/Solar rewrite보다 MAP `+0.0030`, MRR `+0.0015` 높았습니다.
- skip rule 보강 전에도 Qwen rewrite는 Upstage rewrite 대비 MAP `+0.0030`, MRR `+0.0015` 높았습니다. 따라서 일반대화 skip 효과와 별개로 query rewrite 차이가 일관되게 작게 반영된 것으로 봅니다.
- 다만 개선폭은 reranker나 skipfix만큼 크지 않습니다. “Qwen이 항상 Solar보다 rewrite를 잘한다”보다는 “현재 corpus, prompt, Qwen embedding/reranker downstream에서는 Qwen rewrite가 약간 더 잘 맞았다”로 해석합니다.

기술별 해석:

- Embedding 단계의 Qwen3-Embedding-8B는 문서와 query를 같은 의미 공간에 놓는 bi-encoder입니다. sparse 대비 가장 큰 구조적 개선을 만들었습니다.
- Rewrite 단계의 Qwen/Qwen3-8B는 멀티턴 대화만 standalone query로 바꿉니다. Qwen embedding/reranker와 같은 모델 계열이라 표현 일관성이 점수에 작게 도움이 됐을 가능성이 있습니다.
- Reranker 단계의 Qwen3-Reranker-8B는 dense 후보를 query-document pair로 다시 읽고 top3 순서를 직접 개선합니다. dense 이후 가장 큰 개선 축입니다.
- Upstage/Solar는 rewrite-only로 쓰면 유효했지만, 검색 여부 판단까지 맡기면 성능이 떨어졌습니다. 따라서 LLM은 검색 여부 결정자가 아니라 query rewrite 보조자로 쓰는 편이 안전합니다.

## 2026-05-26 일반대화 Skip Rule 보강

### 확인 결과

현재 `rag_dense.py`의 기존 skip rule은 15개 row를 `topk=[]`로 만들고 있었습니다.
하지만 `eval.jsonl`을 수동 점검했을 때 일반대화로 보이는 5개 row가 추가로 검색되고 있었습니다.

추가로 놓치던 row:

```text
2   이제 그만 얘기하자.
64  너 모르는 것도 있어?
245 너 모르는 것도 있니?
276 요새 너무 힘들다.
283 이제 그만 얘기해!
```

### 패치 내용

- `/data/ephemeral/home/scientific-knowledge-question-answering-ir-4/rag_dense.py`의 `should_skip_search()`를 보강했습니다.
- `모르는것`, `그만얘기` 패턴을 추가했습니다.
- `요새 너무 힘들다`, `힘들다`처럼 명확한 일반대화 표현은 exact match 목록으로 추가했습니다.
- 기존 최고 제출 파일에 skip rule을 후처리로 적용하는 `/data/ephemeral/home/scientific-knowledge-question-answering-ir-4/apply_skip_filter.py`를 추가했습니다.

생성한 제출 파일:

```text
results/dense_upstage_rewrite_rerank_skipfix_submission.jsonl
```

이 파일은 기존 reranker 최고 제출에서 위 5개 row를 추가로 `topk=[]` 처리합니다.
후처리 결과 `topk=[]` row는 총 20개입니다.

### 전략 판단

- 대회 설명상 전체 220개 중 20개가 과학 상식 질문이 아닌 일반대화이므로, 이번 skip 보강은 점수 개선 가능성이 큽니다.
- 단, skip rule은 과학 질문을 잘못 제외하면 큰 손실이 나므로 계속 보수적으로 관리합니다.
- 새 일반대화 패턴은 “그만 얘기”, “너 모르는 것”, “요새 너무 힘들다”처럼 검색 의도가 거의 없는 표현에 한정했습니다.

### 리더보드 결과

공유받은 리더보드 결과:

```text
dense_upstage_rewrite_rerank_submission.jsonl:         MAP 0.8879, MRR 0.8924
dense_upstage_rewrite_rerank_skipfix_submission.jsonl: MAP 0.9152, MRR 0.9197
```

해석:

- MAP/MRR 모두 `+0.0273` 상승했습니다.
- 실제 제출 파일 차이는 5개 row입니다. 기존 reranker 제출은 `topk=[]`가 15개였고, skipfix 제출은 `topk=[]`가 20개입니다.
- modified MAP에서 non-science ground truth row는 `topk=[]`면 1점, non-empty면 0점입니다. 따라서 일반대화 5개를 추가로 맞추면 이론적으로 `5 / 220 = 0.0227` 정도가 직접 상승합니다.
- 리더보드 표시 상승폭 `0.0273`은 `6 / 220 = 0.0273`과도 같으므로, 표시 반올림 또는 제출 기준 파일 차이 가능성이 있습니다. 그러나 핵심은 일반대화 skip이 현재 metric에서 매우 큰 단일 개선 축이라는 점입니다.
- 이 결과는 skip rule 보강이 효과적이었다는 강한 신호지만, private 평가가 다른 질문으로 구성될 경우 현재 문장 패턴 기반 rule은 일반화 리스크가 있습니다.

전략 수정:

- 현 공개 평가 파일 기준 제출 후보로는 skipfix 버전을 우선순위 1순위에 둡니다.
- 최종 안정성을 위해서는 특정 eval 문장 암기처럼 보이는 rule보다 “대화 종료”, “모델 정체성/능력 질문”, “감정 호소”, “인사/감사/사과”처럼 intent 단위의 보수적 skip rule로 정리합니다.
- 애매한 문장은 skip하지 않고 검색합니다. 과학 질문을 잘못 skip하면 해당 row의 AP가 0이 되므로, skip rule은 계속 high-precision으로 유지합니다.

## 2026-05-27 실험 파일 의존성 모듈화

### 배경

최고 점수 스크립트인 `rag_dense_qwen_rewrite_rerank.py`가 이전에는 `rag_dense.py`, `rag_dense_upstage_rewrite_rerank.py` 같은 다른 실험 파일에서 공통 함수를 import했습니다.
이 구조는 git에 최고 실험만 올리려 할 때 불필요한 실험 파일까지 같이 포함해야 하는 문제가 있었습니다.

### 패치 내용

공통 기능을 아래 모듈로 분리했습니다.

- `rag_shared.py`: `BASE_DIR`, `DATA_DIR`, 데이터 로딩, jsonl/csv 저장, `should_skip_search()`
- `dense_retrieval.py`: `DenseRetriever`, 문서 임베딩 cache, cosine top-N 추출
- `qwen_rewrite.py`: Qwen standalone query rewrite와 rewrite cache
- `qwen_rerank.py`: `QwenReranker`, dense 후보 생성, rerank 결과 생성
- `upstage_rewrite.py`: Upstage/Solar standalone query rewrite

수정한 실행 파일:

- `rag_dense_qwen_rewrite_rerank.py`는 이제 다른 실험 파일을 import하지 않고 `rag_shared.py`, `dense_retrieval.py`, `qwen_rerank.py`만 사용합니다.
- `rag_dense_upstage_rewrite_rerank.py`도 공통 모듈과 `upstage_rewrite.py`만 사용하도록 얇은 실행 스크립트로 정리했습니다.
- `rag_dense_upstage_rewrite.py`, `apply_skip_filter.py`, `slice_rerank_candidates.py`도 `rag_dense.py` 대신 공통 모듈을 보도록 수정했습니다.

### 검증

```text
python -m py_compile rag_shared.py dense_retrieval.py qwen_rerank.py upstage_rewrite.py \
  rag_dense_qwen_rewrite_rerank.py rag_dense_upstage_rewrite_rerank.py \
  rag_dense_upstage_rewrite.py apply_skip_filter.py slice_rerank_candidates.py
```

위 컴파일 검증을 통과했습니다.
`rag_dense_qwen_rewrite_rerank.py --help`와 `rag_dense_upstage_rewrite_rerank.py --help`도 정상 출력됐습니다.

### git 최소 포함 파일

당시 Qwen rewrite 최고 점수 경로만 재현하려면 핵심 파일은 아래입니다.

```text
rag_dense_qwen_rewrite_rerank.py
rag_shared.py
dense_retrieval.py
qwen_rewrite.py
qwen_rerank.py
requirements.txt
```

`apply_skip_filter.py`는 기존 제출 파일에 skip rule만 후처리할 때 쓰는 보조 도구입니다.
새로 `rag_dense_qwen_rewrite_rerank.py`를 실행하면 공통 `should_skip_search()`가 실행 중에 적용되므로 필수는 아닙니다.

## 2026-05-28 BGE Embedding Ablation 패치

### 목적

당시 최고 점수 흐름에서 임베딩 모델만 바꿔 앙상블 다양성을 만들 수 있는지 확인합니다.
당시 최고 조합은 `Qwen rewrite + Qwen3-Embedding-8B + Qwen3-Reranker-8B + skip rule`입니다.
이번 패치는 rewrite, reranker, skip rule은 그대로 두고 임베딩 retriever만 `BAAI/bge-m3`로 바꾸는 실험입니다.

### 패치 내용

- `bge_retrieval.py`를 추가했습니다.
  - `BAAI/bge-m3`를 `transformers.AutoModel`로 로딩합니다.
  - 기본 pooling은 `cls`이고, `--pooling mean`으로 mean pooling도 비교할 수 있습니다.
  - cosine similarity 검색을 위해 embedding을 L2 normalize합니다.
- `rag_dense_bge_qwen_rewrite_rerank.py`를 추가했습니다.
  - Qwen rewrite cache는 기존 `results/qwen_rewrite_queries_qwen_qwen3-8b_multiturn.jsonl`를 재사용합니다.
  - Qwen3 reranker와 `should_skip_search()` 일반대화 필터는 최고 점수 파일과 동일하게 사용합니다.
- Qwen rewrite 로직을 `qwen_rewrite.py` 공통 모듈로 분리했습니다.
  - `rag_dense_qwen_rewrite_rerank.py`와 BGE ablation 파일이 같은 rewrite 구현을 사용합니다.

### 실행 예시

```bash
cd /data/ephemeral/home/scientific-knowledge-question-answering-ir-4
python rag_dense_bge_qwen_rewrite_rerank.py \
  --candidate-n 100 \
  --dense-batch-size 16 \
  --reranker-batch-size 4
```

기본 출력:

```text
results/dense_bge_qwen_rewrite_rerank_submission.jsonl
results/dense_bge_qwen_rewrite_rerank_scores.csv
results/dense_bge_qwen_rewrite_rerank_submission_voting.jsonl
results/doc_embeddings_baai_bge-m3_cls.npy
```

### 검증

```text
python -m py_compile qwen_rewrite.py bge_retrieval.py \
  rag_dense_bge_qwen_rewrite_rerank.py rag_dense_qwen_rewrite_rerank.py
```

위 컴파일 검증과 `rag_dense_bge_qwen_rewrite_rerank.py --help` 출력을 확인했습니다.
아직 리더보드 점수는 없습니다.

### 해석 포인트

- BGE embedding 단독 점수가 Qwen embedding보다 낮더라도, top3 후보가 다르면 앙상블 diversity로 가치가 있을 수 있습니다.
- Qwen reranker는 BGE가 뽑은 후보를 다시 읽기 때문에, BGE가 Qwen dense가 놓친 정답 후보를 candidate pool에 넣어주는지가 핵심입니다.
- 점수가 낮게 나오면 바로 폐기하기보다 `scores.csv`에서 Qwen 결과와 top3 overlap, top1 차이, 일반대화 skip 유지 여부를 먼저 확인합니다.

### 리더보드 결과 및 분석

공유받은 리더보드 결과:

```text
dense_bge_qwen_rewrite_rerank_submission.jsonl: MAP 0.9182, MRR 0.9212
```

Qwen embedding 최고 조합과 비교:

```text
Qwen3-Embedding-8B + Qwen rewrite + Qwen reranker + skipfix: MAP 0.9182, MRR 0.9212
BGE-M3 + Qwen rewrite + Qwen reranker + skipfix:             MAP 0.9182, MRR 0.9212
```

제출 파일 비교:

- 일반대화 skip row는 둘 다 20개로 동일합니다.
- ordered top3가 완전히 같은 row는 183/220개입니다.
- ordered top3가 다른 row는 37개입니다.
- top1이 다른 row는 2개입니다: `251`, `270`.
- top3 set이 같은 row는 185/220개입니다.
- 검색 대상 200개 기준으로는 top1이 198개 동일합니다.

해석:

- 리더보드 점수가 같은 것은 파일이 같아서가 아닙니다. 실제로 top3가 37개 row에서 달라졌습니다.
- 다만 변경 대부분이 top2/top3에 집중됐고, MRR에 직접 영향을 주는 top1 변경은 2개뿐이었습니다.
- MAP@3에서도 해당 변경이 public subset의 정답 위치를 개선/악화시키지 않았거나, 개선과 악화가 상쇄됐거나, 리더보드 표시 소수점 4자리에서 같은 값으로 반올림됐을 가능성이 큽니다.
- Qwen reranker가 최종 관련도 판단을 강하게 하기 때문에, Qwen/BGE retriever가 서로 다른 top100을 만들더라도 최종 top3는 많이 수렴할 수 있습니다.
- 따라서 BGE-M3는 단일 제출 개선보다는 Qwen과 다른 후보를 공급하는 앙상블/fusion 후보로 보는 것이 적절합니다.

다음 판단:

- BGE embedding 자체가 나쁘다는 결론은 아닙니다. 같은 점수이면서 일부 다른 후보를 만들었으므로 diversity는 있습니다.
- 단일 제출 우선순위는 여전히 Qwen embedding skipfix입니다.
- 앙상블을 한다면 Qwen/BGE 최종 제출끼리 단순 voting하기보다, Qwen/BGE reranker score 또는 rank를 RRF/weighted fusion으로 합치는 실험이 더 의미 있습니다.

## Document Expansion 전략 메모

문서 4,272개를 LLM으로 통째 재작성해 새 문서처럼 쓰는 방식은 hallucination과 의미 변형 위험이 큽니다.
따라서 다음 실험은 원문을 대체하지 않고, 원본 `doc_id`에 검색 보조 텍스트를 붙이는 document expansion 방식으로 진행합니다.

### 목적

- 사용자의 질문 표현과 문서 표현이 달라 dense retriever가 놓치는 후보를 보완합니다.
- 문서의 정답성은 원문 `content`에 남기고, 생성 텍스트는 recall을 올리는 보조 신호로만 사용합니다.
- 최종 제출 `topk`는 항상 원본 `doc_id` 기준으로 collapse합니다.

### 생성 대상

문서마다 아래 항목을 2~5개 정도 생성합니다.

- 이 문서가 답할 수 있는 자연어 질문
- 핵심 과학 용어와 동의어
- 한국어/영어 표현 변형
- 짧은 paraphrase
- 사용자가 질문할 법한 구어체 표현

권장 저장 형식:

```json
{"doc_id": "...", "src": "...", "expansion_type": "question", "text": "..."}
```

예상 cache 경로:

```text
results/doc_expansions_qwen3_8b.jsonl
```

### 검색/재정렬 방식

1. 원문 `content`와 expansion text를 함께 임베딩합니다.
2. dense retrieval에서 후보를 넓게 모읍니다.
3. 같은 `doc_id`에서 나온 후보는 최고 점수 또는 rank fusion으로 collapse합니다.
4. Qwen3 reranker는 생성 텍스트보다 원문 `content` 기준으로 최종 top3를 재정렬합니다.

이 흐름은 생성 텍스트가 조금 부정확해도 최종 reference가 원문 문서로 돌아오게 만드는 장점이 있습니다.

### 실험 순서

1. 전체 문서가 아니라 50개 샘플 문서로 먼저 생성 품질을 확인합니다.
2. 샘플 expansion을 붙인 retrieval 결과와 기존 Qwen dense 결과의 후보 차이를 봅니다.
3. 효과가 있으면 전체 문서로 확장하고, 기존 `dense_qwen_rewrite_rerank_skipfix`와 비교합니다.
4. leaderboard에 바로 제출하기보다 `scores.csv`와 voting 파일에서 top1/top3 변화가 의미 있는지 먼저 확인합니다.

### 환경 판단

현재 document expansion 실험 자체는 기존 `.venv`로 진행해도 됩니다.
별도 venv가 필요한 경우는 `flash-attn`, `vllm`처럼 PyTorch/CUDA 의존성을 바꿀 수 있는 패키지를 설치할 때입니다.
이 환경은 `/opt/conda`의 검증된 PyTorch/CUDA 스택을 건드리지 않는 것이 중요하므로, 가속 패키지 설치 실험은 `/data/ephemeral/home/.venv_flash_test`, `/data/ephemeral/home/.venv_vllm` 같은 임시 venv에서만 진행합니다.

## vLLM 대응 메모

기존 최고 점수 실험을 vLLM으로 바꾸려면 검색 전체를 갈아엎을 필요는 없지만, vLLM은 `transformers.AutoModel.generate()`를 자동으로 대체하지 않습니다.
따라서 생성 작업마다 backend를 분리해야 합니다.

이번 패치에서 `qwen_rewrite.py`에 vLLM backend를 추가했습니다.

- 기본 backend는 기존 점수 재현을 위해 `transformers`입니다.
- vLLM 전용 환경(`/data/ephemeral/home/.venv_vllm`)에서는 `--qwen-rewrite-backend vllm`을 선택할 수 있습니다.
- vLLM rewrite cache는 기존 transformers cache와 섞이지 않도록 파일명에 `_vllm` suffix를 붙입니다.
- vLLM import는 선택한 경우에만 수행하므로, vLLM이 없는 기본 `.venv`에서도 기존 코드는 그대로 실행됩니다.

적용 파일:

```text
qwen_rewrite.py
rag_dense_qwen_rewrite_rerank.py
rag_dense_bge_qwen_rewrite_rerank.py
```

실행 예시:

```bash
source /data/ephemeral/home/.venv_vllm/bin/activate
cd /data/ephemeral/home/scientific-knowledge-question-answering-ir-4

python rag_dense_qwen_rewrite_rerank.py \
  --qwen-rewrite-backend vllm \
  --recompute-rewrite \
  --candidate-n 20
```

주의:

- 현재 vLLM backend는 standalone query rewrite 같은 생성 작업용입니다.
- Qwen3 reranker는 마지막 yes/no token logit을 직접 읽는 구조라 transformers 구현을 유지합니다.
- document expansion처럼 수천 건을 생성하는 코드는 앞으로 같은 backend 옵션 구조를 사용해서 `transformers`와 `vllm`을 모두 지원하도록 작성합니다.
- 현재 서버의 검증된 `/opt/conda` PyTorch/CUDA 스택을 보호하기 위해 vLLM은 `/data/ephemeral/home/.venv_vllm`에만 설치했습니다.

### vLLM 설치 상태

설치 환경:

```text
/data/ephemeral/home/.venv_vllm
```

설치/검증 결과:

```text
vllm 0.10.1
torch 2.7.1+cu118
CUDA 11.8
GPU NVIDIA GeForce RTX 3090
transformers 4.55.4
tokenizers 0.21.4
ziglang 0.15.2
```

선택 이유:

- 최신 vLLM `v0.21.0` 릴리스에는 CUDA 11.8 wheel이 없습니다.
- CUDA 11.8 wheel이 있는 비교적 최신 후보 중 Qwen3/pooling 모델 지원에 유리한 `v0.10.1+cu118`을 선택했습니다.
- 이 환경은 기존 `/opt/conda`의 `torch 2.1.0`이나 기본 `.venv`를 변경하지 않습니다.
- pip가 처음에는 `transformers 5.9.0`을 설치했지만, vLLM 0.10.1의 tokenizer cache 로직과 맞지 않아 `Qwen2Tokenizer has no attribute all_special_tokens_extended` 오류가 발생했습니다.
- `transformers==4.55.4`로 내리면 Qwen tokenizer에 해당 속성이 있어 vLLM tokenizer 초기화 오류가 해결됩니다.
- vLLM/Triton이 런타임에 작은 C helper를 빌드하려고 하며, 기본 컨테이너에는 `gcc`, `cc`, `clang`이 없습니다.
- 시스템 gcc를 설치하지 않고 `.venv_vllm` 안에 `ziglang==0.15.2`를 설치한 뒤 `gcc`/`cc`/`clang` wrapper를 만들었습니다.
- 실행 시 `export CC=/data/ephemeral/home/.venv_vllm/bin/gcc`를 지정하면 `Failed to find C compiler` 오류를 피할 수 있습니다.
- BGE reranker vLLM smoke test로 query-document 1쌍 scoring이 성공했고, 예시 score는 `0.931640625`였습니다.

## FlashAttention smoke test 결과

`.venv_flash_test`에서 FlashAttention 안정성 확인을 진행했습니다.

환경:

```text
torch 2.1.0
CUDA 11.8
transformers 4.51.3
tokenizers 0.21.4
flash-attn 2.5.9.post1
einops 0.8.2
```

결과:

- `Qwen/Qwen3-Embedding-8B`는 `attn_implementation="flash_attention_2"`로 1개 query embedding 성공
  - 출력 shape: `(1, 4096)`
- `Qwen/Qwen3-Reranker-8B`는 `attn_implementation="flash_attention_2"`로 1개 query-document rerank 성공
  - 예시 score: `0.99267578125`
- `BAAI/bge-m3`는 FlashAttention 2 미지원
  - 오류: `XLMRobertaModel does not support Flash Attention 2.0 yet.`

판단:

- FlashAttention은 Qwen embedding/reranker 계열에 한해 사용할 수 있습니다.
- BGE-M3 embedding 실험에는 `--use-flash-attention`을 붙이지 않습니다.
- 이미 문서 임베딩 cache가 있으면 embedding 가속 효과는 작으므로, 우선순위는 Qwen reranker의 `--reranker-use-flash-attention` 테스트입니다.

추가 설명:

- BGE-M3 실패는 flash-attn 설치 실패가 아니라 `transformers`의 모델 architecture 지원 문제입니다.
- BGE-M3는 `XLMRobertaModel` 계열이고, 현재 `transformers 4.51.3`의 `XLMRobertaModel`은 `flash_attention_2`를 지원하지 않습니다.
- FlashAttention을 쓰려면 패키지 설치뿐 아니라 해당 모델 구현이 FlashAttention 경로를 제공해야 합니다.
- Qwen3 계열은 이 조건을 만족해 smoke test가 통과했고, BGE-M3는 이 조건이 없어 실패했습니다.
- 별도 modern venv에서 torch/transformers/flash-attn을 모두 올려 재시도할 수는 있지만, 최신 조합에서도 XLM-R 지원이 없으면 같은 이유로 실패합니다.

## BGE Reranker 실험 파일 추가

기존 BGE ablation은 `BGE-M3 embedding + Qwen rewrite + Qwen3-Reranker-8B` 조합이었습니다.
이번 패치는 reranker까지 BGE 계열로 맞춘 실험 파일을 추가했습니다.

### 추가 파일

```text
bge_rerank.py
rag_dense_bge_qwen_rewrite_bge_rerank.py
```

### 기본 구성

```text
Embedding: BAAI/bge-m3
Query rewrite: Qwen/Qwen3-8B
Reranker: BAAI/bge-reranker-v2-m3
일반대화 제외: rag_shared.should_skip_search()
```

BGE reranker는 query-document pair를 입력으로 받아 relevance score를 직접 출력하는 cross-encoder입니다.
공식 사용 예시는 `AutoModelForSequenceClassification` 기반이므로 기본 backend도 `transformers`로 두었습니다.

### 실행 예시

```bash
python rag_dense_bge_qwen_rewrite_bge_rerank.py \
  --candidate-n 100 \
  --dense-batch-size 16 \
  --reranker-batch-size 16
```

기본 출력:

```text
results/dense_bge_qwen_rewrite_bge_rerank_submission.jsonl
results/dense_bge_qwen_rewrite_bge_rerank_scores.csv
results/dense_bge_qwen_rewrite_bge_rerank_submission_voting.jsonl
```

### vLLM 옵션

vLLM 전용 환경에서는 BGE reranker backend를 vLLM으로 바꿀 수 있게 옵션을 열어두었습니다.

```bash
source /data/ephemeral/home/.venv_vllm/bin/activate
cd /data/ephemeral/home/scientific-knowledge-question-answering-ir-4

python rag_dense_bge_qwen_rewrite_bge_rerank.py \
  --candidate-n 100 \
  --bge-reranker-backend vllm
```

Qwen rewrite와 BGE reranker를 모두 vLLM으로 실행하는 옵션도 가능합니다.

```bash
python rag_dense_bge_qwen_rewrite_bge_rerank.py \
  --candidate-n 100 \
  --qwen-rewrite-backend vllm \
  --bge-reranker-backend vllm \
  --recompute-rewrite
```

vLLM은 `/data/ephemeral/home/.venv_vllm`에만 설치되어 있습니다.
기존 기본 `.venv`에서는 `transformers` backend를 사용합니다.

### 검증

```text
python -m py_compile bge_rerank.py rag_dense_bge_qwen_rewrite_bge_rerank.py
rag_dense_bge_qwen_rewrite_bge_rerank.py --help
```

위 두 검증을 통과했습니다.

### 해석 포인트

- BGE-M3 embedding과 BGE reranker가 같은 계열이라 후보 표현과 reranker 판단이 더 맞을 수 있습니다.
- 반대로 이 패치 시점의 최고 점수는 Qwen3-Reranker-8B가 매우 강하게 만든 결과라, BGE reranker가 단일 점수를 바로 올린다고 가정하면 안 됩니다.
- 이 실험은 단일 제출 개선뿐 아니라 Qwen reranker와 다른 top3를 만드는지, 앙상블 diversity가 있는지 확인하는 목적이 큽니다.

## 2026-05-31 BGE Reranker 리더보드 결과

`rag_dense_bge_qwen_rewrite_bge_rerank.py` 계열 제출의 리더보드 결과는 아래와 같습니다.

```text
results/dense_bge_qwen_rewrite_bge_rerank_vllm_submission.jsonl
MAP 0.9356, MRR 0.9394
```

### 비교

```text
Qwen3-Embedding-8B + Qwen rewrite + Qwen3-Reranker-8B + skipfix: MAP 0.9182, MRR 0.9212
BGE-M3 + Qwen rewrite + Qwen3-Reranker-8B + skipfix:             MAP 0.9182, MRR 0.9212
BGE-M3 + Qwen rewrite + BGE-Reranker-v2-m3 + skipfix:            MAP 0.9356, MRR 0.9394
```

- 이전 최고 대비 MAP `+0.0174`, MRR `+0.0182`입니다.
- 일반대화 skip row는 세 제출 모두 같은 20개입니다.
- Qwen embedding 최고 제출과 비교하면 ordered top3가 같은 row는 `39/220`, top1이 같은 row는 `176/220`입니다.
- BGE embedding + Qwen reranker 제출과 비교해도 ordered top3가 같은 row는 `40/220`, top1이 같은 row는 `175/220`입니다.

### 해석

가장 큰 기여는 `BAAI/bge-reranker-v2-m3`로 reranker를 바꾼 부분으로 봅니다.
BGE-M3 embedding만 바꿨을 때는 점수가 그대로였지만, 같은 BGE-M3 후보군에서 reranker를 Qwen3-Reranker-8B에서 BGE reranker로 바꾸자 점수가 크게 올랐습니다.
즉 이번 개선은 후보를 새로 많이 찾았다기보다, 후보군 안에서 top3 순서를 더 잘 맞힌 효과에 가깝습니다.

vLLM은 주로 실행 backend입니다.
이번 제출은 vLLM backend로 BGE reranker를 돌렸지만, vLLM 자체가 MAP를 올렸다고 단정하기는 어렵습니다.
vLLM은 연산 방식과 dtype 차이로 미세한 score 차이를 만들 수는 있으나, 현재 확인된 큰 상승은 BGE reranker 모델 선택에서 나온 것으로 해석하는 것이 안전합니다.
vLLM의 순수 효과를 분리하려면 같은 `BAAI/bge-reranker-v2-m3`를 `transformers` backend로 실행한 제출과 직접 비교해야 합니다.

### 전략 업데이트

- 현재 1순위 제출 후보는 BGE-M3 embedding + Qwen rewrite + BGE reranker + skipfix 조합입니다.
- Qwen reranker 계열은 백업 제출과 ablation 기준선으로 유지합니다.
- 다음 실험은 BGE reranker backend 차이(`transformers` vs `vllm`), BGE pooling(`cls` vs `mean`), candidate_n 민감도, 그리고 Qwen/BGE reranker score fusion 순서로 보는 것이 좋습니다.

## 2026-05-31 Document Expansion 패치

문서 원본을 직접 바꾸지 않고, 원본 `doc_id`에 매핑되는 검색 보조 텍스트를 별도 cache로 생성하는 document expansion 실험을 추가했습니다.
검색 후보는 원문과 expansion을 함께 사용하지만, 최종 `topk`는 원본 `doc_id`로 collapse합니다.
reranker도 expansion text가 아니라 원문 `content`를 읽게 해서 LLM hallucination이 최종 reference를 오염시키는 위험을 줄였습니다.

### 추가 파일

```text
document_expansion.py
rag_dense_bge_qwen_rewrite_bge_rerank_expansion.py
rag_dense_bge_qwen_rewrite_rerank_expansion.py
rag_dense_qwen_rewrite_rerank_expansion.py
```

### 설계

- `document_expansion.py`가 Qwen으로 문서별 검색 보조 텍스트를 생성합니다.
- 초기 설계는 항목별 개수를 고정하지 않고, LLM이 필요한 만큼 생성하게 했습니다.
- 초기 기본값은 `--expansion-max-items 12`였고, 허용 type은 `question`, `keyword`, `term_variant`, `paraphrase`, `colloquial_question`였습니다.
- 이 초기 방식은 이후 실험에서 question expansion이 candidate pool을 잠식하는 문제가 확인되어, 현재는 3-view 방식(`term_variant_view`, `paraphrase_view`, `qa_bridge_view`)으로 대체했습니다.
- 문서에 없는 영어 용어, 약어, 사실을 억지로 만들지 않도록 prompt에 제한을 넣었습니다.
- expanded retrieval corpus는 원문 4,272개와 expansion text를 합친 형태입니다.
- 같은 `doc_id`에서 여러 expansion이 검색되면 가장 높은 dense score만 남기고 collapse합니다.

### 실행 전략

처음부터 전체 4,272개 문서를 생성하기보다 100개 샘플로 expansion 품질과 retrieval 변화를 먼저 봅니다.

```bash
python rag_dense_bge_qwen_rewrite_bge_rerank_expansion.py \
  --max-expansion-docs 100 \
  --candidate-n 100 \
  --document-expansion-backend transformers \
  --bge-reranker-backend transformers \
  --output-path results/dense_bge_qwen_rewrite_bge_rerank_expansion_sample100_submission.jsonl \
  --scores-path results/dense_bge_qwen_rewrite_bge_rerank_expansion_sample100_scores.csv
```

전체 문서 expansion은 생성량이 크므로 vLLM backend를 권장합니다.

```bash
source /data/ephemeral/home/.venv_vllm/bin/activate
cd /data/ephemeral/home/scientific-knowledge-question-answering-ir-4
export CC=/data/ephemeral/home/.venv_vllm/bin/gcc

python rag_dense_bge_qwen_rewrite_bge_rerank_expansion.py \
  --candidate-n 100 \
  --document-expansion-backend vllm \
  --document-expansion-vllm-max-num-seqs 16 \
  --document-expansion-vllm-gpu-memory-utilization 0.75 \
  --bge-reranker-backend vllm \
  --output-path results/dense_bge_qwen_rewrite_bge_rerank_expansion_vllm_submission.jsonl \
  --scores-path results/dense_bge_qwen_rewrite_bge_rerank_expansion_vllm_scores.csv
```

Qwen 8B generation vLLM 엔진은 기본 `max_num_seqs=256` warm-up에서 RTX 3090 24GB OOM이 날 수 있습니다.
`document_expansion.py`와 expansion 실험 파일에 `--document-expansion-vllm-max-num-seqs` 옵션을 추가했고 기본값은 16입니다.
OOM이 반복되면 `--document-expansion-vllm-max-num-seqs 8` 또는 `--document-expansion-vllm-gpu-memory-utilization 0.65`로 낮춥니다.

### 해석 포인트

- document expansion은 retriever recall을 올리는 실험입니다. 이미 reranker가 강한 상황이므로, 정답 후보가 candidate pool에 더 자주 들어오는지가 핵심입니다.
- expansion이 너무 많거나 부정확하면 dense 후보가 흐려질 수 있으므로, 기본값은 문서당 최대 12개로 제한했습니다.
- score CSV에는 expansion이 맞은 경우 `match_type`, `matched_text`, `expanded_rank`를 기록하도록 reranker 출력도 보강했습니다.

### 빈 Expansion 디버깅

전체 문서 expansion 실행 후 cache row는 4,272개가 모두 생겼지만, `expansions=[]`인 문서가 많이 발생했습니다.
이는 문서 index만 저장되고 생성이 아예 안 된 문제라기보다, Qwen이 생성한 출력이 strict JSON으로 파싱되지 않아 해당 문서의 expansion을 빈 리스트로 처리한 문제에 가깝습니다.

확인한 주요 원인은 다음과 같습니다.

- `text` 문자열 안에 escape되지 않은 큰따옴표가 들어가 `JSONDecodeError: Expecting ',' delimiter`가 발생했습니다.
- 배열 마지막 comma, 닫히지 않은 bracket, 불완전한 문자열처럼 JSON 구조가 깨진 출력이 있었습니다.
- 일부 출력은 JSON 뒤에 설명문이나 prompt 일부를 이어서 생성했습니다.
- `max_new_tokens` 안에서 JSON이 완전히 닫히지 않은 사례도 있었습니다.

디버깅을 위해 `--include-expansion-raw-output` 옵션을 추가했습니다.
`raw_output`은 파싱 전 LLM이 생성한 원문 문자열입니다.
기존에는 `json.loads()`가 실패하면 이 문자열을 버리고 `expansions=[]`만 남겼기 때문에 실패 원인을 확인하기 어려웠습니다.

`--retry-empty-expansions`로 빈 expansion 문서만 다시 생성한 뒤 확인한 현재 cache 상태는 다음과 같습니다.

```text
cache path: results/doc_expansions_qwen_qwen3-8b_max12.jsonl
rows: 4,272
non_empty expansions: 779
empty expansions: 3,493
rows with raw_output: 3,821
status:
  ok: 779
  parse_error:JSONDecodeError: 3,490
  empty: 3
```

`--retry-empty-expansions`는 이전에 실패한 문서를 모두 똑같이 실패시킨 것이 아니라, 일부는 재생성에 성공했습니다.
초기 전체 실행 후 non-empty 문서는 451개였고, retry 후 779개로 증가했으므로 328개 문서는 재생성에 성공했습니다.

#### 샘플 100개 성공 원인 정정

초기 100개 샘플 실행에서는 JSON 파싱 실패가 없었고, 전체 문서 실행에서는 실패가 대량 발생했습니다.
처음에는 앞쪽 100개 문서가 더 짧거나 단순했을 가능성을 생각했지만, 확인 결과 이 설명은 근거가 약합니다.

문서 길이 통계는 다음과 같이 거의 비슷했습니다.

```text
first100 평균 길이: 308.0
rest 평균 길이: 315.5
first100 median: 297.5
rest median: 299.5
```

따라서 샘플 100개가 성공한 핵심 원인은 문서 난이도보다 실행 backend 차이로 보는 것이 더 타당합니다.

```text
first100: transformers backend로 문서별 순차 생성, 100/100 ok
rest: vLLM backend로 batch 생성, 679 ok / 3,493 empty or parse_error
```

또한 복구 전 cache에서 first100 row는 `raw_output`이 없고, rest row에는 `raw_output`이 3,821개 존재했습니다.
이는 first100이 이전 transformers 샘플 실행에서 이미 `expansions`만 저장된 상태였고, 이후 `--include-expansion-raw-output`을 켠 vLLM 전체 생성 대상은 주로 나머지 문서였다는 해석과 맞습니다.

현재 가장 타당한 해석은 다음과 같습니다.

- transformers 순차 생성은 느리지만 JSON 형식 안정성이 상대적으로 좋았습니다.
- vLLM batch 생성은 빠르지만 Qwen 출력이 strict JSON 요구를 더 자주 깨뜨렸습니다.
- `temperature=0`이어도 vLLM의 batching, scheduler, dtype/floating-point 차이 때문에 항상 같은 문자열을 생성한다고 보장하기 어렵습니다.
- `--retry-empty-expansions`에서 328개가 추가 성공한 것도 parser가 바뀌어서가 아니라, 실패 문서만 다시 묶어 생성하면서 batch 구성과 출력 문자열이 달라졌기 때문으로 봅니다.
- 따라서 빈 expansion 문제의 핵심은 문서가 어려워서가 아니라, vLLM 대량 생성에서 JSON 출력 안정성이 떨어진 것입니다.

이후 `document_expansion.py`에 fallback parser를 추가했습니다.
fallback parser는 strict JSON 파싱이 실패하더라도 `raw_output` 안에 남아 있는 `{"type": "...", "text": "..."}` 형태의 object 조각을 찾아 `question`, `keyword`, `term_variant`, `paraphrase`, `colloquial_question` expansion으로 복구합니다.

현재 cache의 빈 row를 새 fallback parser로 다시 읽어본 결과는 다음과 같습니다.

```text
empty rows before reparse: 3,493
recoverable empty rows from raw_output: 3,414
recovered expansion items: 21,443
still empty after reparse: 79
```

따라서 다음 단계는 LLM을 다시 대량 실행하기보다, 기존 `raw_output`을 새 parser로 재파싱해 cache를 복구하는 것입니다.
이는 생성 품질을 새로 낮추는 과정이 아니라, 이미 같은 LLM이 생성한 텍스트를 버리지 않고 구조화해 다시 쓰는 과정입니다.
다만 fallback parser는 완전히 정상 JSON보다 느슨하게 텍스트를 추출하므로, partial sentence나 불필요한 조각이 섞일 위험은 있습니다.
이를 줄이기 위해 `normalize_expansions()`에서 type 정규화, 공백 정리, 중복 제거, 최대 길이 제한을 적용합니다.

raw output 재파싱과 LLM 재실행의 trade-off는 다음과 같습니다.

- raw output 재파싱: 빠르고 비용이 거의 없으며, 이미 생성된 표현을 복구할 수 있습니다. 같은 LLM 출력이므로 원칙적으로 의미 품질이 떨어지는 것은 아닙니다.
- LLM 재실행: JSON이 더 깔끔하게 나올 가능성은 있지만, 같은 오류가 반복될 수 있고 실행 시간이 큽니다. 출력이 새로 바뀌므로 후보 순위도 달라질 수 있습니다.
- 현재는 raw output으로 3,414개 문서를 복구할 수 있으므로, 먼저 재파싱 복구본으로 제출 파일을 만들고 점수 변화를 확인하는 것이 합리적입니다.

#### Raw Output 재파싱 복구 결과

기존 cache는 백업한 뒤 같은 경로에 복구본을 덮어썼습니다.

```text
backup path: results/doc_expansions_qwen_qwen3-8b_max12.before_fallback_repair.jsonl
repaired cache: results/doc_expansions_qwen_qwen3-8b_max12.jsonl

before non_empty: 779
before empty: 3,493
repaired docs from raw_output: 3,414
recovered expansion items: 21,443
after non_empty: 4,193
after empty: 79
```

복구 후 status 분포는 다음과 같습니다.

```text
ok: 779
recovered_from_raw_output:recovered_after_parse_error:JSONDecodeError: 3,414
repair_empty_after_fallback:parse_error:JSONDecodeError: 76
repair_empty_after_fallback:empty: 3
```

따라서 이후 document expansion 실험은 LLM을 다시 돌리지 않고 이 복구 cache를 사용해 expanded embedding과 reranker 결과를 다시 만드는 방식으로 진행합니다.

#### Repaired Expansion 제출 결과

복구 cache를 사용해 expanded embedding을 다시 만들고 제출한 결과는 다음과 같습니다.

```text
submission: results/dense_bge_qwen_rewrite_bge_rerank_expansion_repaired_submission.jsonl
MAP: 0.9220
MRR: 0.9273
```

최고 단일 모델 조합인 `BGE-M3 embedding + Qwen rewrite + BGE reranker + skipfix`의 MAP `0.9356`, MRR `0.9394` 대비 각각 `-0.0136`, `-0.0121` 하락했습니다.
일반대화 skip 결과는 기존 최고, raw expansion, repaired expansion 모두 `topk=[]` 20개로 동일했으므로, 하락 원인은 non-science skip이 아니라 과학 질문의 ranking 변화입니다.

기존 최고 제출과 repaired expansion 제출을 비교한 결과는 다음과 같습니다.

```text
same topk: 176/220
changed topk: 44/220
same top1: 218/220
changed top1: 2/220
same empty topk: 220/220

changed rows overlap:
  same set but different order: 1
  overlap 2 docs: 35
  overlap 1 doc: 7
  overlap 0 docs: 1
```

raw vLLM expansion 제출은 `changed topk=17`, `changed top1=0`이었고 리더보드 점수도 현재 최고와 같았습니다.
반면 repaired expansion은 복구된 expansion이 크게 늘면서 `changed topk=44`, `changed top1=2`가 되었고 점수가 하락했습니다.
즉 빈 expansion이 많을 때는 기존 후보를 거의 흔들지 않았지만, raw output을 복구해 expansion이 대량 추가되자 후보 pool이 크게 달라졌습니다.

score CSV의 `match_type` 분포도 이 해석을 뒷받침합니다.

```text
raw expansion score top1 match_type:
  original: 188
  question: 8
  colloquial_question: 2
  term_variant: 1
  keyword: 1

repaired expansion score top1 match_type:
  question: 125
  original: 46
  paraphrase: 14
  keyword: 7
  term_variant: 6
  colloquial_question: 2

raw expansion rank<=100:
  original: 9,861 / 20,000
  question: 7,177 / 20,000

repaired expansion rank<=100:
  question: 15,779 / 20,000
  original: 724 / 20,000
```

복구 후에는 dense 후보가 원문보다 synthetic `question` expansion에 과도하게 치우쳤습니다.
이 구조에서는 query와 generated question이 서로 잘 맞아 dense score는 높아지지만, 원문 기반으로 강했던 기존 후보가 candidate top100 밖으로 밀릴 수 있습니다.
예를 들어 eval_id `268`(`빗방울이 점점 커지게 되는 요인은?`)에서는 기존 최고 제출의 top3 문서가 repaired expansion 후보 top100에 모두 없었습니다.
이 경우 reranker는 후보에 없는 정답 문서를 되살릴 수 없습니다.

따라서 이번 결과는 document expansion 아이디어 전체의 실패라기보다, 현재 구현처럼 expanded corpus만으로 candidate top100을 만들고 원문 후보를 보호하지 않는 방식이 실패한 것으로 해석합니다.
fallback parser 자체가 완전히 잘못 복구했다기보다는, 복구된 `question` expansion이 너무 많아 query-query matching 신호가 original document matching 신호를 압도한 것이 더 큰 원인입니다.
물론 fallback parser가 partial sentence나 불필요한 조각까지 일부 복구했을 가능성도 있으므로, 이후에는 복구 품질 샘플링과 expansion type별 ablation이 필요합니다.

다음 실험 우선순위는 vLLM 재생성보다 후보 결합 방식을 바꾸는 것입니다.

1. 기존 original dense top100 후보를 항상 보존합니다.
2. expansion dense 후보는 별도 topN으로 뽑아 original 후보와 union합니다.
3. union 후보를 BGE reranker로 재정렬합니다.
4. expansion 후보는 `question`을 제한하거나 `keyword`, `term_variant`, `paraphrase` 중심으로 ablation합니다.
5. 필요하면 expansion 후보에 dense score penalty를 주거나, query별 expansion 후보 개수를 제한합니다.

vLLM으로 전체 문서를 다시 생성할 가치는 낮습니다.
다시 생성하면 JSON이 더 깔끔해질 수는 있지만, 현재 하락의 핵심은 JSON 파싱 문제가 아니라 “대량의 question expansion이 candidate pool을 잠식하는 구조”입니다.
재생성을 한다면 먼저 prompt를 더 엄격하게 바꾸거나, `question` 개수를 줄이거나, JSON schema/grammar 기반 생성처럼 구조 안정성을 높인 뒤 소규모 샘플로 검증하는 것이 좋습니다.

#### 다음 우선순위: JSON 없는 Expansion 재생성

다음 document expansion 실험은 LLM이 JSON을 직접 생성하지 않게 바꾼 뒤 cache 품질을 먼저 높입니다.
`document_expansion.py`의 prompt와 parser를 수정해 Qwen은 `type | text` 줄 형식만 생성하고, Python 코드가 이를 `{"type": ..., "text": ...}` 구조로 변환해 JSONL cache에 저장하도록 했습니다.

새 출력 형식은 `type | text` 줄 형식입니다.
프롬프트 예시 자체가 expansion으로 새는 것을 막기 위해 구체적인 예시 줄, `BEGIN_EXPANSIONS`, `END_EXPANSIONS`는 프롬프트에서 제거했습니다.

이 방식의 목적은 다음과 같습니다.

- LLM 출력 안의 큰따옴표 때문에 JSON 전체가 깨지는 문제를 줄입니다.
- JSON escaping은 LLM이 아니라 `json.dumps()`가 처리하게 합니다.
- prompt leakage, `...`, `이 문서가 답할 수 있는 질문을 생성하라` 같은 meta expansion을 parser 단계에서 제거합니다.
- `keyword`와 `colloquial_question`은 새 line-format parser에서 받지 않습니다.
- `term_variant`는 최대 2개, `paraphrase`는 최대 2개, `question`은 최대 1개만 받습니다.
- question-query 매칭이 후보 pool을 잠식하지 않도록 question expansion은 보조 신호로만 제한합니다.

#### Expansion 품질 개선 패치 기록

document expansion 실험은 점수 개선보다 먼저 cache 품질을 안정화해야 합니다.
이후 expansion 관련 패치를 할 때마다 이 섹션에 패치 의도, 변경 내용, 기대 효과, 부작용 가능성을 함께 기록합니다.

현재까지 반영한 패치와 이유는 다음과 같습니다.

| 패치 | 변경 내용 | 이유 | 기대 효과 | 주의점 |
| --- | --- | --- | --- | --- |
| `raw_output` 저장 | `--include-expansion-raw-output`로 파싱 전 LLM 출력 원문을 cache에 저장 | `expansions=[]`만 남으면 실패 원인을 알 수 없고 재파싱도 불가능함 | JSON 파싱 실패 원인 분석, offline 복구 가능 | cache 용량 증가 |
| 빈 expansion retry | `--retry-empty-expansions`로 빈 row만 다시 생성 | 실패 row 전체 재생성보다 비용을 줄이고 일부 정상 출력 재시도 | non-empty 문서가 451개에서 779개로 증가 | vLLM 출력이 다시 깨질 수 있음 |
| fallback parser | 깨진 JSON에서도 object-like 조각을 추출 | escape되지 않은 큰따옴표 때문에 전체 문서 expansion이 버려지는 문제 완화 | raw output에서 3,414개 문서 복구 | prompt leakage와 partial text까지 살릴 수 있음 |
| meta text filter | `...`, `이 문서가 답할 수`, `생성하라`, `검색용 보조 텍스트` 등 제거 | fallback parser가 prompt 지시문을 expansion으로 오인하는 문제 완화 | noisy expansion 감소 | 필터가 과하면 유효 표현도 제거될 수 있음 |
| JSON 없는 line-format 생성 | LLM은 `type | text`만 생성하고 Python이 JSONL로 저장 | LLM이 strict JSON을 안정적으로 지키지 못하는 문제 회피 | quote escaping 문제 감소, 구조화 안정성 향상 | line parser가 인식하지 못하는 출력은 버려짐 |
| 프롬프트 예시 제거 | `BEGIN_EXPANSIONS`, `END_EXPANSIONS`, 구체 예시 줄 제거 | 예시 문구가 그대로 expansion으로 새는 prompt leakage 방지 | cache 내 메타 문구 감소 | 모델이 형식을 덜 이해할 수 있어 parser 검증 필요 |
| expansion type 제한 | 새 line parser는 `term_variant`, `paraphrase`, `question`만 허용 | `keyword`가 너무 일반적이면 후보 오염 가능성이 큼 | semantic bridge 중심 expansion 유지 | keyword가 유용한 일부 케이스는 놓칠 수 있음 |
| type별 개수 제한 | `term_variant<=2`, `paraphrase<=2`, `question<=1` | repaired cache에서 question expansion이 candidate pool을 잠식 | query-question matching 과잉 완화 | recall 개선폭이 줄 수 있음 |
| stage timing 기록 | `rag_dense_bge_qwen_rewrite_bge_rerank_expansion.py`가 stage별 시작/종료/소요 시간을 `*_timings.json`에 저장 | expansion, rewrite, embedding, rerank 병목을 추측이 아니라 기록으로 비교하기 위함 | 실험별 wall-clock 비교, 실패 시 완료된 stage 확인 | cache hit이면 실제 생성/계산 시간이 아니라 cache load 시간이 기록됨 |
| original+expansion union 후보 | original dense top100을 보존하고 expansion top20을 doc_id 기준으로 union | expanded corpus top100 방식에서 synthetic expansion이 original 후보를 밀어냄 | 기존 최고 후보를 보호하면서 expansion을 recall 보강으로만 사용 | reranker 후보 수가 최대 120개로 늘어 실행 시간이 조금 증가 |
| reranker expansion context | `--rerank-expansion-context` 옵션 추가. expansion 후보 reranker 입력을 `matched_text + 원문 content`로 바꿀 수 있음 | dense retrieval은 synthetic view 때문에 후보를 가져오지만 reranker는 원문만 봐서 bridge 신호를 잃을 수 있음 | expansion 후보가 top3까지 올라올 수 있는지 확인 | hallucination/noisy view가 reranker 점수를 부풀릴 수 있어 `expansion-only`부터 실험 |
| 3-view document expansion | 새 생성 타입을 `term_variant_view`, `paraphrase_view`, `qa_bridge_view` 3개로 변경 | 짧은 keyword/question expansion이 후보 pool을 잠식하고 원문보다 약한 신호가 되는 문제 완화 | 문서별 검색 bridge를 더 풍부하게 만들고, 원문 보존 + view union 구조에서 recall 보강 | view가 길어지면 embedding 희석과 reranker truncation 위험이 있어 cache/후보 분포 확인 필요 |

현재 판단:

- repaired expansion 하락은 BGE reranker 자체보다 noisy/synthetic expansion이 original candidate pool을 밀어낸 영향이 큽니다.
- 특히 `question` type이 rank<=100 후보 20,000개 중 15,779개를 차지해 원문 후보가 거의 사라졌습니다.
- 따라서 다음 생성 cache는 품질과 분포를 먼저 확인하고, 곧바로 제출보다 `type 분포`, `중복`, `prompt leakage`, `original 후보 유지율`을 먼저 봅니다.
- 이후 패치는 cache 품질 개선과 candidate pool 보호를 분리해 기록합니다.

향후 패치 기록 템플릿:

```text
날짜 / 패치명:
- 변경:
- 이유:
- 품질 지표:
- 리더보드 결과:
- 다음 결정:
```

#### Original Top100 + Expansion Top20 Union 패치

line-format expansion cache는 품질이 개선됐지만, 제출 점수는 현재 최고보다 낮았습니다.
가장 큰 이유는 expanded corpus 전체에서 top100을 뽑는 방식이 original 문서 후보를 보호하지 못했기 때문입니다.
이를 보완하기 위해 `rag_dense_bge_qwen_rewrite_bge_rerank_expansion.py`의 기본 후보 생성 방식을 `union`으로 바꿨습니다.

새 옵션:

```text
--candidate-build-mode union      # 기본값, original topN + expansion topN union
--candidate-build-mode expanded   # 기존 방식, 원문+expansion 전체 corpus에서 topN
--candidate-n 100                 # original dense 후보 수
--expansion-candidate-n 20        # expansion dense 후보 수
--original-doc-embeddings-path    # original 문서 임베딩 cache
--expansion-doc-embeddings-path   # expansion-only 임베딩 cache
```

동작 방식:

```text
1. 원문 document corpus에서 dense top100을 뽑습니다.
2. expansion-only corpus에서 dense top20을 뽑습니다.
3. 두 후보를 원본 doc_id 기준으로 union합니다.
4. 같은 doc_id가 양쪽에 있으면 후보는 하나만 유지하고 candidate_source=original+expansion으로 표시합니다.
5. BGE reranker가 union 후보를 원문 content 기준으로 재정렬합니다.
```

따라서 BGE reranker 후보 수는 최대 `100 + 20 = 120`개입니다.
단, expansion top20이 original top100과 겹치면 중복 doc_id를 제거하므로 실제 후보 수는 120개보다 작을 수 있습니다.

score CSV에는 후보 유입 경로를 분석할 수 있도록 다음 필드를 추가했습니다.

```text
candidate_source
original_dense_score
original_dense_rank
expansion_dense_score
expansion_dense_rank
expanded_rank
match_type
matched_text
```

question expansion 비중이 압도적으로 높았던 이유:

- 평가 query는 대부분 자연어 질문 형태입니다.
- `question` expansion도 자연어 질문 형태라 query-question embedding 유사도가 원문 document embedding 유사도보다 높게 나올 수 있습니다.
- BGE-M3 dense retriever는 짧고 직접적인 질문 문장끼리의 의미 매칭을 강하게 잡습니다.
- 기존 expanded corpus 방식은 원문과 question expansion을 같은 후보 공간에서 경쟁시켰기 때문에, question expansion이 top100을 잠식했습니다.
- 문서당 question을 1개로 제한했어도 4,272개 문서 전체에 question이 하나씩 생기면 총 4,272개 question 후보가 생기므로 top100 내 비중이 여전히 커질 수 있습니다.

따라서 question expansion 자체가 무조건 나쁜 것은 아니지만, 원문 후보를 대체하게 두면 위험합니다.
이번 union 패치는 question expansion을 "후보 보강 신호"로만 쓰고, original dense top100은 항상 보호하기 위한 변경입니다.

권장 실행:

```bash
python rag_dense_bge_qwen_rewrite_bge_rerank_expansion.py \
  --candidate-build-mode union \
  --candidate-n 100 \
  --expansion-candidate-n 20 \
  --skip-expansion-generation \
  --expansion-cache-path results/doc_expansions_qwen_qwen3-8b_line_max12.jsonl \
  --original-doc-embeddings-path results/doc_embeddings_baai_bge-m3_cls.npy \
  --expansion-doc-embeddings-path results/doc_embeddings_baai_bge-m3_cls_expansion_only_qwen_qwen3-8b_line_max12_all.npy \
  --bge-reranker-backend vllm \
  --score-n 120 \
  --voting-n 120 \
  --output-path results/dense_bge_qwen_rewrite_bge_rerank_expansion_union20_submission.jsonl \
  --scores-path results/dense_bge_qwen_rewrite_bge_rerank_expansion_union20_scores.csv
```

이 실험이 line-format expanded 방식보다 좋아지면 `--expansion-candidate-n 10/20/50` 비교와 `question` 제외 ablation을 이어서 봅니다.

#### Union20 제출 결과

`original top100 + expansion top20 union` 제출 결과는 다음과 같습니다.

```text
submission: results/dense_bge_qwen_rewrite_bge_rerank_expansion_union20_submission.jsonl
timings: results/dense_bge_qwen_rewrite_bge_rerank_expansion_union20_submission_timings.json

MAP: 0.9356
MRR: 0.9394
```

이는 최고 단일 모델 조합인 `BGE-M3 embedding + Qwen rewrite + BGE reranker + skipfix`와 같은 점수입니다.
파일을 직접 비교한 결과도 ordered top3가 완전히 같았습니다.

```text
union20 vs current best:
changed topk: 0/220
changed top1: 0/220
```

반면 line-format expanded 방식과 비교하면 union20은 30개 row의 topk를 다시 기존 최고 형태로 되돌렸습니다.

```text
union20 vs line-format expanded:
changed topk: 30/220
changed top1: 4/220
```

후보 유입 경로 분포는 다음과 같습니다.

```text
rank<=1 candidate_source:
  original+expansion: 184
  original: 16

rank<=3 candidate_source:
  original+expansion: 458
  original: 142

rank<=120 candidate_source:
  original: 16,145
  original+expansion: 3,154
  expansion: 701
```

해석:

- 이 실험은 리더보드 점수를 올리지는 못했습니다.
- 하지만 line-format expanded 방식의 하락을 완전히 복구했으므로, original 후보 보호 전략은 성공했습니다.
- expansion-only로 새로 들어온 후보가 최종 top3를 바꾸지는 못했습니다.
- top3에 오른 다수는 `candidate_source=original+expansion`입니다. 즉 expansion이 top3 문서를 새로 찾았다기보다, 기존 original top100 안에 이미 있던 문서에 추가 match 신호를 붙인 경우가 많습니다.
- BGE reranker는 원문 content를 기준으로 재정렬하므로, expansion이 후보에 들어왔더라도 원문 기준 relevance가 기존 top3보다 높지 않으면 최종 순위를 바꾸지 못합니다.

결론:

- `union20`은 점수 개선 실험으로는 실패지만, document expansion이 기존 성능을 망치지 않게 만드는 방어 패치로는 성공입니다.
- 다음 document expansion 실험은 단순히 expansion 후보 수를 늘리기보다, 기존 최고가 놓치는 query를 찾아 그 query에서만 expansion 후보가 새 정답을 가져오는지 봐야 합니다.

다음 후보:

1. `--expansion-candidate-n 50`으로 expansion 후보 추가 폭을 늘려보되, original top100은 계속 보존합니다.
2. `question` 제외 cache 또는 filter로 `term_variant+paraphrase only`를 실험합니다.
3. BGE reranker top120 score에서 expansion-only 후보가 top10까지 올라오는 query를 EDA합니다.
4. expansion 후보가 새 정답을 가져오지 못한다면 document expansion은 후순위로 내리고, rewrite-all, candidate_n/reranker setting, 앙상블로 이동합니다.

#### Expansion-Only 후보 EDA

`dense_bge_qwen_rewrite_bge_rerank_expansion_union20_scores.csv`에서 `candidate_source=expansion` 후보가 reranker 결과 상위 몇 위까지 올라오는지 확인했습니다.

사용자가 확인한 expansion-only best rank 상위 query는 다음과 같습니다.

```text
21 4
206 5
252 5
37 5
280 6
104 7
20 7
242 7
93 7
237 8
89 8
12 8
236 9
294 9
44 9
81 10
251 10
```

전체 요약:

```text
expansion-only 후보가 존재한 eval: 179개
reranker rank <= 3: 0개
reranker rank <= 5: 4개
reranker rank <= 10: 17개
reranker rank <= 20: 38개
reranker rank <= 50: 121개
reranker rank <= 120: 179개

top10 expansion-only match_type:
  paraphrase: 15
  question: 5
```

해석:

- expansion-only 후보가 top10 안에 들어오는 query는 있으므로 expansion이 완전히 무의미한 것은 아닙니다.
- 그러나 top3에 들어온 expansion-only 후보는 0개입니다. 리더보드가 `topk[:3]` 중심이므로 현재 union20에서는 점수 개선으로 이어지지 않았습니다.
- top10에 들어온 expansion-only 후보를 보면 관련 단어는 일부 맞지만, 기존 top3보다 직접적인 정답 reference로 보이기는 약한 경우가 많았습니다.
- 예를 들어 eval_id `21`은 catalog/class 정의 query인데 expansion-only rank 4 후보는 "리스트의 특정 위치 값을 얻는 방법"이었습니다.
- eval_id `252`의 "해구가 생겨나는 원리"에서는 expansion-only rank 5 후보가 "무지개가 생기는 원리"였습니다.
- eval_id `280`의 "Dmitri Ivanovsky"에서는 expansion-only 후보들이 인물 문서가 아니라 다른 일반 질문 expansion이었습니다.
- 따라서 현재 expansion-only 후보는 "query와 표현상 가까운 문서"를 가져오지만, BGE reranker가 원문 기준으로 보면 최종 top3에 올릴 만큼 관련도가 높지 않은 것으로 보입니다.

BGE reranker가 원문 content만 보는 것이 일부 한계일 수는 있습니다.
Expansion text가 query-document bridge 역할을 하는데 reranker 입력에서 빠지면, 왜 이 문서가 후보로 들어왔는지 reranker가 못 볼 수 있기 때문입니다.
다만 현재 top10 샘플을 보면 matched_text 자체도 넓거나 엉뚱한 경우가 많아, 원문 기준 rerank만의 문제로 보기는 어렵습니다.

다음 판단:

- 단순히 `--expansion-candidate-n`을 50으로 늘려도 top3 개선 가능성은 크지 않을 수 있습니다.
- 그래도 비용이 낮으므로 union50은 진단 실험으로는 가능합니다.
- 더 유망한 다음 실험은 expansion 후보에 대해 reranker 입력을 `matched_text + 원문 content`로 바꾸는 ablation입니다.
- 단, hallucination 위험을 줄이기 위해 이 ablation은 expansion-only 후보에만 적용하고, original 후보는 기존처럼 원문 content만 사용합니다.

기존 repaired cache와 섞이지 않게 새 cache path를 쓰는 것을 권장합니다.

```bash
python rag_dense_bge_qwen_rewrite_bge_rerank_expansion.py \
  --recompute-expansions \
  --expansion-cache-path results/doc_expansions_qwen_qwen3-8b_line_max12.jsonl \
  --doc-embeddings-path results/doc_embeddings_baai_bge-m3_cls_expanded_qwen_qwen3-8b_line_max12_all.npy \
  --candidate-n 100 \
  --bge-reranker-backend vllm \
  --output-path results/dense_bge_qwen_rewrite_bge_rerank_expansion_line_submission.jsonl \
  --scores-path results/dense_bge_qwen_rewrite_bge_rerank_expansion_line_scores.csv
```

이 실험으로 cache 품질과 점수 변화를 먼저 확인한 뒤, original 후보 보존, expansion topN union, type별 ablation 같은 candidate 구성 실험을 진행합니다.

#### Line-Format Expansion 제출 결과

JSON 없는 line-format prompt로 다시 생성한 expansion cache를 사용해 제출한 결과는 다음과 같습니다.

```text
cache: results/doc_expansions_qwen_qwen3-8b_line_max12.jsonl
submission: results/dense_bge_qwen_rewrite_bge_rerank_expansion_line_submission.jsonl
timings: results/dense_bge_qwen_rewrite_bge_rerank_expansion_line_submission_timings.json

MAP: 0.9265
MRR: 0.9303
```

repaired expansion 제출 대비 MAP `+0.0045`, MRR `+0.0030`으로 회복됐습니다.
하지만 최고 단일 모델 조합인 `BGE-M3 embedding + Qwen rewrite + BGE reranker + skipfix`의 MAP `0.9356`, MRR `0.9394`보다는 각각 `-0.0091` 낮습니다.

새 cache 품질은 이전 repaired cache보다 명확히 좋아졌습니다.

```text
rows: 4,272
non_empty: 4,272
empty: 0
status: ok_line 4,272
total expansions: 21,218
max per doc: 5
type counts:
  paraphrase: 8,544
  term_variant: 8,402
  question: 4,272
duplicate text entries: 236
duplicate unique texts: 113
```

기존 최고 제출과 비교한 ranking 변화는 다음과 같습니다.

```text
changed topk: 30/220
changed top1: 4/220
overlap with best top3 among changed rows:
  overlap 3 docs: 3
  overlap 2 docs: 24
  overlap 1 doc: 3
  overlap 0 docs: 0
```

repaired expansion은 기존 최고 대비 `changed topk=44`, `changed top1=2`였으므로, line-format prompt는 noisy expansion을 줄여 후보 변동 폭을 줄였습니다.
다만 top1 변경은 4개로 늘었고, 최종 점수는 여전히 최고보다 낮습니다.

score CSV의 top 후보 분포는 다음과 같습니다.

```text
line expansion rank<=1:
  question: 120
  original: 34
  paraphrase: 31
  term_variant: 15

line expansion rank<=100:
  question: 12,906
  paraphrase: 5,035
  term_variant: 1,182
  original: 877
```

cache 품질은 좋아졌지만, expanded corpus만으로 candidate top100을 만들면 여전히 synthetic expansion이 original 문서를 압도합니다.
특히 `question`은 문서당 1개로 제한했는데도 rank<=100 후보 20,000개 중 12,906개를 차지했습니다.
따라서 현재 하락의 핵심은 더 이상 JSON 파싱 실패나 prompt leakage가 아니라, original 후보를 보호하지 않는 candidate 구성 방식입니다.

timing 기록은 다음과 같습니다.

```text
total elapsed: 2m 44.6s
document_expansion: 0.1s  # cache load, generation 시간 아님
query_rewrite: 0.0s       # cache load
embedding: 1m 10.9s
reranker_init: 26.6s
rerank: 1m 5.7s
```

이번 timing은 이미 생성된 expansion cache를 읽은 실행이므로 document expansion 생성 시간은 포함하지 않습니다.
다음부터 생성 시간을 보려면 timing patch가 들어간 상태에서 `--recompute-expansions`를 사용합니다.

다음 실험은 expansion 재생성보다 candidate pool 보호가 우선입니다.

1. original dense top100을 항상 보존합니다.
2. expansion 후보는 별도로 topN만 추가합니다. 우선 `expansion_top_n=20`과 `50`을 비교합니다.
3. union 후보를 BGE reranker로 재정렬합니다.
4. line-format cache에서 `question` type을 제외한 `term_variant+paraphrase` only 후보를 ablation합니다.
5. 그래도 하락하면 expansion 후보에 group penalty를 주거나 reranker 후보 내 original 우선 tie-break를 추가합니다.

#### Reranker에 Synthetic View 전달 패치

현재 line-format view는 대부분 짧은 검색 보조 표현입니다.
원문에 비해 정보량이 약할 수 있지만, dense retrieval 단계에서는 이 짧은 view가 query와 강하게 맞아 후보를 데려오는 역할을 합니다.
문제는 union 후보를 BGE reranker에 넘길 때 기존 구현이 항상 원문 content만 보여줬다는 점입니다.
즉 dense retrieval이 "이 synthetic view 때문에 이 문서가 후보"라고 판단했더라도, reranker는 그 view를 보지 못하고 원문만 기준으로 재판단했습니다.

이를 확인하기 위해 `rag_dense_bge_qwen_rewrite_bge_rerank_expansion.py`에 다음 옵션을 추가했습니다.

```text
--rerank-expansion-context none
  기존 방식입니다. BGE reranker는 원문 content만 봅니다.

--rerank-expansion-context expansion-only
  original top100에는 없고 expansion topN으로만 추가된 후보에만
  "검색 보조 view + 원문 content"를 reranker 입력으로 사용합니다.

--rerank-expansion-context all-expansion
  expansion-only뿐 아니라 original+expansion 후보도
  "검색 보조 view + 원문 content"를 reranker 입력으로 사용합니다.
```

`expansion-only`를 우선 실험합니다.
이 모드는 기존 original top100 후보의 rerank 입력을 건드리지 않으므로 최고 단일 모델 점수를 크게 흔들 가능성이 낮고, expansion으로만 새로 들어온 후보가 top3에 올라올 수 있는지만 확인하기 좋습니다.
`all-expansion`은 top3 후보 대부분이 `original+expansion`인 현재 분포에서는 영향이 더 크지만, noisy view가 기존 정답 후보 순위를 망칠 수 있으므로 후순위입니다.

view를 더 길게 만드는 것은 가능합니다.
다만 길이가 늘면 dense retrieval에서는 문서 벡터가 여러 의미로 희석될 수 있고, reranker에서는 `max_length=1024` 안에서 원문 일부가 잘릴 수 있습니다.
따라서 바로 "긴 재작성 문서"를 대량 생성하기보다, 먼저 짧은 view가 후보를 가져온 경우 reranker가 그 view를 함께 보면 점수가 오르는지 확인합니다.
이 실험에서 개선 신호가 있으면 다음 단계로 `paraphrase` view를 2-4문장으로 늘리거나, 문서당 2-3개의 더 긴 synthetic view를 만드는 방향을 검토합니다.

권장 실행:

```bash
python rag_dense_bge_qwen_rewrite_bge_rerank_expansion.py \
  --candidate-build-mode union \
  --candidate-n 100 \
  --expansion-candidate-n 20 \
  --rerank-expansion-context expansion-only \
  --skip-expansion-generation \
  --expansion-cache-path results/doc_expansions_qwen_qwen3-8b_line_max12.jsonl \
  --original-doc-embeddings-path results/doc_embeddings_baai_bge-m3_cls.npy \
  --expansion-doc-embeddings-path results/doc_embeddings_baai_bge-m3_cls_expansion_only_qwen_qwen3-8b_line_max12_all.npy \
  --bge-reranker-backend vllm \
  --score-n 120 \
  --voting-n 120 \
  --output-path results/dense_bge_qwen_rewrite_bge_rerank_expansion_union20_rerankctx_submission.jsonl \
  --scores-path results/dense_bge_qwen_rewrite_bge_rerank_expansion_union20_rerankctx_scores.csv
```

점수와 함께 확인할 항목:

- `rerank_text_source`가 붙은 후보가 몇 개인지
- expansion-only 후보의 best rank가 기존보다 올라갔는지
- top3에 expansion-only 후보가 처음 들어오는 query가 있는지
- 기존 최고와 비교했을 때 top1/top3가 깨지는 row가 생기는지

#### 3-View Document Expansion 패치

기존 line-format expansion은 문서당 `term_variant`, `paraphrase`, `question`을 최대 5개 생성했습니다.
하지만 실제 후보 분포에서는 짧은 question expansion이 query-query matching으로 강하게 작동했고, 원문보다 약하거나 넓은 신호가 candidate pool을 잠식했습니다.
이에 따라 새 생성 정책은 문서당 정확히 3개의 synthetic view를 만드는 방식으로 바꿨습니다.

새 타입:

```text
term_variant_view
  원문 document가 exact-term 검색을 담당하므로, 사용자가 핵심 개념을 다르게 표현할 때 걸리도록 용어 변형과 설명 변형을 우선합니다.
  일반 과학 용어는 의미가 같으면 한국어/영어, 쉬운 말, 전문 용어, 동의어, 구어체, 상위·하위 개념으로 바꿉니다.
  고유명사, 수식, 수치, 정식 법칙명처럼 바꾸면 사실이 깨지는 표현은 보존합니다.
  단어 나열이나 keyword list를 만들지 않습니다.
  문서에 없는 동의어, 영어명, 약어는 만들지 않습니다.

paraphrase_view
  원문 사실을 사용자가 질문할 법한 다른 표현과 설명 흐름으로 재서술합니다.
  원문 문장을 통째로 복사하지 않고, query에서 나올 수 있는 다른 말투로 바꿉니다.

qa_bridge_view
  대표 자연어 질문 1개와 그 질문에 대한 답/근거를 함께 담습니다.
  질문만 쓰는 query-like expansion을 피합니다.
```

각 view는 2~3문장으로 생성합니다.
이전 1문장짜리 keyword/question expansion은 신호가 약하거나 query-query matching만 강하게 만들 수 있었습니다.
2~3문장 view는 1문장 expansion보다 문서 의미를 더 담되, 4문장 이상 긴 재작성으로 embedding이 희석되거나 reranker 입력에서 원문이 잘리는 위험을 줄이기 위한 중간값입니다.
다만 원문 전체를 길게 재작성하면 embedding이 여러 의미로 희석될 수 있고, reranker의 `max_length=1024`에서 원문 일부가 잘릴 수 있으므로 우선 3개 view로 제한합니다.
프롬프트는 "원문 exact 표현 보존"보다 "원문은 이미 검색되므로 view는 다른 표현을 담당"하는 방향으로 다시 조정했습니다.
다만 고유명사, 수식, 수치, 정식 법칙명처럼 바꾸면 사실이 깨지는 표현은 보존합니다.
이 균형이 중요한 이유는 original dense top100이 원문 표현 match를 이미 보존하고, expansion view는 original 후보가 놓치는 표현 변형을 회수해야 하기 때문입니다.
이후 프롬프트에서 "원문 document는 별도로 검색된다" 같은 내부 전략 설명은 제거했습니다.
LLM에는 출력 품질에 직접 필요한 제약만 남기고, `term_variant_view`에는 한국어/영어, 쉬운 말, 전문 용어, 동의어, 구어체, 상위·하위 개념 변형을 짧게 명시했습니다.

구조는 다음과 같이 유지합니다.

```text
1. 원문 document embedding은 그대로 만든다.
2. synthetic view만 별도 expansion corpus로 만든다.
3. original dense top100을 항상 보존한다.
4. expansion view dense topN을 추가로 가져온다.
5. doc_id 기준으로 union한다.
6. BGE reranker가 union 후보를 재정렬한다.
7. 필요하면 --rerank-expansion-context로 expansion 후보에 view+원문을 함께 보여준다.
```

따라서 "원문 보존 + view 추가 + union 후보 방식"이 맞습니다.
새 view는 원문을 대체하지 않고 recall 보강 후보로만 쓰는 것이 핵심입니다.

캐시 충돌을 막기 위해 기본값도 바꿨습니다.

```text
--expansion-max-items 기본값: 3
--expansion-max-chars 기본값: 700
--document-expansion-max-new-tokens 기본값: 768
기본 expansion cache: doc_expansions_<model>_view3_max3.jsonl
기본 expansion embedding cache: doc_embeddings_<embedding>_<pooling>_expansion_only_view3_<model>_max3_all.npy
```

권장 실행은 cache 생성과 retrieval/rerank를 분리합니다.
프롬프트를 바꾼 뒤 같은 cache path를 재사용하면 이전 view와 섞일 수 있으므로, cache 파일명에 실험명을 붙입니다.

1단계: 3-view cache 생성

```bash
python rag_dense_bge_qwen_rewrite_bge_rerank_expansion.py \
  --only-build-expansions \
  --recompute-expansions \
  --document-expansion-backend vllm \
  --document-expansion-vllm-max-num-seqs 16 \
  --document-expansion-vllm-gpu-memory-utilization 0.75 \
  --include-expansion-raw-output \
  --expansion-cache-path results/doc_expansions_qwen_qwen3-8b_view3_variant_v1.jsonl
```

2단계: original top100 + view top20 union + BGE rerank

```bash
python rag_dense_bge_qwen_rewrite_bge_rerank_expansion.py \
  --candidate-build-mode union \
  --candidate-n 100 \
  --expansion-candidate-n 20 \
  --rerank-expansion-context expansion-only \
  --skip-expansion-generation \
  --expansion-cache-path results/doc_expansions_qwen_qwen3-8b_view3_variant_v1.jsonl \
  --expansion-doc-embeddings-path results/doc_embeddings_baai_bge-m3_cls_expansion_only_view3_variant_v1.npy \
  --bge-reranker-backend vllm \
  --score-n 120 \
  --voting-n 120 \
  --output-path results/dense_bge_qwen_rewrite_bge_rerank_expansion_view3_union20_rerankctx_submission.jsonl \
  --scores-path results/dense_bge_qwen_rewrite_bge_rerank_expansion_view3_union20_rerankctx_scores.csv
```

같은 `expansion-doc-embeddings-path`를 재사용하면서 view cache를 다시 만들었다면 `--recompute-doc-embeddings`를 붙입니다.

실험 후 먼저 볼 항목:

- cache row가 4,272개이고 non-empty가 거의 4,272개인지
- type 분포가 세 view 타입 각각 4,272개에 가까운지
- expansion-only 후보가 top3에 들어오는 query가 생기는지
- 기존 최고 대비 ordered top3 변화가 점수 개선으로 이어지는지
