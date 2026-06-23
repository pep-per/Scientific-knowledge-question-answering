[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/eN4SJI82)

가속 환경 설치와 재현 방법은 [ACCELERATION_ENV_SETUP.md](ACCELERATION_ENV_SETUP.md)에 정리했습니다.

## Dense Retrieval

`rag_dense.py`는 `baseline_v2/01_biencoder.ipynb`의 Qwen bi-encoder 검색 흐름을 스크립트로 옮긴 버전입니다.
Elasticsearch를 사용하지 않고 문서/질문 임베딩의 cosine similarity로 top-k reference를 뽑습니다.

기본 실행:

```bash
cd /data/ephemeral/home/scientific-knowledge-question-answering-ir-4
python rag_dense.py
```

현재 기본 환경의 `transformers`가 낮으면 Qwen3 로딩에서 `KeyError: 'qwen3'`가 날 수 있고,
반대로 `transformers` 5.x까지 올라가면 `/opt/conda`의 검증된 `torch 2.1.0`을 비활성화할 수 있습니다.
그 경우 PyTorch/CUDA는 그대로 두고 아래처럼 검색 관련 패키지만 고정 버전으로 맞춥니다.

```bash
/data/ephemeral/home/.venv/bin/python -m pip install -r requirements.txt
```

가벼운 모델로 먼저 smoke test:

```bash
python rag_dense.py --model-name Qwen/Qwen3-Embedding-0.6B --batch-size 8
```

기본 출력:

- `results/dense_submission.jsonl`: 제출 형식 top-3
- `results/dense_scores.csv`: top-10 점검용
- `results/dense_submission_voting.jsonl`: voting용 top-n
- `results/doc_embeddings_<model>.npy`: 문서 임베딩 캐시

이미 만든 문서 임베딩을 무시하고 다시 만들려면 `--recompute-doc-embeddings`를 붙입니다.
모델을 바꿔 실행할 때는 이전 캐시와 임베딩 차원이 다를 수 있으므로 모델별 캐시 파일을 쓰거나 `--recompute-doc-embeddings`를 붙입니다.
`rag_dense.py`와 `rag_dense_upstage_rewrite.py`는 같은 dense 모델을 쓰면 같은 문서 임베딩 캐시를 공유합니다.
Upstage rewrite는 query만 바꾸므로 문서 임베딩을 다시 만들 필요가 없습니다.

## Dense Retrieval + Upstage Query Rewrite

`rag_dense_upstage_rewrite.py`는 dense-only 검색에 Upstage standalone query 재작성을 붙인 버전입니다.
Upstage Solar는 검색 여부를 판단하지 않고, 멀티턴 대화를 검색용 단일 질문으로 바꾸는 데만 사용됩니다.
이 스크립트는 `rag_dense.py`와 비교해서 dense 검색에서도 query rewrite가 도움이 되는지 확인하기 위한 실험입니다.

```bash
cd /data/ephemeral/home/scientific-knowledge-question-answering-ir-4
source /data/ephemeral/home/.env
export USE_UPSTAGE_API=1
export UPSTAGE_API_KEY="..."
python rag_dense_upstage_rewrite.py
```

기본 출력:

- `results/dense_upstage_rewrite_submission.jsonl`
- `results/dense_upstage_rewrite_scores.csv`
- `results/dense_upstage_rewrite_submission_voting.jsonl`

## Dense Retrieval + Upstage Query Rewrite + Reranker

`rag_dense_upstage_rewrite_rerank.py`는 dense retrieval + Upstage rewrite 위에 Qwen3 reranker를 붙인 실험 버전입니다.
전체 문서 4,272개를 전부 rerank하지 않고, dense top-N 후보만 reranker로 재정렬합니다.
기본값은 dense top-100 후보를 `Qwen/Qwen3-Reranker-8B`로 재정렬합니다.

추천 실험 순서:

```bash
cd /data/ephemeral/home/scientific-knowledge-question-answering-ir-4
source /data/ephemeral/home/.env
export USE_UPSTAGE_API=1

# 품질 우선 기본 실험
python rag_dense_upstage_rewrite_rerank.py \
  --candidate-n 100 \
  --reranker-batch-size 4

# OOM 또는 속도 문제가 있으면 먼저 작은 reranker로 smoke test
python rag_dense_upstage_rewrite_rerank.py \
  --reranker-model-name Qwen/Qwen3-Reranker-0.6B \
  --candidate-n 50 \
  --reranker-batch-size 8 \
  --output-path results/dense_upstage_rewrite_rerank_0_6b_submission.jsonl \
  --scores-path results/dense_upstage_rewrite_rerank_0_6b_scores.csv
```

기본 출력:

- `results/dense_upstage_rewrite_rerank_submission.jsonl`
- `results/dense_upstage_rewrite_rerank_scores.csv`
- `results/dense_upstage_rewrite_rerank_submission_voting.jsonl`

현재 `Qwen/Qwen3-Reranker-8B` 리더보드 점수는 아래와 같습니다.

| candidate_n | MAP | MRR | 비고 |
| ---: | ---: | ---: | --- |
| 100 | 0.8879 | 0.8924 | reranker 기본 실행 |
| 75 | 0.8879 | 0.8924 | top1은 cand100과 모두 동일 |
| 20 | 0.8879 | 0.8924 | top1은 cand100과 1개만 다름 |
| 100 + skipfix | 0.9152 | 0.9197 | 일반대화 5개 추가 제외 |

Qwen reranker 계열에서 가장 높은 점수는 Qwen rewrite 버전의 skipfix 결과입니다.

| 제출 파일 | MAP | MRR | 비고 |
| --- | ---: | ---: | --- |
| `dense_qwen_rewrite_rerank_submission.jsonl` | 0.8909 | 0.8939 | skip rule 업데이트 전 |
| `dense_qwen_rewrite_rerank_skipfix_submission.jsonl` | 0.9182 | 0.9212 | Qwen reranker 계열 최고 점수 |

문서 임베딩은 기존 dense cache를 그대로 사용합니다.
reranker는 query-document pair를 다시 점수화하는 모델이라 별도 문서 임베딩 캐시를 만들지 않습니다.

이미 `candidate_n=100`으로 reranker를 실행했다면, 100보다 작은 후보 수는 reranker를 다시 돌리지 않고 잘라서 제출 파일을 만들 수 있습니다.

```bash
python slice_rerank_candidates.py \
  --candidate-n 75 \
  --output-path results/dense_upstage_rewrite_rerank_cand75_submission.jsonl

python slice_rerank_candidates.py \
  --candidate-n 50 \
  --output-path results/dense_upstage_rewrite_rerank_cand50_submission.jsonl
```

`candidate_n=75`, `50`, `20` 제출 파일은 이미 `results/` 아래에 생성해 두었습니다.

## Dense Retrieval + Qwen Query Rewrite + Reranker

`rag_dense_qwen_rewrite_rerank.py`는 Qwen reranker 최고 흐름에서 Upstage standalone query rewrite만 로컬 Qwen 생성 모델로 바꾼 실험 버전입니다.
검색과 reranking은 기존 최고 버전과 동일하게 `Qwen/Qwen3-Embedding-8B` dense retrieval, `Qwen/Qwen3-Reranker-8B` reranker를 사용합니다.
기본값에서는 Upstage 버전과 동일하게 멀티턴 대화만 rewrite합니다.

```bash
cd /data/ephemeral/home/scientific-knowledge-question-answering-ir-4

# Upstage API key 없이 실행 가능
python rag_dense_qwen_rewrite_rerank.py \
  --candidate-n 100 \
  --reranker-batch-size 4
```

기본 출력:

- `results/dense_qwen_rewrite_rerank_submission.jsonl`
- `results/dense_qwen_rewrite_rerank_scores.csv`
- `results/dense_qwen_rewrite_rerank_submission_voting.jsonl`
- `results/qwen_rewrite_queries_<model>_multiturn.jsonl`: Qwen rewrite cache

skip rule 업데이트 전 생성한 Qwen rewrite 제출 파일에 현재 skip rule만 후처리한 파일:

- `results/dense_qwen_rewrite_rerank_skipfix_submission.jsonl`

기존 Qwen rewrite 제출 파일은 MAP `0.8909`, MRR `0.8939`였습니다.
skip rule 반영 후 Qwen rewrite 제출 파일은 MAP `0.9182`, MRR `0.9212`로 Qwen reranker 계열 최고 점수입니다.
동일한 dense/reranker/skip rule 조건에서 Upstage rewrite skipfix보다 MAP `+0.0030`, MRR `+0.0015` 높았습니다.

Qwen rewrite 모델 기본값은 `Qwen/Qwen3-8B`입니다.
rewrite 모델만 가볍게 바꿔 smoke test하려면 아래처럼 실행합니다.

```bash
python rag_dense_qwen_rewrite_rerank.py \
  --qwen-rewrite-model-name Qwen/Qwen2.5-1.5B-Instruct \
  --candidate-n 20 \
  --reranker-batch-size 4 \
  --output-path results/dense_qwen25_1_5b_rewrite_rerank_submission.jsonl \
  --scores-path results/dense_qwen25_1_5b_rewrite_rerank_scores.csv
```

Qwen rewrite 결과는 cache로 저장됩니다.
프롬프트나 모델을 바꾼 뒤 다시 생성하려면 `--recompute-rewrite`를 붙입니다.
단일턴까지 모두 rewrite하는 실험은 `--rewrite-all`을 붙입니다.

vLLM 전용 환경(`/data/ephemeral/home/.venv_vllm`)에서는 Qwen rewrite 생성 백엔드를 vLLM으로 바꿀 수 있습니다.
기본값은 기존 점수 재현을 위해 `transformers`입니다.

```bash
source /data/ephemeral/home/.venv_vllm/bin/activate
cd /data/ephemeral/home/scientific-knowledge-question-answering-ir-4

python rag_dense_qwen_rewrite_rerank.py \
  --qwen-rewrite-backend vllm \
  --recompute-rewrite \
  --candidate-n 20
```

vLLM rewrite cache는 기본적으로 `results/qwen_rewrite_queries_<model>_multiturn_vllm.jsonl`에 따로 저장됩니다.
현재 구현에서 vLLM은 query rewrite 같은 생성 작업에만 붙어 있고, Qwen3 reranker는 기존 transformers logits 방식으로 유지합니다.
문서 expansion처럼 생성량이 큰 실험은 같은 backend 옵션 구조를 재사용하는 방향으로 작성합니다.

## Dense Retrieval + BGE Embedding + Qwen Query Rewrite + Reranker

`rag_dense_bge_qwen_rewrite_rerank.py`는 Qwen reranker 최고 흐름에서 임베딩 모델만 `Qwen/Qwen3-Embedding-8B`에서 `BAAI/bge-m3`로 바꾼 ablation입니다.
Qwen standalone query rewrite, Qwen3 reranker, 일반대화 skip rule은 그대로 유지합니다.

```bash
cd /data/ephemeral/home/scientific-knowledge-question-answering-ir-4

python rag_dense_bge_qwen_rewrite_rerank.py \
  --candidate-n 100 \
  --dense-batch-size 16 \
  --reranker-batch-size 4
```

기본 출력:

- `results/dense_bge_qwen_rewrite_rerank_submission.jsonl`
- `results/dense_bge_qwen_rewrite_rerank_scores.csv`
- `results/dense_bge_qwen_rewrite_rerank_submission_voting.jsonl`
- `results/doc_embeddings_baai_bge-m3_cls.npy`: BGE 문서 임베딩 cache

BGE-M3 기본 실험은 `--pooling cls`를 사용합니다.
`--pooling mean`으로 mean pooling도 비교할 수 있습니다.
Qwen rewrite cache는 기존 `results/qwen_rewrite_queries_qwen_qwen3-8b_multiturn.jsonl`를 재사용합니다.

리더보드 결과:

| 제출 파일 | MAP | MRR | 비고 |
| --- | ---: | ---: | --- |
| `dense_bge_qwen_rewrite_rerank_submission.jsonl` | 0.9182 | 0.9212 | Qwen embedding 최고 조합과 동일 점수 |

Qwen embedding 최고 제출과 비교하면 top3가 완전히 같은 row는 183/220개, top1이 같은 row는 218/220개였습니다.
즉 파일이 완전히 같은 것은 아니지만, 바뀐 후보 대부분이 top2/top3에 머물러 리더보드 점수 변화는 없었습니다.

## Dense Retrieval + BGE Embedding + Qwen Query Rewrite + BGE Reranker

`rag_dense_bge_qwen_rewrite_bge_rerank.py`는 BGE-M3 embedding 후보군에 BGE reranker를 붙인 실험입니다.
Qwen rewrite와 일반대화 skip rule은 Qwen reranker 계열 최고 흐름과 동일하게 유지합니다.

기본 reranker는 `BAAI/bge-reranker-v2-m3`입니다.
이 모델은 query-document pair를 입력으로 받아 relevance score를 직접 출력하는 cross-encoder reranker입니다.

```bash
cd /data/ephemeral/home/scientific-knowledge-question-answering-ir-4

python rag_dense_bge_qwen_rewrite_bge_rerank.py \
  --candidate-n 100 \
  --dense-batch-size 16 \
  --reranker-batch-size 16
```

기본 출력:

- `results/dense_bge_qwen_rewrite_bge_rerank_submission.jsonl`
- `results/dense_bge_qwen_rewrite_bge_rerank_scores.csv`
- `results/dense_bge_qwen_rewrite_bge_rerank_submission_voting.jsonl`

vLLM 전용 환경에서는 BGE reranker backend도 vLLM으로 바꿀 수 있습니다.

```bash
source /data/ephemeral/home/.venv_vllm/bin/activate
cd /data/ephemeral/home/scientific-knowledge-question-answering-ir-4

python rag_dense_bge_qwen_rewrite_bge_rerank.py \
  --candidate-n 100 \
  --bge-reranker-backend vllm
```

Qwen rewrite 생성도 vLLM으로 바꿀 수 있습니다.

```bash
python rag_dense_bge_qwen_rewrite_bge_rerank.py \
  --candidate-n 100 \
  --qwen-rewrite-backend vllm \
  --bge-reranker-backend vllm \
  --recompute-rewrite
```

vLLM은 `/data/ephemeral/home/.venv_vllm`에만 설치되어 있습니다.
기존 `.venv`나 `/opt/conda`에서는 기본 `transformers` backend로 실행하는 것이 안전합니다.
`.venv_vllm`에서는 vLLM 0.10.1 호환을 위해 `transformers==4.55.4`, `tokenizers==0.21.4`를 사용합니다.
Triton 런타임 컴파일을 위해 `.venv_vllm` 안에 `ziglang==0.15.2`와 `gcc`/`cc` wrapper를 추가했습니다.
실행 전 아래처럼 `CC`를 지정하면 컴파일러 탐색 오류를 피할 수 있습니다.

```bash
export CC=/data/ephemeral/home/.venv_vllm/bin/gcc
```

리더보드 결과:

| 제출 파일 | MAP | MRR | 비고 |
| --- | ---: | ---: | --- |
| `dense_bge_qwen_rewrite_bge_rerank_vllm_submission.jsonl` | 0.9356 | 0.9394 | 최고 단일 모델 점수 |
| `rank_score_e1_t1_a08_top1fixed_submission.jsonl` | 0.9402 | 0.9424 | 현재 최고 앙상블 점수 |

`dense_bge_qwen_rewrite_bge_rerank_vllm_submission.jsonl`은 이전 최고였던 `dense_qwen_rewrite_rerank_skipfix_submission.jsonl` 대비 MAP `+0.0174`, MRR `+0.0182`입니다.
같은 BGE-M3 embedding과 Qwen rewrite를 쓰는 `dense_bge_qwen_rewrite_rerank_submission.jsonl`은 MAP `0.9182`, MRR `0.9212`였으므로, 이번 개선의 가장 큰 기여는 BGE reranker로 top3 순서를 다시 잡은 부분으로 봅니다.
vLLM은 실행 backend라 속도와 실행 가능성에 주로 영향을 줍니다.
성능 기여를 분리하려면 같은 `BAAI/bge-reranker-v2-m3`를 `transformers` backend로 실행한 제출과 비교해야 합니다.

현재 최고 앙상블인 `rank_score_e1_t1_a08_top1fixed_submission.jsonl`은 위 단일 모델 E1을 anchor로 두고 T1의 HyDE/QE/gemma reranker ranking 신호를 top2/top3에만 반영한 결과입니다. 앙상블 진행 상세는 `TEAM_ENSEMBLE_REPORT.md`, 후보 목록은 `ENSEMBLE_CANDIDATES.md`를 참고합니다.

앙상블 회고상 `top1 fixed`는 public 하락 방어에 효과적이었지만, final MRR/큰 MAP 개선 여지를 제한했습니다.
따라서 이후 실험은 public 안정용 `E1 top1 fixed` track과, 엄격한 조건에서 top1/top2 교체를 허용하는 rescue track을 분리해 관리합니다.

## Document Expansion Strategy

문서 재작성은 원문을 대체하는 방식보다 검색 보조 텍스트를 추가하는 방식이 안전합니다.
목표는 LLM이 새 지식을 만들게 하는 것이 아니라, 같은 `doc_id`가 검색될 수 있는 표현을 늘려 dense retriever의 recall을 올리는 것입니다.

현재 권장 방식은 `원문 보존 + synthetic view 추가 + union 후보`입니다.

- 원문 `content` 임베딩은 그대로 유지합니다.
- 각 문서마다 synthetic view 3개를 별도 cache로 생성합니다.
- view는 원본 `doc_id`에 매핑하고, 최종 제출 `topk`는 원본 `doc_id`로 collapse합니다.
- 후보 생성은 original dense top100을 항상 보존하고, expansion view topN을 추가합니다.
- 기본 실험은 `--rerank-expansion-context expansion-only`로 expansion-only 후보에만 `view + 원문 content`를 BGE reranker에 보여줍니다.

3-view 타입:

| type | 목적 |
| --- | --- |
| `term_variant_view` | 한국어/영어, 쉬운 말, 전문 용어, 동의어, 구어체, 상위·하위 개념 등 표현 변형 회수 |
| `paraphrase_view` | 원문 사실을 사용자가 질문할 법한 다른 설명 흐름으로 재서술 |
| `qa_bridge_view` | 자연어 질문 1개와 답/근거를 함께 담아 query 형태 표현 회수 |

1문장짜리 keyword/question expansion은 신호가 약하거나 query-query matching으로 후보 pool을 잠식할 수 있었습니다.
그래서 현재 view는 2~3문장으로 둡니다.
이는 1문장 expansion보다 문서 의미를 더 담되, 4문장 이상 긴 재작성으로 embedding이 희석되거나 reranker 입력에서 원문이 잘리는 위험을 줄이기 위한 중간값입니다.

현재 기본값:

```text
--expansion-max-items 3
--expansion-max-chars 700
--document-expansion-max-new-tokens 768
```

### Document Expansion 실험 파일

문서 원본 `documents.jsonl`을 직접 바꾸지 않고, expansion cache를 별도로 만든 뒤 원문과 expansion을 함께 dense 검색합니다.
검색에서 expansion이 맞더라도 최종 제출 `topk`는 원본 `doc_id`로 collapse합니다.
`--rerank-expansion-context expansion-only`를 켜면 expansion으로만 추가된 후보에는 `matched_text + 원문 content`를 reranker 입력으로 사용합니다.

추가된 실험 파일:

- `document_expansion.py`: Qwen document expansion 생성, cache 저장, expanded dense 후보 생성
- `rag_dense_bge_qwen_rewrite_bge_rerank_expansion.py`: 최고 단일 모델 조합에 document expansion 추가
- `rag_dense_bge_qwen_rewrite_rerank_expansion.py`: BGE embedding + Qwen reranker 조합에 document expansion 추가
- `rag_dense_qwen_rewrite_rerank_expansion.py`: Qwen embedding + Qwen reranker 조합에 document expansion 추가

먼저 100개 문서 샘플로 view 품질과 retrieval 변화를 확인합니다.

```bash
python rag_dense_bge_qwen_rewrite_bge_rerank_expansion.py \
  --max-expansion-docs 100 \
  --candidate-n 100 \
  --document-expansion-backend transformers \
  --bge-reranker-backend transformers \
  --expansion-cache-path results/doc_expansions_qwen_qwen3-8b_view3_variant_v1_sample100.jsonl \
  --expansion-doc-embeddings-path results/doc_embeddings_baai_bge-m3_cls_expansion_only_view3_variant_v1_sample100.npy \
  --output-path results/dense_bge_qwen_rewrite_bge_rerank_expansion_view3_sample100_submission.jsonl \
  --scores-path results/dense_bge_qwen_rewrite_bge_rerank_expansion_view3_sample100_scores.csv
```

전체 문서 view 생성은 vLLM 환경을 권장합니다.
첫 단계는 view cache만 생성합니다.

```bash
source /data/ephemeral/home/.venv_vllm/bin/activate
cd /data/ephemeral/home/scientific-knowledge-question-answering-ir-4
export CC=/data/ephemeral/home/.venv_vllm/bin/gcc

python rag_dense_bge_qwen_rewrite_bge_rerank_expansion.py \
  --only-build-expansions \
  --recompute-expansions \
  --document-expansion-backend vllm \
  --document-expansion-vllm-max-num-seqs 16 \
  --document-expansion-vllm-gpu-memory-utilization 0.75 \
  --include-expansion-raw-output \
  --expansion-cache-path results/doc_expansions_qwen_qwen3-8b_view3_variant_v1.jsonl
```

두 번째 단계에서 생성된 view cache로 검색과 rerank를 실행합니다.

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

Qwen 8B document expansion을 vLLM으로 띄울 때 RTX 3090 24GB에서는 기본 `max_num_seqs=256` warm-up이 OOM을 만들 수 있습니다.
그래서 expansion vLLM 실행은 `--document-expansion-vllm-max-num-seqs 16`처럼 낮은 값으로 시작합니다.
그래도 OOM이면 `--document-expansion-vllm-gpu-memory-utilization 0.65` 또는 `--document-expansion-vllm-max-num-seqs 8`로 더 낮춥니다.

같은 cache path로 prompt를 바꿔 다시 실험했다면 embedding cache도 새로 만들어야 합니다.
가장 안전한 방법은 위 예시처럼 cache 파일명에 `view3_variant_v1` 같은 실험명을 붙이는 것입니다.
기존 embedding cache를 강제로 무시하려면 retrieval/rerank 단계에 `--recompute-doc-embeddings`를 붙입니다.

실행 후 먼저 확인할 것:

- expansion cache row가 4,272개인지
- 세 view type이 각각 거의 4,272개 생성됐는지
- `scores.csv`에서 `candidate_source=expansion` 후보가 top3까지 올라오는 query가 생겼는지
- 기존 최고 제출 대비 changed topk가 점수 개선으로 이어지는지

## Query-Side HyDE/QE Experiments

Document expansion은 문서 쪽을 늘리는 방식이고, HyDE/QE는 query 쪽을 늘리는 방식입니다.
현재 실험은 원 query top100을 보존한 뒤 HyDE/QE 후보를 추가 union하고, reranker가 최종 top3를 다시 고르게 합니다.

### E1 + HyDE/QE Union

E1 구조인 BGE-M3 embedding + Qwen rewrite + BGE reranker를 유지하고, query-side HyDE/QE 후보만 추가합니다.

```bash
python rag_dense_bge_qwen_rewrite_bge_rerank_hyde_qe.py \
  --qwen-rewrite-backend vllm \
  --hyde-qe-backend vllm \
  --bge-reranker-backend vllm \
  --original-candidate-n 100 \
  --expansion-candidate-n 20 \
  --max-candidates 220 \
  --qe-count 5 \
  --output-path results/dense_bge_qwen_rewrite_bge_rerank_hyde_qe_union_submission.jsonl \
  --scores-path results/dense_bge_qwen_rewrite_bge_rerank_hyde_qe_union_scores.csv
```

vLLM 환경이 불안정하면 backend 옵션을 빼고 transformers 경로로 실행합니다.
기본 HyDE/QE cache는 `results/hyde_qe_queries_qwen_qwen3-8b_qe5_searchrows.jsonl`에 저장됩니다.
이 파일은 멀티턴 query만이 아니라 skip되지 않은 검색 대상 query 전체에 대해 생성됩니다.

### T1 Full-Style HyDE/QE

T1의 핵심 신호였던 Qwen embedding + HyDE/QE + BGE gemma reranker를 top100 voting/scores까지 남기는 실험입니다.
`BAAI/bge-reranker-v2-gemma`는 LLM-based reranker라 `bge-reranker-v2-m3`와 다른 점수화 래퍼를 사용합니다.

```bash
python rag_t1_full_hyde_qe.py \
  --qwen-rewrite-backend vllm \
  --hyde-qe-backend vllm \
  --original-candidate-n 100 \
  --expansion-candidate-n 20 \
  --max-candidates 220 \
  --qe-count 5 \
  --reranker-batch-size 2 \
  --output-path results/t1_full_qwen_hyde_qe_bge_gemma_submission.jsonl \
  --scores-path results/t1_full_qwen_hyde_qe_bge_gemma_scores.csv
```

팀원 T1의 hybrid 설정이 sparse 30%, dense 70%라면 sparse 후보를 단순 union하지 않고 query 내부 정규화 후 `0.7 * dense + 0.3 * sparse`로 후보 pool을 자르는 weighted hybrid 모드를 사용합니다.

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

`--sparse-fusion-mode route`는 과거 E11처럼 dense/HyDE-QE 후보에 sparse 후보를 route 순서로 추가하는 재현용 옵션입니다.

실행 후 확인할 것:

- 최종 submission이 `220 rows`인지
- 일반대화 skip row가 E1과 같은 20개인지
- voting 파일이 과학 질문 `200 * top100 = 20,000 rows` 구조인지
- E1 및 현재 best ensemble 대비 changed top1/top3가 얼마나 되는지
- `candidate_source=expanded` 또는 `original+expanded` 후보가 top3/top100에 실제로 들어오는지
- hybrid 재현 실험이면 `hybrid_candidate_score`, `hybrid_dense_norm`, `hybrid_sparse_norm`이 voting/scores에 남는지

### 모듈 구조

실험 스크립트끼리 서로 import하지 않도록 공통 기능을 모듈로 분리했습니다.

- `rag_shared.py`: 경로, jsonl/csv 입출력, `should_skip_search()` 일반대화 필터
- `dense_retrieval.py`: Qwen embedding dense retriever, 문서 임베딩 cache, top-N 후보 추출
- `bge_retrieval.py`: BGE embedding dense retriever
- `document_expansion.py`: Qwen document expansion 생성과 expanded dense 후보 추출
- `hyde_qe.py`: Qwen HyDE/QE query-side expansion cache 생성
- `query_expansion_retrieval.py`: original query 후보와 HyDE/QE 후보 union
- `qwen_rewrite.py`: Qwen standalone query rewrite와 rewrite cache
- `qwen_rerank.py`: Qwen reranker, dense 후보 재정렬, rerank score 저장
- `bge_rerank.py`: BGE reranker, BGE 후보 재정렬, rerank score 저장
- `upstage_rewrite.py`: Upstage/Solar standalone query rewrite

최고 단일 모델 점수인 BGE-M3 + Qwen rewrite + BGE reranker + skipfix 경로를 git에 최소로 올리려면 아래 파일이 핵심입니다.

- `rag_dense_bge_qwen_rewrite_bge_rerank.py`
- `rag_shared.py`
- `bge_retrieval.py`
- `qwen_rewrite.py`
- `bge_rerank.py`
- `requirements.txt`

Qwen embedding/reranker 백업 ablation까지 올리려면 아래 파일을 추가합니다.

- `rag_dense_qwen_rewrite_rerank.py`
- `dense_retrieval.py`
- `qwen_rerank.py`
- `rag_dense_bge_qwen_rewrite_rerank.py`

`apply_skip_filter.py`는 이미 생성된 제출 파일에 skip rule만 후처리할 때 쓰는 보조 도구입니다.
새로 `rag_dense_qwen_rewrite_rerank.py`를 실행하면 공통 `should_skip_search()`가 실행 중에 적용되므로 필수는 아닙니다.

## Upstage Query Rewrite + Elasticsearch Sparse

`rag_with_upstage_rewrite.py`는 Upstage Solar가 검색 여부를 판단하지 않게 만든 버전입니다.
LLM은 멀티턴 대화의 `standalone_query` 재작성에만 제한적으로 사용하고, 검색은 rule-based skip에 걸리지 않는 한 항상 Elasticsearch BM25/nori로 수행합니다.
실행 전 `/data/ephemeral/home/baseline`의 Elasticsearch 서버가 떠 있어야 합니다.

```bash
cd /data/ephemeral/home/scientific-knowledge-question-answering-ir-4
source /data/ephemeral/home/.env
export USE_UPSTAGE_API=1
export UPSTAGE_API_KEY="..."
python rag_with_upstage_rewrite.py
```

기본 출력은 `results/upstage_rewrite_submission.jsonl`입니다.

기본값에서는 답변 생성 LLM을 쓰지 않고 top-1 reference를 answer에 넣습니다.
검색된 reference 기반 답변 생성까지 Upstage로 실험하려면 아래 옵션을 추가합니다.

```bash
export USE_UPSTAGE_ANSWER=1
python rag_with_upstage_rewrite.py
```
