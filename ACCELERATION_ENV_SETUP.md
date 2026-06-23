# FlashAttention / vLLM 설치 및 실행 가이드

이 문서는 AI Stages GPU 서버에서 기존 `/opt/conda` PyTorch/CUDA 스택을 건드리지 않고, 별도 가상환경으로 FlashAttention과 vLLM 실험 환경을 재현하는 방법을 정리합니다.

## 기본 원칙

- `/opt/conda`에는 대회 기본 PyTorch/CUDA 스택이 들어 있으므로 직접 패키지를 설치하지 않습니다.
- 기존 최고점 재현은 기본 `.venv`에서 실행합니다.
- FlashAttention 실험과 vLLM 실험은 의존성이 다르므로 별도 venv로 분리합니다.
- vLLM은 자체 실행 엔진이므로 FlashAttention을 반드시 같이 설치할 필요가 없습니다.

현재 환경 요약:

| 환경 | 목적 | torch | transformers | 추가 패키지 |
| --- | --- | --- | --- | --- |
| `/data/ephemeral/home/.venv` | 최고점 재현 | `2.1.0` | `4.51.3` | 기본 실험 |
| `/data/ephemeral/home/.venv_flash_test` | transformers + FlashAttention | `2.1.0` | `4.51.3` | `flash-attn 2.5.9.post1`, `einops 0.8.2` |
| `/data/ephemeral/home/.venv_vllm` | vLLM backend | `2.7.1+cu118` | `4.55.4` | `vllm 0.10.1+cu118`, `ziglang 0.15.2` |

## FlashAttention 환경

FlashAttention은 `torch`, CUDA, Python, C++ ABI 조합이 맞아야 하는 CUDA extension입니다.
현재 서버 기본 torch는 아래 조합입니다.

```text
python 3.10
torch 2.1.0
CUDA 11.8
CXX11 ABI False
```

따라서 아래 wheel을 사용했습니다.

```text
flash_attn-2.5.9.post1+cu118torch2.1cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
```

최신 FlashAttention 2.8.x는 주로 `torch 2.7 + cu12` wheel이 제공되므로, 기본 torch 2.1.0 환경과 맞지 않습니다.
또한 서버에는 `nvcc`가 없어 source build가 실패합니다.

### 설치

```bash
cd /data/ephemeral/home

python -m venv /data/ephemeral/home/.venv_flash_test --system-site-packages
source /data/ephemeral/home/.venv_flash_test/bin/activate

pip install -U pip packaging ninja
pip install --no-deps \
  "https://github.com/Dao-AILab/flash-attention/releases/download/v2.5.9.post1/flash_attn-2.5.9.post1%2Bcu118torch2.1cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
pip install einops
```

`--no-deps`는 중요합니다. pip가 torch를 임의로 업그레이드하지 못하게 막습니다.
`einops`는 flash-attn의 padding helper에서 필요하지만 `--no-deps` 설치에서는 자동으로 들어오지 않으므로 별도로 설치합니다.

### 검증

```bash
source /data/ephemeral/home/.venv_flash_test/bin/activate

python - <<'PY'
import torch, transformers, tokenizers, flash_attn
print("torch", torch.__version__)
print("cuda", torch.version.cuda)
print("transformers", transformers.__version__)
print("tokenizers", tokenizers.__version__)
import einops
print("flash_attn", flash_attn.__version__)
print("einops", einops.__version__)
print("cxx11abi", torch._C._GLIBCXX_USE_CXX11_ABI)
PY
```

기대 출력:

```text
torch 2.1.0
cuda 11.8
transformers 4.51.3
tokenizers 0.21.4
flash_attn 2.5.9.post1
einops 0.8.2
cxx11abi False
```

### 실행 예시

```bash
source /data/ephemeral/home/.venv_flash_test/bin/activate
cd /data/ephemeral/home/scientific-knowledge-question-answering-ir-4

python rag_dense_qwen_rewrite_rerank.py \
  --candidate-n 20 \
  --reranker-use-flash-attention
```

문서 임베딩까지 다시 만들 때만 `--use-flash-attention`의 의미가 큽니다.
이미 `results/doc_embeddings_*.npy` 캐시가 있으면 문서 임베딩은 재계산하지 않습니다.

현재 smoke test 결과:

- `Qwen/Qwen3-Embedding-8B` + `attn_implementation="flash_attention_2"`: 1개 query embedding 성공
- `Qwen/Qwen3-Reranker-8B` + `attn_implementation="flash_attention_2"`: 1개 query-document rerank 성공
- `BAAI/bge-m3` + `attn_implementation="flash_attention_2"`: 실패

BGE-M3는 현재 `transformers 4.51.3`에서 아래 오류가 납니다.

```text
XLMRobertaModel does not support Flash Attention 2.0 yet.
```

따라서 BGE-M3 embedding을 `transformers.AutoModel.from_pretrained()`로 로드할 때는 FlashAttention 2를 켜지 않습니다.
구체적으로는 모델 로딩 인자에 아래 설정을 넣지 않습니다.

```python
attn_implementation="flash_attention_2"
```

우리 실험 스크립트 기준으로는 이 설정이 `--use-flash-attention` 옵션에 해당합니다.
다른 코드로 구현한 경우에도 BGE-M3/XLM-R 계열 모델에는 `attn_implementation="flash_attention_2"`를 넘기지 않는다고 이해하면 됩니다.
FlashAttention은 현재 smoke test를 통과한 Qwen embedding/reranker 계열에만 사용합니다.

### 왜 BGE-M3는 현재 FlashAttention을 못 쓰는가?

이 문제는 FlashAttention 설치 실패가 아니라 모델 아키텍처 지원 문제입니다.
BGE-M3는 내부적으로 `XLMRobertaModel` 계열입니다.
`transformers`에서 FlashAttention 2는 모델 architecture별로 따로 구현되어 있어야 하는데, 현재 사용 중인 `transformers 4.51.3`의 `XLMRobertaModel`에는 그 경로가 없습니다.

즉 아래 두 조건 중 두 번째가 충족되지 않습니다.

```text
1. flash-attn 패키지가 torch/CUDA/ABI에 맞게 설치되어 있어야 함
2. transformers의 해당 모델 구현이 flash_attention_2를 지원해야 함
```

Qwen3 계열은 2번 조건을 만족해서 smoke test가 통과했습니다.
BGE-M3는 1번 조건은 만족해도 2번 조건에서 막힙니다.

이론적으로는 별도 modern venv에서 `torch`, `transformers`, `flash-attn`을 모두 최신 조합으로 올려 BGE-M3 지원 여부를 다시 실험할 수 있습니다.
다만 이것은 속도 실험일 뿐이며, BGE 문서 임베딩 cache가 이미 있는 현재 상황에서는 우선순위가 낮습니다.
또한 최신 조합에서도 XLM-R 계열 FlashAttention 지원이 없으면 같은 이유로 실패합니다.

## vLLM 환경

vLLM은 별도 LLM 실행 엔진입니다.
기존 `transformers.AutoModel`을 자동으로 빠르게 만드는 플러그인이 아니라, 코드에서 vLLM backend를 선택해야 사용됩니다.

현재 최신 vLLM 릴리스에는 CUDA 11.8 wheel이 없어서, CUDA 11.8 wheel이 있는 비교적 최신 버전인 `vllm 0.10.1+cu118`을 사용했습니다.

### 설치

```bash
cd /data/ephemeral/home

python -m venv /data/ephemeral/home/.venv_vllm
source /data/ephemeral/home/.venv_vllm/bin/activate

pip install -U pip setuptools wheel
pip install \
  "https://github.com/vllm-project/vllm/releases/download/v0.10.1/vllm-0.10.1%2Bcu118-cp38-abi3-manylinux1_x86_64.whl" \
  --extra-index-url https://download.pytorch.org/whl/cu118
```

이 설치는 `.venv_vllm` 안에 `torch 2.7.1+cu118`을 따로 설치합니다.
기존 `/opt/conda`의 `torch 2.1.0`은 변경하지 않습니다.

### transformers 버전 고정

vLLM 0.10.1 설치 직후 pip가 `transformers 5.9.0`을 설치할 수 있습니다.
이 상태에서는 Qwen tokenizer 초기화 중 아래 오류가 날 수 있습니다.

```text
Qwen2Tokenizer has no attribute all_special_tokens_extended
```

따라서 `.venv_vllm` 안에서 transformers를 4.55 계열로 고정합니다.

```bash
source /data/ephemeral/home/.venv_vllm/bin/activate
pip install "transformers==4.55.4"
```

### C compiler wrapper

vLLM/Triton은 런타임에 작은 C helper를 빌드합니다.
서버에는 `gcc`, `cc`, `clang`이 없으므로 아래 오류가 날 수 있습니다.

```text
RuntimeError: Failed to find C compiler. Please specify via CC environment variable.
```

시스템 gcc를 설치하지 않고 venv 안에서 해결하기 위해 `ziglang`을 사용합니다.

```bash
source /data/ephemeral/home/.venv_vllm/bin/activate
pip install "ziglang==0.15.2"

cat > /data/ephemeral/home/.venv_vllm/bin/gcc <<'EOF'
#!/usr/bin/env bash
exec /data/ephemeral/home/.venv_vllm/bin/python-zig cc "$@"
EOF

cat > /data/ephemeral/home/.venv_vllm/bin/cc <<'EOF'
#!/usr/bin/env bash
exec /data/ephemeral/home/.venv_vllm/bin/python-zig cc "$@"
EOF

cat > /data/ephemeral/home/.venv_vllm/bin/clang <<'EOF'
#!/usr/bin/env bash
exec /data/ephemeral/home/.venv_vllm/bin/python-zig cc "$@"
EOF

chmod +x /data/ephemeral/home/.venv_vllm/bin/gcc
chmod +x /data/ephemeral/home/.venv_vllm/bin/cc
chmod +x /data/ephemeral/home/.venv_vllm/bin/clang
```

실행 전에는 `CC`를 지정합니다.

```bash
export CC=/data/ephemeral/home/.venv_vllm/bin/gcc
```

### 검증

```bash
source /data/ephemeral/home/.venv_vllm/bin/activate
export CC=/data/ephemeral/home/.venv_vllm/bin/gcc

python - <<'PY'
import torch, transformers, tokenizers, vllm
print("torch", torch.__version__)
print("cuda", torch.version.cuda)
print("transformers", transformers.__version__)
print("tokenizers", tokenizers.__version__)
print("vllm", vllm.__version__)
PY
```

기대 출력:

```text
torch 2.7.1+cu118
cuda 11.8
transformers 4.55.4
tokenizers 0.21.4
vllm 0.10.1
```

## 실행 예시

### BGE reranker만 vLLM 사용

가장 먼저 권장하는 smoke test입니다.
Qwen rewrite cache와 BGE 문서 임베딩 cache를 재사용하고, BGE reranker만 vLLM으로 바꿉니다.

```bash
source /data/ephemeral/home/.venv_vllm/bin/activate
cd /data/ephemeral/home/scientific-knowledge-question-answering-ir-4
export CC=/data/ephemeral/home/.venv_vllm/bin/gcc

python rag_dense_bge_qwen_rewrite_bge_rerank.py \
  --candidate-n 100 \
  --bge-reranker-backend vllm \
  --output-path results/dense_bge_qwen_rewrite_bge_rerank_vllm_submission.jsonl \
  --scores-path results/dense_bge_qwen_rewrite_bge_rerank_vllm_scores.csv
```

이 제출 파일의 리더보드 결과는 MAP `0.9356`, MRR `0.9394`였습니다.
다만 이 점수 상승을 vLLM 자체의 효과로 해석하면 안 됩니다.
vLLM은 실행 backend이고, 같은 BGE-M3 embedding과 Qwen rewrite 조건에서 reranker를 Qwen에서 `BAAI/bge-reranker-v2-m3`로 바꾼 것이 핵심 기여로 보입니다.
vLLM의 순수 성능 영향을 보려면 같은 BGE reranker를 `transformers` backend로 실행한 제출과 비교해야 합니다.

### Qwen rewrite와 BGE reranker 모두 vLLM 사용

이 경우 Qwen rewrite cache가 `_vllm` suffix로 따로 생성됩니다.
기존 최고점과 결과가 달라질 수 있습니다.

```bash
source /data/ephemeral/home/.venv_vllm/bin/activate
cd /data/ephemeral/home/scientific-knowledge-question-answering-ir-4
export CC=/data/ephemeral/home/.venv_vllm/bin/gcc

python rag_dense_bge_qwen_rewrite_bge_rerank.py \
  --candidate-n 100 \
  --qwen-rewrite-backend vllm \
  --bge-reranker-backend vllm \
  --recompute-rewrite \
  --output-path results/dense_bge_qwen_rewrite_vllm_bge_rerank_vllm_submission.jsonl \
  --scores-path results/dense_bge_qwen_rewrite_vllm_bge_rerank_vllm_scores.csv
```

## 자주 나는 에러

### flash-attn source build 실패

```text
CUDA_HOME environment variable is not set
nvcc was not found
```

현재 서버는 CUDA runtime 이미지라 `nvcc`가 없습니다.
source build 대신 위의 prebuilt wheel을 직접 설치합니다.

### Qwen tokenizer 속성 오류

```text
Qwen2Tokenizer has no attribute all_special_tokens_extended
```

`.venv_vllm`의 `transformers 5.x`와 vLLM 0.10.1 조합 문제입니다.

```bash
pip install "transformers==4.55.4"
```

### C compiler 오류

```text
Failed to find C compiler. Please specify via CC environment variable.
```

`.venv_vllm` 안의 zig wrapper를 사용합니다.

```bash
export CC=/data/ephemeral/home/.venv_vllm/bin/gcc
```

### spawn multiprocessing warning

```text
We must use the spawn multiprocessing start method
```

CUDA가 초기화된 뒤 vLLM worker를 띄워서 나오는 안내입니다.
대부분 치명적이지 않습니다.

### ProcessGroupNCCL warning

```text
destroy_process_group() was not called before program exit
```

프로그램 종료 시점의 정리 warning입니다.
결과 파일이 정상 생성되고 남은 프로세스가 없으면 보통 무시해도 됩니다.

### FlashInfer warning

```text
FlashInfer is not available
```

vLLM sampling 최적화 관련 warning입니다.
BGE reranker classify 실험에는 핵심 병목이 아닙니다.

## 참고

- FlashAttention은 transformers backend 가속용입니다.
- vLLM은 generation/classify/serving backend입니다.
- 둘은 반드시 같이 써야 하는 관계가 아닙니다.
- 문서 임베딩 cache가 이미 있으면 FlashAttention의 임베딩 가속 효과는 작습니다.
- BGE-M3는 현재 transformers 경로에서 FlashAttention 2를 지원하지 않습니다. BGE-M3를 `AutoModel.from_pretrained()`로 로드할 때 `attn_implementation="flash_attention_2"`를 넣지 않습니다. 우리 스크립트에서는 이것이 `--use-flash-attention` 옵션을 붙이지 않는다는 뜻입니다.
- vLLM 환경에서 캐시가 없으면 그 환경의 `transformers 4.55.4`로 임베딩을 새로 만듭니다.
- 다른 환경에서 만든 `.npy` 임베딩 cache도 모델, pooling, max_length, normalization, 문서 순서가 같으면 재사용할 수 있습니다.
