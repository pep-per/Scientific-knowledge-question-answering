from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


def last_token_pool(last_hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]

    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[
        torch.arange(batch_size, device=last_hidden_states.device),
        sequence_lengths,
    ]


def get_detailed_instruct(task: str, query: str) -> str:
    return f"Instruct: {task}\nQuery: {query}"


class DenseRetriever:
    def __init__(self, model_name: str, max_length: int, use_flash_attention: bool):
        self.model_name = model_name
        self.max_length = max_length
        self.task_description = "사용자 쿼리가 주어지면 쿼리에 답하는 관련 구절을 검색하세요."

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")

        model_kwargs = {}
        if torch.cuda.is_available():
            model_kwargs["torch_dtype"] = torch.float16
            if torch.cuda.device_count() > 1:
                model_kwargs["device_map"] = "auto"
            self.input_device = torch.device("cuda:0")
        else:
            self.input_device = torch.device("cpu")

        if use_flash_attention:
            model_kwargs["attn_implementation"] = "flash_attention_2"

        self.model = AutoModel.from_pretrained(model_name, **model_kwargs)
        if "device_map" not in model_kwargs:
            self.model.to(self.input_device)
        self.model.eval()

    def encode_texts(self, texts: Sequence[str], batch_size: int, desc: str) -> np.ndarray:
        embeddings = []
        batches = [texts[i : i + batch_size] for i in range(0, len(texts), batch_size)]

        for batch in tqdm(batches, desc=desc):
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(self.input_device) for key, value in encoded.items()}

            with torch.no_grad():
                outputs = self.model(**encoded)
                pooled = last_token_pool(outputs.last_hidden_state, encoded["attention_mask"])
                # cosine similarity를 dot product로 계산하려고 미리 L2 normalize합니다.
                pooled = F.normalize(pooled, p=2, dim=1)
                embeddings.append(pooled.cpu().float().numpy())

            if self.input_device.type == "cuda":
                torch.cuda.empty_cache()

        return np.vstack(embeddings)

    def encode_queries(self, queries: Sequence[str], batch_size: int) -> np.ndarray:
        formatted_queries = [
            get_detailed_instruct(self.task_description, query)
            for query in queries
        ]
        return self.encode_texts(formatted_queries, batch_size=batch_size, desc="쿼리 임베딩")

    def encode_documents(self, documents: Sequence[str], batch_size: int) -> np.ndarray:
        return self.encode_texts(documents, batch_size=batch_size, desc="문서 임베딩")


def load_or_build_doc_embeddings(
    retriever: DenseRetriever,
    doc_contents: Sequence[str],
    cache_path: Path,
    batch_size: int,
    recompute: bool,
) -> np.ndarray:
    if cache_path.exists() and not recompute:
        print(f"기존 문서 임베딩 사용: {cache_path}")
        return np.load(cache_path)

    print("문서 임베딩 새로 계산")
    doc_embeddings = retriever.encode_documents(doc_contents, batch_size=batch_size)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, doc_embeddings)
    print(f"문서 임베딩 저장: {cache_path}")
    return doc_embeddings


def top_indices(scores: np.ndarray, n: int) -> np.ndarray:
    n = min(n, len(scores))
    candidate_indices = np.argpartition(-scores, n - 1)[:n]
    return candidate_indices[np.argsort(-scores[candidate_indices])]
