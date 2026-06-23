from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


class BgeDenseRetriever:
    def __init__(
        self,
        model_name: str,
        max_length: int,
        pooling: str,
        query_instruction: str,
        use_flash_attention: bool,
    ) -> None:
        print(f"bge_embedding_model_name = {model_name}")
        self.model_name = model_name
        self.max_length = max_length
        self.pooling = pooling
        self.query_instruction = query_instruction

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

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

    def _pool(self, last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.pooling == "cls":
            return last_hidden_state[:, 0]
        if self.pooling == "mean":
            mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)
            summed = (last_hidden_state * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1e-9)
            return summed / counts
        raise ValueError(f"Unsupported pooling: {self.pooling}")

    def encode_texts(self, texts: Sequence[str], batch_size: int, desc: str) -> np.ndarray:
        embeddings = []
        batches = [texts[i : i + batch_size] for i in range(0, len(texts), batch_size)]

        for batch in tqdm(batches, desc=desc):
            encoded = self.tokenizer(
                list(batch),
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(self.input_device) for key, value in encoded.items()}

            with torch.no_grad():
                outputs = self.model(**encoded)
                pooled = self._pool(outputs.last_hidden_state, encoded["attention_mask"])
                # cosine similarity 검색을 위해 dense vector를 unit vector로 맞춥니다.
                pooled = F.normalize(pooled, p=2, dim=1)
                embeddings.append(pooled.cpu().float().numpy())

            if self.input_device.type == "cuda":
                torch.cuda.empty_cache()

        return np.vstack(embeddings)

    def encode_queries(self, queries: Sequence[str], batch_size: int) -> np.ndarray:
        if self.query_instruction:
            queries = [self.query_instruction + query for query in queries]
        return self.encode_texts(queries, batch_size=batch_size, desc="BGE 쿼리 임베딩")

    def encode_documents(self, documents: Sequence[str], batch_size: int) -> np.ndarray:
        return self.encode_texts(documents, batch_size=batch_size, desc="BGE 문서 임베딩")
