import math
import re
from collections import Counter, defaultdict
from typing import Dict, List, Sequence

from tqdm import tqdm


_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[가-힣]+")


def tokenize_sparse(text: str, token_mode: str = "mixed") -> List[str]:
    """BM25용 간단 tokenizer.

    한국어 과학 문서에서는 띄어쓰기 단어만 쓰면 음절/용어 변형에 약하고,
    char ngram만 쓰면 너무 흔한 조각이 많아져서 두 신호를 섞어 사용합니다.
    """
    tokens: List[str] = []
    for match in _TOKEN_RE.findall(text.lower()):
        if not match:
            continue
        is_hangul = bool(re.fullmatch(r"[가-힣]+", match))

        if token_mode in {"word", "mixed"} and len(match) >= 2:
            tokens.append(match)

        if is_hangul and token_mode in {"char_ngram", "mixed"}:
            # 2/3-gram은 용어 변형과 조사 차이를 어느 정도 흡수합니다.
            for n in (2, 3):
                if len(match) >= n:
                    tokens.extend(match[i : i + n] for i in range(len(match) - n + 1))

    return tokens


class SparseBM25Retriever:
    def __init__(
        self,
        documents: Sequence[str],
        token_mode: str = "mixed",
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.token_mode = token_mode
        self.k1 = k1
        self.b = b
        self.num_docs = len(documents)
        self.doc_lens: List[int] = []
        self.postings: Dict[str, List[tuple[int, int]]] = defaultdict(list)
        self.idf: Dict[str, float] = {}

        print(f"sparse_retriever = bm25_local_{token_mode}")
        tokenized_docs = []
        for doc in tqdm(documents, desc="Sparse BM25 색인"):
            tokens = tokenize_sparse(doc, token_mode=token_mode)
            tokenized_docs.append(tokens)
            self.doc_lens.append(len(tokens) or 1)

        self.avg_doc_len = sum(self.doc_lens) / max(1, len(self.doc_lens))
        doc_freq: Counter[str] = Counter()
        for doc_index, tokens in enumerate(tokenized_docs):
            counts = Counter(tokens)
            for token, tf in counts.items():
                self.postings[token].append((doc_index, tf))
                doc_freq[token] += 1

        for token, df in doc_freq.items():
            self.idf[token] = math.log(1.0 + (self.num_docs - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_n: int, min_score: float = 0.0) -> List[Dict]:
        query_counts = Counter(tokenize_sparse(query, token_mode=self.token_mode))
        scores: Dict[int, float] = defaultdict(float)

        for token, qtf in query_counts.items():
            postings = self.postings.get(token)
            if not postings:
                continue
            idf = self.idf[token]
            qtf_weight = min(float(qtf), 3.0)
            for doc_index, tf in postings:
                doc_len = self.doc_lens[doc_index]
                denom = tf + self.k1 * (1.0 - self.b + self.b * doc_len / self.avg_doc_len)
                scores[doc_index] += idf * ((tf * (self.k1 + 1.0)) / denom) * qtf_weight

        ranked = [
            (doc_index, score)
            for doc_index, score in scores.items()
            if score > min_score
        ]
        ranked.sort(key=lambda item: (-item[1], item[0]))
        return [
            {
                "doc_index": int(doc_index),
                "sparse_score": float(score),
                "sparse_rank": rank,
            }
            for rank, (doc_index, score) in enumerate(ranked[:top_n], start=1)
        ]

    def search_many(
        self,
        queries: Sequence[str],
        top_n: int,
        min_score: float = 0.0,
    ) -> List[List[Dict]]:
        return [
            self.search(query, top_n=top_n, min_score=min_score)
            for query in tqdm(queries, desc="Sparse BM25 검색")
        ]
