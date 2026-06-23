from typing import Dict, List, Sequence, Tuple

import numpy as np
from tqdm import tqdm

from dense_retrieval import top_indices
from rag_shared import should_skip_search


def _variant_texts(row: Dict) -> List[Tuple[str, str]]:
    variants: List[Tuple[str, str]] = []
    hyde_query = row.get("hyde_query") or ""
    if hyde_query.strip():
        variants.append(("hyde", hyde_query.strip()))
    for idx, query in enumerate(row.get("expanded_queries") or [], start=1):
        if query and query.strip():
            variants.append((f"qe{idx}", query.strip()))
    return variants


def flatten_expansion_queries(
    eval_rows: Sequence[Dict],
    standalone_queries: Sequence[str],
    hyde_qe_rows: Sequence[Dict],
    search_all: bool,
) -> Tuple[List[str], List[Dict]]:
    flat_queries: List[str] = []
    meta_rows: List[Dict] = []

    for query_idx, (eval_row, standalone_query, hyde_qe_row) in enumerate(
        zip(eval_rows, standalone_queries, hyde_qe_rows)
    ):
        if not search_all and should_skip_search(standalone_query):
            continue
        for source, text in _variant_texts(hyde_qe_row):
            flat_queries.append(text)
            meta_rows.append(
                {
                    "query_idx": query_idx,
                    "eval_id": eval_row["eval_id"],
                    "source": source,
                    "text": text,
                }
            )
    return flat_queries, meta_rows


def _upsert_candidate(
    doc_map: Dict[int, Dict],
    doc_index: int,
    source: str,
    dense_score: float,
    dense_rank: int,
    original_candidate_n: int,
    matched_text: str,
) -> None:
    if doc_index not in doc_map:
        doc_map[doc_index] = {
            "doc_index": doc_index,
            "dense_score": dense_score,
            "dense_rank": dense_rank if source == "original" else original_candidate_n + dense_rank,
            "candidate_sources": [source],
            "candidate_source": source,
            "original_dense_score": None,
            "original_dense_rank": None,
            "expansion_dense_score": None,
            "expansion_dense_rank": None,
            "expanded_rank": None,
            "match_type": source,
            "matched_text": matched_text,
        }

    item = doc_map[doc_index]
    if source not in item["candidate_sources"]:
        item["candidate_sources"].append(source)

    if dense_score > item["dense_score"]:
        item["dense_score"] = dense_score
        item["matched_text"] = matched_text
        item["match_type"] = source

    if source == "original":
        item["original_dense_score"] = dense_score
        item["original_dense_rank"] = dense_rank
        item["dense_rank"] = min(item["dense_rank"], dense_rank)
    else:
        if item["expansion_dense_score"] is None or dense_score > item["expansion_dense_score"]:
            item["expansion_dense_score"] = dense_score
            item["expansion_dense_rank"] = dense_rank
            item["expanded_rank"] = dense_rank

    if "original" in item["candidate_sources"] and len(item["candidate_sources"]) > 1:
        item["candidate_source"] = "original+expanded"
    elif "original" in item["candidate_sources"]:
        item["candidate_source"] = "original"
    else:
        item["candidate_source"] = "expanded"


def build_original_expansion_union_candidates(
    eval_rows: Sequence[Dict],
    standalone_queries: Sequence[str],
    original_query_embeddings: np.ndarray,
    expansion_query_embeddings: np.ndarray,
    expansion_meta_rows: Sequence[Dict],
    doc_embeddings: np.ndarray,
    original_candidate_n: int,
    expansion_candidate_n: int,
    max_candidates: int,
    search_all: bool,
) -> List[List[Dict]]:
    if original_query_embeddings.shape[1] != doc_embeddings.shape[1]:
        raise ValueError(
            "original query/document embedding dimension mismatch: "
            f"query={original_query_embeddings.shape}, doc={doc_embeddings.shape}"
        )
    if len(expansion_query_embeddings) and expansion_query_embeddings.shape[1] != doc_embeddings.shape[1]:
        raise ValueError(
            "expansion query/document embedding dimension mismatch: "
            f"query={expansion_query_embeddings.shape}, doc={doc_embeddings.shape}"
        )

    original_similarities = original_query_embeddings @ doc_embeddings.T
    expansion_similarities = (
        expansion_query_embeddings @ doc_embeddings.T
        if len(expansion_query_embeddings)
        else np.empty((0, doc_embeddings.shape[0]), dtype=np.float32)
    )

    expansion_by_query: Dict[int, List[Tuple[Dict, np.ndarray]]] = {}
    for row_idx, meta_row in enumerate(expansion_meta_rows):
        expansion_by_query.setdefault(meta_row["query_idx"], []).append(
            (meta_row, expansion_similarities[row_idx])
        )

    all_candidates: List[List[Dict]] = []
    for query_idx, (eval_row, standalone_query) in enumerate(
        tqdm(zip(eval_rows, standalone_queries), total=len(eval_rows), desc="HyDE/QE 후보 union")
    ):
        if not search_all and should_skip_search(standalone_query):
            all_candidates.append([])
            continue

        doc_map: Dict[int, Dict] = {}
        original_top = top_indices(original_similarities[query_idx], original_candidate_n)
        for dense_rank, doc_index in enumerate(original_top, start=1):
            _upsert_candidate(
                doc_map=doc_map,
                doc_index=int(doc_index),
                source="original",
                dense_score=float(original_similarities[query_idx, doc_index]),
                dense_rank=dense_rank,
                original_candidate_n=original_candidate_n,
                matched_text=standalone_query,
            )

        for meta_row, scores in expansion_by_query.get(query_idx, []):
            expansion_top = top_indices(scores, expansion_candidate_n)
            for dense_rank, doc_index in enumerate(expansion_top, start=1):
                _upsert_candidate(
                    doc_map=doc_map,
                    doc_index=int(doc_index),
                    source=meta_row["source"],
                    dense_score=float(scores[doc_index]),
                    dense_rank=dense_rank,
                    original_candidate_n=original_candidate_n,
                    matched_text=meta_row["text"],
                )

        candidates = list(doc_map.values())
        candidates.sort(
            key=lambda item: (
                item["original_dense_rank"] is None,
                item["dense_rank"],
                -(item["expansion_dense_score"] or -1e9),
            )
        )
        if max_candidates > 0:
            candidates = candidates[:max_candidates]
        all_candidates.append(candidates)

    return all_candidates


def _source_summary(candidate_sources: Sequence[str]) -> str:
    ordered = [
        source
        for source in ("original", "expanded", "sparse")
        if source in candidate_sources
    ]
    if not ordered:
        return "unknown"
    return "+".join(ordered)


def add_sparse_union_candidates(
    candidates_by_query: Sequence[Sequence[Dict]],
    sparse_hits_by_query: Sequence[Sequence[Dict]],
    original_candidate_n: int,
    expansion_candidate_n: int,
    sparse_candidate_n: int,
    max_candidates: int,
    sparse_fusion_mode: str = "weighted",
    dense_weight: float = 0.7,
    sparse_weight: float = 0.3,
) -> List[List[Dict]]:
    """Dense/HyDE-QE 후보에 sparse 후보를 추가합니다.

    기본값은 팀원 T1 설정에 맞춰 dense 70%, sparse 30%의 query-local
    normalized score로 후보 pool을 자릅니다. `route` 모드는 과거 실험처럼
    original, sparse, expansion route 순으로 후보를 보존합니다.
    """
    if sparse_fusion_mode not in {"weighted", "route"}:
        raise ValueError("sparse_fusion_mode must be either 'weighted' or 'route'")

    all_candidates: List[List[Dict]] = []
    for base_candidates, sparse_hits in tqdm(
        zip(candidates_by_query, sparse_hits_by_query),
        total=len(candidates_by_query),
        desc="Sparse 후보 union",
    ):
        # Skip 대상 query는 dense/HyDE-QE 단계에서 빈 후보로 표시된다.
        # sparse 보강이 이 row를 다시 검색 대상으로 되살리면 최종 MAP skip rule이 깨진다.
        if not base_candidates:
            all_candidates.append([])
            continue

        doc_map: Dict[int, Dict] = {}
        for item in base_candidates:
            copied = dict(item)
            sources = list(copied.get("candidate_sources") or [])
            if not sources:
                source = copied.get("candidate_source") or copied.get("match_type") or "original"
                sources = ["expanded" if source != "original" else "original"]
            if any(source != "original" for source in sources) and "expanded" not in sources:
                sources.append("expanded")
            copied["candidate_sources"] = sources
            copied["candidate_source"] = _source_summary(sources)
            copied.setdefault("sparse_score", None)
            copied.setdefault("sparse_rank", None)
            doc_map[int(copied["doc_index"])] = copied

        for hit in sparse_hits:
            doc_index = int(hit["doc_index"])
            sparse_score = float(hit["sparse_score"])
            sparse_rank = int(hit["sparse_rank"])
            if doc_index in doc_map:
                item = doc_map[doc_index]
                sources = list(item.get("candidate_sources") or [])
                if "sparse" not in sources:
                    sources.append("sparse")
                item["candidate_sources"] = sources
                item["candidate_source"] = _source_summary(sources)
                item["sparse_score"] = sparse_score
                item["sparse_rank"] = sparse_rank
                if item.get("matched_text") is None and item.get("match_type") is None:
                    item["match_type"] = "sparse"
                continue

            doc_map[doc_index] = {
                "doc_index": doc_index,
                # Reranker가 최종 score를 만들기 전까지 sparse-only 후보도
                # 동일한 candidate schema를 만족해야 합니다.
                "dense_score": sparse_score,
                "dense_rank": original_candidate_n + expansion_candidate_n + sparse_rank,
                "candidate_sources": ["sparse"],
                "candidate_source": "sparse",
                "original_dense_score": None,
                "original_dense_rank": None,
                "expansion_dense_score": None,
                "expansion_dense_rank": None,
                "expanded_rank": None,
                "sparse_score": sparse_score,
                "sparse_rank": sparse_rank,
                "match_type": "sparse",
                "matched_text": None,
            }

        def route_sort_key(item: Dict) -> tuple:
            original_rank = item.get("original_dense_rank")
            sparse_rank = item.get("sparse_rank")
            expansion_rank = item.get("expansion_dense_rank")
            if original_rank is not None:
                return (0, original_rank)
            if sparse_rank is not None:
                return (1, sparse_rank)
            if expansion_rank is not None:
                return (2, expansion_rank)
            return (3, item.get("dense_rank", 10**9))

        candidates = list(doc_map.values())
        if sparse_fusion_mode == "weighted":
            dense_values = {
                int(item["doc_index"]): float(item["dense_score"])
                for item in candidates
                if item.get("candidate_source") != "sparse" and item.get("dense_score") is not None
            }
            sparse_values = {
                int(item["doc_index"]): float(item["sparse_score"])
                for item in candidates
                if item.get("sparse_score") is not None
            }

            def normalize(values: Dict[int, float]) -> Dict[int, float]:
                if not values:
                    return {}
                min_value = min(values.values())
                max_value = max(values.values())
                if max_value == min_value:
                    return {key: 1.0 for key in values}
                scale = max_value - min_value
                return {key: (value - min_value) / scale for key, value in values.items()}

            dense_norm = normalize(dense_values)
            sparse_norm = normalize(sparse_values)
            for item in candidates:
                doc_index = int(item["doc_index"])
                item["hybrid_dense_norm"] = float(dense_norm.get(doc_index, 0.0))
                item["hybrid_sparse_norm"] = float(sparse_norm.get(doc_index, 0.0))
                item["hybrid_candidate_score"] = (
                    dense_weight * item["hybrid_dense_norm"]
                    + sparse_weight * item["hybrid_sparse_norm"]
                )
            candidates.sort(
                key=lambda item: (
                    -item["hybrid_candidate_score"],
                    route_sort_key(item),
                    int(item["doc_index"]),
                )
            )
        else:
            candidates.sort(key=route_sort_key)

        if max_candidates > 0:
            candidates = candidates[:max_candidates]
        all_candidates.append(candidates)

    return all_candidates
