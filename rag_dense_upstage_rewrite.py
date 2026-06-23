import argparse
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from tqdm import tqdm

from dense_retrieval import DenseRetriever, load_or_build_doc_embeddings, top_indices
from rag_shared import (
    BASE_DIR,
    DATA_DIR,
    load_documents,
    load_eval,
    should_skip_search,
    write_jsonl,
    write_scores_csv,
)

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


USE_UPSTAGE_API = os.getenv("USE_UPSTAGE_API", "0").lower() in {"1", "true", "yes", "y"}
UPSTAGE_API_KEY = os.getenv("UPSTAGE_API_KEY")
UPSTAGE_API_BASE_URL = os.getenv("UPSTAGE_API_BASE_URL", "https://api.upstage.ai/v1")
UPSTAGE_MODEL = os.getenv("UPSTAGE_MODEL", "solar-pro3")
UPSTAGE_REASONING_EFFORT = os.getenv("UPSTAGE_REASONING_EFFORT", "").strip()
REWRITE_ONLY_MULTI_TURN = os.getenv("REWRITE_ONLY_MULTI_TURN", "1").lower() in {"1", "true", "yes", "y"}

client = (
    OpenAI(api_key=UPSTAGE_API_KEY, base_url=UPSTAGE_API_BASE_URL)
    if USE_UPSTAGE_API and UPSTAGE_API_KEY and OpenAI
    else None
)


def safe_model_name(model_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", model_name).strip("_").lower()


def create_chat_completion(**kwargs):
    if UPSTAGE_REASONING_EFFORT:
        kwargs["extra_body"] = {
            **kwargs.get("extra_body", {}),
            "reasoning_effort": UPSTAGE_REASONING_EFFORT,
        }
    return client.chat.completions.create(**kwargs)


def fallback_standalone_query(messages: Sequence[Dict]) -> str:
    user_messages = [msg["content"] for msg in messages if msg.get("role") == "user"]
    return " ".join(user_messages).strip()


def should_rewrite_with_llm(messages: Sequence[Dict]) -> bool:
    if client is None:
        return False
    if not REWRITE_ONLY_MULTI_TURN:
        return True
    user_turns = [msg for msg in messages if msg.get("role") == "user"]
    return len(user_turns) > 1


def parse_json_object(text: str) -> Dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def rewrite_standalone_query(messages: Sequence[Dict]) -> str:
    fallback_query = fallback_standalone_query(messages)
    if not should_rewrite_with_llm(messages):
        return fallback_query

    # sparse 실험에서 효과가 있었던 설정을 dense에도 그대로 적용합니다.
    # LLM은 검색 여부를 결정하지 않고, query embedding에 들어갈 문장만 명확하게 만듭니다.
    prompt = (
        "다음 대화에서 검색엔진에 넣을 standalone_query만 만들어라.\n"
        "규칙:\n"
        "- 검색 필요 여부를 판단하지 마라.\n"
        "- 답변하지 마라.\n"
        "- 원래 질문의 핵심 명사, 고유명사, 과학/상식 용어를 보존하라.\n"
        "- 이전 문맥이 필요한 지시어(그 이유, 이렇게, 여기 등)는 구체적인 대상으로 바꿔라.\n"
        "- JSON만 출력하라. 형식: {\"standalone_query\": \"...\"}\n\n"
        f"대화:\n{json.dumps(list(messages), ensure_ascii=False)}"
    )
    try:
        result = create_chat_completion(
            model=UPSTAGE_MODEL,
            messages=[
                {"role": "system", "content": "너는 한국어 검색 쿼리 재작성기다."},
                {"role": "user", "content": prompt},
            ],
            temperature=0,
            timeout=15,
        )
        content = result.choices[0].message.content or ""
        rewritten = parse_json_object(content).get("standalone_query", "").strip()
        return rewritten or fallback_query
    except Exception as exc:
        print(f"LLM query rewrite failed; using fallback query: {type(exc).__name__}: {exc}")
        return fallback_query


def build_rewritten_queries(eval_rows: Sequence[Dict]) -> List[str]:
    rewritten_queries = []
    for row in tqdm(eval_rows, desc="standalone_query 생성"):
        rewritten_queries.append(rewrite_standalone_query(row["msg"]))
    return rewritten_queries


def build_outputs(
    eval_rows: Sequence[Dict],
    standalone_queries: Sequence[str],
    doc_ids: Sequence[str],
    doc_contents: Sequence[str],
    query_embeddings: np.ndarray,
    doc_embeddings: np.ndarray,
    top_k: int,
    voting_n: int,
    score_n: int,
    search_all: bool,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    submission_rows, score_rows, voting_rows = [], [], []
    doc_id_to_content = dict(zip(doc_ids, doc_contents))
    similarities = query_embeddings @ doc_embeddings.T

    for query_idx, (eval_row, standalone_query) in enumerate(
        tqdm(zip(eval_rows, standalone_queries), desc="결과 생성", total=len(eval_rows))
    ):
        eval_id = eval_row["eval_id"]

        if not search_all and should_skip_search(standalone_query):
            submission_rows.append(
                {
                    "eval_id": eval_id,
                    "standalone_query": standalone_query,
                    "topk": [],
                    "answer": "일상 대화로 판단되어 검색을 수행하지 않았습니다.",
                    "references": [],
                }
            )
            continue

        sorted_indices = top_indices(similarities[query_idx], max(top_k, voting_n, score_n))
        top_k_indices = sorted_indices[:top_k]
        topk = [doc_ids[i] for i in top_k_indices]
        references = [
            {
                "score": float(similarities[query_idx, i]),
                "content": doc_id_to_content[doc_ids[i]],
            }
            for i in top_k_indices
        ]
        submission_rows.append(
            {
                "eval_id": eval_id,
                "standalone_query": standalone_query,
                "topk": topk,
                # dense retriever 비교 실험이므로 생성 답변 대신 top1 reference를 넣습니다.
                "answer": references[0]["content"] if references else "",
                "references": references,
            }
        )

        for rank, doc_index in enumerate(sorted_indices[:score_n], start=1):
            score_rows.append(
                {
                    "eval_id": eval_id,
                    "query": standalone_query,
                    "doc_id": doc_ids[doc_index],
                    "score": float(similarities[query_idx, doc_index]),
                    "rank": rank,
                }
            )

        for rank, doc_index in enumerate(sorted_indices[:voting_n], start=1):
            voting_rows.append(
                {
                    "eval_id": eval_id,
                    "item_id": doc_ids[doc_index],
                    "rank": rank,
                    "cosine_similarity": float(similarities[query_idx, doc_index]),
                }
            )

    return submission_rows, score_rows, voting_rows


def parse_args() -> argparse.Namespace:
    default_model = os.getenv("DENSE_MODEL", "Qwen/Qwen3-Embedding-8B")
    parser = argparse.ArgumentParser(description="Dense retrieval with Upstage standalone-query rewrite")
    parser.add_argument("--model-name", default=default_model)
    parser.add_argument("--documents-path", type=Path, default=DATA_DIR / "documents.jsonl")
    parser.add_argument("--eval-path", type=Path, default=DATA_DIR / "eval.jsonl")
    parser.add_argument("--output-path", type=Path, default=BASE_DIR / "results/dense_upstage_rewrite_submission.jsonl")
    parser.add_argument("--scores-path", type=Path, default=BASE_DIR / "results/dense_upstage_rewrite_scores.csv")
    parser.add_argument("--doc-embeddings-path", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=int(os.getenv("TOP_K", "3")))
    parser.add_argument("--voting-n", type=int, default=int(os.getenv("VOTING_N", "500")))
    parser.add_argument("--score-n", type=int, default=int(os.getenv("SCORE_N", "10")))
    parser.add_argument("--batch-size", type=int, default=int(os.getenv("DENSE_BATCH_SIZE", "16")))
    parser.add_argument("--max-length", type=int, default=int(os.getenv("DENSE_MAX_LENGTH", "8192")))
    parser.add_argument("--recompute-doc-embeddings", action="store_true")
    parser.add_argument("--use-flash-attention", action="store_true")
    parser.add_argument(
        "--search-all",
        action="store_true",
        help="일반대화 필터를 끄고 모든 eval row에 대해 dense 검색합니다.",
    )
    args = parser.parse_args()
    if args.doc_embeddings_path is None:
        # rewrite는 query만 바꾸므로 문서 임베딩 캐시는 같은 dense 모델끼리 공유해도 됩니다.
        # 단, 모델이 바뀌면 반드시 다른 캐시를 써야 하므로 args.model_name 기준으로 경로를 정합니다.
        args.doc_embeddings_path = BASE_DIR / f"results/doc_embeddings_{safe_model_name(args.model_name)}.npy"
    return args


def main() -> None:
    args = parse_args()
    args.output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"model_name = {args.model_name}")
    print(f"documents_path = {args.documents_path}")
    print(f"eval_path = {args.eval_path}")
    print(f"output_path = {args.output_path}")
    print(f"use_upstage_rewrite = {client is not None}")

    doc_ids, doc_contents = load_documents(args.documents_path)
    eval_rows = load_eval(args.eval_path)
    standalone_queries = build_rewritten_queries(eval_rows)

    retriever = DenseRetriever(
        model_name=args.model_name,
        max_length=args.max_length,
        use_flash_attention=args.use_flash_attention,
    )
    doc_embeddings = load_or_build_doc_embeddings(
        retriever=retriever,
        doc_contents=doc_contents,
        cache_path=args.doc_embeddings_path,
        batch_size=args.batch_size,
        recompute=args.recompute_doc_embeddings,
    )
    query_embeddings = retriever.encode_queries(standalone_queries, batch_size=args.batch_size)

    submission_rows, score_rows, voting_rows = build_outputs(
        eval_rows=eval_rows,
        standalone_queries=standalone_queries,
        doc_ids=doc_ids,
        doc_contents=doc_contents,
        query_embeddings=query_embeddings,
        doc_embeddings=doc_embeddings,
        top_k=args.top_k,
        voting_n=args.voting_n,
        score_n=args.score_n,
        search_all=args.search_all,
    )

    voting_path = args.output_path.with_name(args.output_path.stem + "_voting.jsonl")
    write_jsonl(args.output_path, submission_rows)
    write_scores_csv(args.scores_path, score_rows)
    write_jsonl(voting_path, voting_rows)

    print(f"제출 파일: {args.output_path} ({len(submission_rows):,} rows)")
    print(f"점수 확인 파일: {args.scores_path} ({len(score_rows):,} rows)")
    print(f"voting 파일: {voting_path} ({len(voting_rows):,} rows)")


if __name__ == "__main__":
    main()
