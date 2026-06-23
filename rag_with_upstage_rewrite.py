import json
import os
import re
from pathlib import Path
from typing import Dict, List, Sequence

from elasticsearch import Elasticsearch, helpers

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


BASE_DIR = Path(__file__).resolve().parent
HOME_DIR = BASE_DIR.parent
DATA_DIR = HOME_DIR / "data"

# 이 스크립트는 target repo에 있지만 Elasticsearch 설치물은 baseline 폴더에 있습니다.
# ES_HOME을 바꾸면 다른 Elasticsearch 설치 경로도 그대로 재사용할 수 있습니다.
ES_HOME = Path(os.getenv("ES_HOME", str(HOME_DIR / "baseline/elasticsearch-8.8.0")))
INDEX_NAME = os.getenv("ES_INDEX_NAME", "aistages_sparse_rewrite")

es_username = os.getenv("ELASTIC_USERNAME", "elastic")
es_password = os.getenv("ELASTIC_PASSWORD")
if not es_password:
    raise RuntimeError("ELASTIC_PASSWORD 환경변수가 필요합니다. /data/ephemeral/home/.env를 source 해주세요.")

es = Elasticsearch(
    ["https://localhost:9200"],
    basic_auth=(es_username, es_password),
    ca_certs=str(ES_HOME / "config/certs/http_ca.crt"),
    request_timeout=60,
    retry_on_timeout=True,
    max_retries=3,
)


def create_es_index(index: str, settings: Dict, mappings: Dict) -> None:
    es_client = es.options(request_timeout=120)
    if es_client.indices.exists(index=index):
        es_client.indices.delete(index=index)
    es_client.indices.create(index=index, settings=settings, mappings=mappings, wait_for_active_shards="1")
    es_client.cluster.health(index=index, wait_for_status="yellow", timeout="60s")


def bulk_add(index: str, docs: Sequence[Dict]) -> None:
    actions = [{"_index": index, "_source": doc} for doc in docs]
    helpers.bulk(es.options(request_timeout=120), actions)


def sparse_retrieve(query_str: str, size: int) -> Dict:
    query = {
        "match": {
            "content": {
                "query": query_str,
            }
        }
    }
    return es.search(index=INDEX_NAME, query=query, size=size, sort="_score")


settings = {
    "number_of_shards": 1,
    "number_of_replicas": 0,
    "analysis": {
        "analyzer": {
            "nori": {
                "type": "custom",
                "tokenizer": "nori_tokenizer",
                "decompound_mode": "mixed",
                "filter": ["nori_posfilter"],
            }
        },
        "filter": {
            "nori_posfilter": {
                "type": "nori_part_of_speech",
                # BM25/nori 검색에 덜 도움이 되는 조사/어미류를 줄여 핵심 명사와 용어를 더 보이게 합니다.
                "stoptags": ["E", "J", "SC", "SE", "SF", "VCN", "VCP", "VX"],
            }
        },
    },
}

mappings = {
    "properties": {
        "docid": {"type": "keyword"},
        "content": {"type": "text", "analyzer": "nori"},
        "src": {"type": "keyword"},
    }
}


USE_UPSTAGE_API = os.getenv("USE_UPSTAGE_API", "0").lower() in {"1", "true", "yes", "y"}
UPSTAGE_API_KEY = os.getenv("UPSTAGE_API_KEY")
UPSTAGE_API_BASE_URL = os.getenv("UPSTAGE_API_BASE_URL", "https://api.upstage.ai/v1")
UPSTAGE_MODEL = os.getenv("UPSTAGE_MODEL", "solar-pro3")
UPSTAGE_REASONING_EFFORT = os.getenv("UPSTAGE_REASONING_EFFORT", "").strip()
REWRITE_ONLY_MULTI_TURN = os.getenv("REWRITE_ONLY_MULTI_TURN", "1").lower() in {"1", "true", "yes", "y"}
USE_UPSTAGE_ANSWER = os.getenv("USE_UPSTAGE_ANSWER", "0").lower() in {"1", "true", "yes", "y"}

client = (
    OpenAI(api_key=UPSTAGE_API_KEY, base_url=UPSTAGE_API_BASE_URL)
    if USE_UPSTAGE_API and UPSTAGE_API_KEY and OpenAI
    else None
)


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

    # LLM은 검색 여부를 결정하지 않습니다.
    # 역할을 "멀티턴 대화를 검색용 단일 질문으로 압축"하는 데만 제한합니다.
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


def should_skip_search(query: str) -> bool:
    normalized = query.replace(" ", "")
    casual_patterns = [
        "안녕",
        "반가",
        "고마",
        "기분이좋",
        "즐거웠",
        "신나",
        "우울",
        "힘드",
        "너는누구",
        "너는뭐",
        "너뭘잘해",
        "너잘하는게",
        "똑똑",
    ]
    # 검색 제외는 rule로만 보수적으로 수행합니다.
    # LLM에게 제외 판단을 맡기면 corpus를 모르는 상태에서 topk=[]를 만들 수 있어 MAP 리스크가 큽니다.
    return any(pattern in normalized for pattern in casual_patterns)


def generate_answer_with_upstage(messages: Sequence[Dict], retrieved_context: Sequence[str]) -> str:
    if client is None or not USE_UPSTAGE_ANSWER or not retrieved_context:
        return retrieved_context[0] if retrieved_context else ""

    prompt_messages = [
        {
            "role": "system",
            "content": (
                "너는 과학 상식 전문가다. 사용자의 대화와 주어진 Reference만 활용해서 "
                "간결하게 한국어로 답변하라. Reference로 답할 수 없으면 정보가 부족하다고 말하라."
            ),
        },
        *messages,
        {
            "role": "assistant",
            "content": "Reference:\n" + json.dumps(list(retrieved_context), ensure_ascii=False),
        },
    ]
    try:
        result = create_chat_completion(
            model=UPSTAGE_MODEL,
            messages=prompt_messages,
            temperature=0,
            timeout=30,
        )
        return result.choices[0].message.content or ""
    except Exception as exc:
        print(f"LLM answer generation failed; using top1 reference: {type(exc).__name__}: {exc}")
        return retrieved_context[0]


def answer_question(messages: Sequence[Dict]) -> Dict:
    response = {"standalone_query": "", "topk": [], "references": [], "answer": ""}
    standalone_query = rewrite_standalone_query(messages)
    response["standalone_query"] = standalone_query

    if not standalone_query or should_skip_search(standalone_query):
        response["answer"] = "일상 대화로 판단되어 검색을 수행하지 않았습니다."
        return response

    # LLM이 검색 여부를 판단하지 않으므로, skip rule에 걸리지 않으면 항상 ES sparse 검색을 수행합니다.
    search_result = sparse_retrieve(standalone_query, 3)
    retrieved_context = []
    for result in search_result["hits"]["hits"]:
        content = result["_source"]["content"]
        retrieved_context.append(content)
        response["topk"].append(result["_source"]["docid"])
        response["references"].append({"score": result["_score"], "content": content})

    response["answer"] = generate_answer_with_upstage(messages, retrieved_context)
    return response


def eval_rag(eval_filename: Path, output_filename: Path) -> None:
    output_filename.parent.mkdir(parents=True, exist_ok=True)
    with eval_filename.open("r", encoding="utf-8") as f, output_filename.open("w", encoding="utf-8") as out:
        for idx, line in enumerate(f):
            row = json.loads(line)
            print(f'Test {idx}\nQuestion: {row["msg"]}')
            response = answer_question(row["msg"])
            print(f'Answer: {response["answer"]}\n')

            output = {
                "eval_id": row["eval_id"],
                "standalone_query": response["standalone_query"],
                "topk": response["topk"],
                "answer": response["answer"],
                "references": response["references"],
            }
            out.write(json.dumps(output, ensure_ascii=False) + "\n")


def main() -> None:
    print(es.info())

    documents_path = Path(os.getenv("DOCUMENTS_FILENAME", str(DATA_DIR / "documents.jsonl")))
    eval_filename = Path(os.getenv("EVAL_FILENAME", str(DATA_DIR / "eval.jsonl")))
    output_filename = Path(
        os.getenv("OUTPUT_FILENAME", str(BASE_DIR / "results/upstage_rewrite_submission.jsonl"))
    )

    create_es_index(INDEX_NAME, settings, mappings)
    with documents_path.open("r", encoding="utf-8") as f:
        docs = [json.loads(line) for line in f]
    bulk_add(INDEX_NAME, docs)
    print(f"Indexed {len(docs):,} documents into {INDEX_NAME}")

    eval_rag(eval_filename, output_filename)


if __name__ == "__main__":
    main()
