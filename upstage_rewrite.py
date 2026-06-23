import json
import os
import re
from typing import Dict, List, Sequence

from tqdm import tqdm

from rag_shared import fallback_standalone_query, str_to_bool

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


USE_UPSTAGE_API = str_to_bool(os.getenv("USE_UPSTAGE_API", "0"))
UPSTAGE_API_KEY = os.getenv("UPSTAGE_API_KEY")
UPSTAGE_API_BASE_URL = os.getenv("UPSTAGE_API_BASE_URL", "https://api.upstage.ai/v1")
UPSTAGE_MODEL = os.getenv("UPSTAGE_MODEL", "solar-pro3")
UPSTAGE_REASONING_EFFORT = os.getenv("UPSTAGE_REASONING_EFFORT", "").strip()
REWRITE_ONLY_MULTI_TURN = str_to_bool(os.getenv("REWRITE_ONLY_MULTI_TURN", "1"))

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


def should_rewrite_with_llm(messages: Sequence[Dict]) -> bool:
    if client is None:
        return False
    if not REWRITE_ONLY_MULTI_TURN:
        return True
    user_turns = [msg for msg in messages if msg.get("role") == "user"]
    return len(user_turns) > 1


def parse_json_object(text: str) -> Dict:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?", "", cleaned).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def rewrite_standalone_query(messages: Sequence[Dict]) -> str:
    fallback_query = fallback_standalone_query(messages)
    if not should_rewrite_with_llm(messages):
        return fallback_query

    # LLM은 검색 여부를 결정하지 않고, 검색용 standalone query만 만듭니다.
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
