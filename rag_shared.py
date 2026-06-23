import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from tqdm import tqdm


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"


def str_to_bool(value: str) -> bool:
    return value.lower() in {"1", "true", "yes", "y"}


def safe_model_name(model_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", model_name).strip("_").lower()


def load_documents(path: Path) -> Tuple[List[str], List[str]]:
    doc_ids, doc_contents = [], []
    with path.open("r", encoding="utf-8") as f:
        for line in tqdm(f, desc="문서 로딩"):
            doc = json.loads(line)
            doc_ids.append(doc.get("docid") or doc.get("doc_id"))
            doc_contents.append(doc["content"])
    return doc_ids, doc_contents


def load_eval(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def fallback_standalone_query(messages: Sequence[Dict]) -> str:
    user_messages = [msg["content"] for msg in messages if msg.get("role") == "user"]
    return " ".join(user_messages).strip()


def should_skip_search(query: str) -> bool:
    normalized = query.replace(" ", "")
    for mark in ["?", "!", ".", ",", "…", "~"]:
        normalized = normalized.replace(mark, "")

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
        "모르는것",
        "그만얘기",
    ]
    casual_exact = {
        "요새너무힘들다",
        "요새너무힘드네",
        "너무힘들다",
        "힘들다",
        "힘드네",
    }

    # 검색 제외는 high precision으로 유지합니다.
    # 과학 질문을 topk=[]로 잘못 보내면 해당 row AP가 0이 되기 때문입니다.
    return normalized in casual_exact or any(pattern in normalized for pattern in casual_patterns)


def write_jsonl(path: Path, rows: Sequence[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_scores_csv(path: Path, rows: Sequence[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["eval_id", "query", "doc_id", "score", "rank"])
        writer.writeheader()
        writer.writerows(rows)
