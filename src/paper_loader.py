import json
from functools import lru_cache
from pathlib import Path

from .validation import validate

ROOT = Path(__file__).resolve().parents[1]


def jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, 1):
            if line.strip():
                try:
                    yield line_number, json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"{path}:{line_number}: {exc}") from exc


def load_records(path, kind, key="instance_id"):
    records = {}
    for line_number, record in jsonl(path):
        location = f"{path}:{line_number}"
        validate(kind, record, location)
        identity = record[key]
        if identity in records:
            raise ValueError(f"{location}: duplicate {key}: {identity}")
        records[identity] = record
    return records


@lru_cache(maxsize=24)
def load_paper(path):
    path = ROOT / Path(path)
    with path.open(encoding="utf-8-sig") as file:
        paper = json.load(file)
    validate("paper", paper, str(path))
    ids = [block["bid"] for block in paper["blocks"]]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate bid")
    return paper


def paper_for(record):
    paper = load_paper(record["article_path"])
    if paper["paper_id"] != record["paper_id"]:
        raise ValueError(f"{record['instance_id']}: paper_id differs from article_path")
    return paper


def write_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
