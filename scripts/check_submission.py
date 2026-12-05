import argparse
import sys
from collections import Counter
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.validate import cross_check
from src.paper_loader import load_records, paper_for

FILES = {
    "manual": ("annotation", "manual"), "llm_raw": ("prediction", None),
    "llm_corrected": ("annotation", "llm_corrected"), "agent_raw": ("prediction", None),
    "agent_corrected": ("annotation", "agent_corrected"), "reviews": ("review", None),
    "final_annotations": ("annotation", "final"),
}


def check(data_dir):
    inputs = load_records(data_dir / "inputs.jsonl", "input")
    sources = load_records(data_dir / "paper_sources.jsonl", "source", key="paper_id")
    counts = Counter(item["paper_id"] for item in inputs.values())
    problems = []
    if len(counts) < 2:
        problems.append("at least two papers need claims")
    for paper_id, count in counts.items():
        if count < 6:
            problems.append(f"{paper_id}: {count}/6 claims")
        if paper_id not in sources:
            problems.append(f"{paper_id}: source metadata is missing")
    for item in inputs.values():
        paper_for(item)
        if not item["claim"].get("source_location"):
            problems.append(f"{item['instance_id']}: source_location is missing")

    tables = {}
    for name, (kind, method) in FILES.items():
        path = data_dir / f"{name}.jsonl"
        if not path.is_file():
            problems.append(f"{path.name}: file is missing")
            continue
        records = load_records(path, kind)
        cross_check(kind, records, inputs)
        tables[name] = records
        missing = inputs.keys() - records.keys()
        if missing:
            problems.append(f"{path.name}: missing {', '.join(sorted(missing))}")
        for iid, record in records.items():
            if method and record["method"] != method:
                problems.append(f"{name}/{iid}: expected method {method}")
            if kind == "review" and (record["author_id"] == record["reviewer_id"] or not record["source_checked"]):
                problems.append(f"{name}/{iid}: requires independent verification of the original")
            if method == "final" and (
                record["review_status"] not in {"agreed", "resolved"}
                or not record["reviewer_id"] or record["reviewer_id"] == record["annotator_id"]
            ):
                problems.append(f"{name}/{iid}: requires resolved annotation and independent reviewer")
    if "manual" in tables and "reviews" in tables:
        for iid in tables["manual"].keys() & tables["reviews"].keys():
            if tables["manual"][iid]["annotator_id"] != tables["reviews"][iid]["author_id"]:
                problems.append(f"{iid}: manual annotator differs from review author_id")
    return problems


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        problems = check(args.data_dir)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    if problems:
        parser.exit(1, "\n".join(problems) + "\n")
    print("All submission records are present and valid.")


if __name__ == "__main__":
    main()
