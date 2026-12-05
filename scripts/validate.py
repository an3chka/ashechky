import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.paper_loader import load_paper, load_records, paper_for
from src.validation import validate_eids

EID_FIELDS = {
    "prediction": "predicted_eids", "annotation": "supporting_eids", "review": "suggested_eids",
}


def cross_check(kind, records, inputs):
    for iid, record in records.items():
        if iid not in inputs:
            raise ValueError(f"{iid}: no corresponding input")
        allowed = {block["bid"] for block in paper_for(inputs[iid])["blocks"]}
        validate_eids(record, EID_FIELDS[kind], allowed)


def main():
    parser = argparse.ArgumentParser(description="Validate SciAudit schemas and paper references.")
    parser.add_argument("--kind", choices=("paper", "input", *EID_FIELDS), required=True)
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument("--inputs", type=Path)
    args = parser.parse_args()
    if args.kind in EID_FIELDS and not args.inputs:
        parser.error("--inputs is required to validate block references")
    try:
        if args.kind == "paper":
            records = load_paper(args.path.resolve())["blocks"]
        else:
            records = load_records(args.path, args.kind)
            if args.kind == "input":
                for item in records.values():
                    paper_for(item)
            else:
                cross_check(args.kind, records, load_records(args.inputs, "input"))
        if not records:
            raise ValueError("the file has no records")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"{args.path}: {len(records)} valid entries")


if __name__ == "__main__":
    main()
