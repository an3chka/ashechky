import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.validate import cross_check
from src.paper_loader import load_records


def fraction(num, den):
    return {"num": num, "den": den, "value": num / den if den else None}


def score(gold, pred, corrected=None):
    if not gold or gold.keys() != pred.keys():
        raise ValueError(f"Different gold and prediction IDs: {sorted(gold.keys() ^ pred.keys())}")
    if corrected is not None and gold.keys() != corrected.keys():
        raise ValueError(f"Different gold and correction IDs: {sorted(gold.keys() ^ corrected.keys())}")

    confusion, errors, changes = Counter(), [], Counter()
    matched = expected = retrieved = 0
    for iid, answer in gold.items():
        guess = pred[iid]
        confusion[answer["verdict"], guess["verdict"]] += 1
        gold_ids = set(answer["supporting_eids"])
        pred_ids = set(guess["predicted_eids"])
        matched += len(pred_ids & gold_ids)
        expected += len(gold_ids)
        retrieved += len(pred_ids)
        if answer["verdict"] != guess["verdict"] or gold_ids != pred_ids:
            errors.append({
                "instance_id": iid, "gold_verdict": answer["verdict"], "predicted_verdict": guess["verdict"],
                "missed_eids": sorted(gold_ids - pred_ids), "additional_eids": sorted(pred_ids - gold_ids),
                "rationale_short": guess["rationale_short"],
            })
        if corrected is not None:
            fixed = corrected[iid]
            changes["verdict"] += fixed["verdict"] != guess["verdict"]
            fixed_ids = set(fixed["supporting_eids"])
            changes["evidence_set"] += fixed_ids != pred_ids
            changes["evidence_added"] += len(fixed_ids - pred_ids)
            changes["evidence_removed"] += len(pred_ids - fixed_ids)

    classes = sorted({label for pair in confusion for label in pair})
    errors_by_class = {
        label: sum(n for (actual, predicted), n in confusion.items() if actual == label != predicted)
        for label in classes
    }
    f1 = {
        label: fraction(
            2 * confusion[label, label],
            sum(n * ((actual == label) + (predicted == label))
                for (actual, predicted), n in confusion.items()),
        )["value"] for label in classes
    }
    report = {
        "verdict_accuracy": fraction(sum(n for (actual, pred), n in confusion.items() if actual == pred), len(gold)),
        "evidence_micro_precision": fraction(matched, retrieved),
        "evidence_micro_recall": fraction(matched, expected),
        "gold_verdict_counts": dict(Counter(item["verdict"] for item in gold.values())),
        "errors_by_gold_class": errors_by_class,
        "macro_f1_observed_classes": statistics.mean(f1.values()),
        "confusion": {a: {p: confusion[a, p] for p in classes} for a in classes},
        "error_cases": errors,
    }
    if corrected is not None:
        minutes = [item["human_minutes"] for item in corrected.values()]
        report["human_review"] = {
            "n": len(minutes), "mean_minutes": statistics.mean(minutes),
            "median_minutes": statistics.median(minutes), "changes": dict(changes),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description="Compare predictions against adjudicated annotations.")
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--corrected", type=Path)
    parser.add_argument("--paper-id", help="restrict metrics to a particular paper")
    parser.add_argument("--reference", choices=("final", "manual"), default="final",
                        help="use manual only for a provisional comparison")
    args = parser.parse_args()
    try:
        inputs = load_records(args.inputs, "input")
        gold = load_records(args.gold, "annotation")
        pred = load_records(args.pred, "prediction")
        corrected = load_records(args.corrected, "annotation") if args.corrected else None
        for kind, records in [("annotation", gold), ("prediction", pred), ("annotation", corrected)]:
            if records is not None:
                cross_check(kind, records, inputs)
                if args.paper_id:
                    for iid in list(records):
                        if inputs[iid]["paper_id"] != args.paper_id:
                            del records[iid]
        if any(row["method"] != args.reference for row in gold.values()):
            raise ValueError(f"--gold must contain only {args.reference} annotations")
        if args.reference == "final" and any(
            row["review_status"] not in {"agreed", "resolved"} for row in gold.values()
        ):
            raise ValueError("--gold must contain only adjudicated final annotations")
        results = {"reference": args.reference, **score(gold, pred, corrected)}
        print(json.dumps(results, ensure_ascii=False, indent=2))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
