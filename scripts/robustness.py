import argparse
import json
import re
import sys
import textwrap
from collections import defaultdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.score import fraction
from scripts.validate import cross_check
from src.paper_loader import ROOT, jsonl, load_records, paper_for, write_jsonl
from src.retrieval import BM25Index, analyze_claim, pack_context

TRANSFORMS = ("claim_paraphrase", "article_format")


def formatting_copy(paper):
    def format_text(text):
        return "\n".join(
            textwrap.fill(line, width=64, break_long_words=False, break_on_hyphens=False)
            for line in text.splitlines()
        )

    return {**paper, "blocks": [
        {**block, "text": format_text(block["text"])} for block in paper["blocks"]
    ]}


def prepare(inputs_path, checked_path, output_dir, minimum, *, draft=False):
    inputs = load_records(inputs_path, "input")
    output_dir = output_dir.resolve()
    try:
        relative = output_dir.relative_to(ROOT)
    except ValueError as exc:
        raise ValueError("the variant directory must be under the project root") from exc
    manifest, cases = [], []
    papers, seen = {}, set()
    for line, row in jsonl(checked_path):
        iid = row.get("instance_id")
        claim = row.get("paraphrase")
        reviewer = row.get("checked_by")
        author = row.get("author_id")
        if iid in seen or iid not in inputs:
            raise ValueError(f"{checked_path}:{line}: duplicate or unknown instance")
        if not isinstance(claim, str) or not claim.strip() or claim.strip() == inputs[iid]["claim"]["text"]:
            raise ValueError(f"{iid}: specify a different paraphrase")
        confirmed = (
            all(isinstance(x, str) and x.strip() for x in (author, reviewer))
            and author != reviewer and row.get("semantic_equivalence_checked") is True
        )
        if not confirmed and not draft:
            raise ValueError(f"{iid}: paraphrase needs confirmation from a second team member")
        seen.add(iid)
        source = inputs[iid]
        paper_id = source["paper_id"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", paper_id):
            raise ValueError(f"{iid}: unsupported paper_id for a variant filename")
        formatted = relative / "papers" / f"{paper_id}_format.json"
        article = paper_for(source)
        if formatted in papers and papers[formatted][0] != source["article_path"]:
            raise ValueError(f"{iid}: multiple original article versions for {paper_id}")
        papers[formatted] = (source["article_path"], article)
        for transformation in TRANSFORMS:
            variant_id = f"{iid}__{transformation}"
            if variant_id in inputs:
                raise ValueError(f"{iid}: generated ID collides with an original claim")
            variant = {**source, "instance_id": variant_id}
            if transformation == "claim_paraphrase":
                variant["claim"] = {**source["claim"], "text": claim.strip()}
            else:
                variant["article_path"] = formatted.as_posix()
            cases.append(variant)
            manifest.append({
                "source_instance_id": iid, "variant_instance_id": variant_id,
                "transformation": transformation,
                "semantic_equivalence_checked": confirmed if transformation == "claim_paraphrase" else True,
                "checked_by": (reviewer if confirmed else None) if transformation == "claim_paraphrase"
                else "automated_whitespace_check",
            })
    if len(seen) < minimum:
        raise ValueError(f"Need {minimum} independently checked paraphrases, found {len(seen)}")
    for path, (_, original) in papers.items():
        variant = formatting_copy(original)
        if variant == original or any(a["text"].split() != b["text"].split() for a, b in zip(
            original["blocks"], variant["blocks"], strict=True
        )):
            raise ValueError(f"{path}: formatting failed to preserve words or did not change")
        target = ROOT / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(variant, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_jsonl(output_dir / "inputs.jsonl", cases)
    write_jsonl(output_dir / "manifest.jsonl", manifest)
    print(f"{len(cases)} transformed inputs in {output_dir}")


def compare(original, variant, manifest, gold, *, draft=False):
    outcomes = defaultdict(list)
    if not manifest or variant.keys() != manifest.keys():
        raise ValueError("variant predictions must cover exactly the manifest IDs")
    seen = set()
    for key, row in manifest.items():
        iid = row["source_instance_id"]
        group = row["transformation"]
        if iid not in original or iid not in gold or (not draft and not row["semantic_equivalence_checked"]):
            raise ValueError(f"{key}: requires original prediction, gold and equivalent meaning")
        if (iid, group) in seen:
            raise ValueError(f"{key}: duplicate transformation")
        seen.add((iid, group))
        before, after = original[iid], variant[key]
        outcomes[group].append({
            "instance_id": iid, "variant_instance_id": key,
            "verdict_before": before["verdict"], "verdict_after": after["verdict"],
            "gold": gold[iid]["verdict"],
            "same_evidence": set(before["predicted_eids"]) == set(after["predicted_eids"]),
            "evidence_before": before["predicted_eids"], "evidence_after": after["predicted_eids"],
            "rationale_before": before["rationale_short"], "rationale_after": after["rationale_short"],
        })
    if any((iid, group) not in seen for iid, _ in seen for group in TRANSFORMS):
        raise ValueError("every original claim needs both transformations")
    return {
        group: {
            "unchanged_verdict": fraction(sum(x["verdict_before"] == x["verdict_after"] for x in rows), len(rows)),
            "same_evidence_set": fraction(sum(x["same_evidence"] for x in rows), len(rows)),
            "accuracy_before": fraction(sum(x["verdict_before"] == x["gold"] for x in rows), len(rows)),
            "accuracy_after": fraction(sum(x["verdict_after"] == x["gold"] for x in rows), len(rows)),
            "cases": rows,
        } for group, rows in outcomes.items()
    }


def retrieval_check(originals, variants, manifest, budget):
    results = defaultdict(list)

    def selected(record):
        claim = record["claim"]["text"]
        hints = analyze_claim(claim)
        ranking = BM25Index(paper_for(record)["blocks"]).rank(
            claim, hints["names"] + hints["numbers"] + hints["metrics"]
        )
        blocks = [block for block, _ in ranking]
        return [block["bid"] for block in blocks[:5]], pack_context(blocks, budget)[1]

    for iid, row in manifest.items():
        old_top, old_visible = selected(originals[row["source_instance_id"]])
        new_top, new_visible = selected(variants[iid])
        results[row["transformation"]].append((old_top == new_top, old_visible == new_visible))
    return {
        kind: {"same_top_five": fraction(sum(top for top, _ in rows), len(rows)),
               "same_context_ids": fraction(sum(visible for _, visible in rows), len(rows))}
        for kind, rows in results.items()
    }


def main():
    parser = argparse.ArgumentParser(description="Prepare and score the two robustness transformations.")
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("prepare")
    build.add_argument("--inputs", type=Path, required=True)
    build.add_argument("--checked-paraphrases", type=Path, required=True)
    build.add_argument("--output-dir", type=Path, required=True)
    build.add_argument("--draft", action="store_true", help="build provisional inputs with unchecked paraphrases")
    check = commands.add_parser("compare")
    for name in ("original", "variants", "manifest", "gold", "inputs", "variant-inputs"):
        check.add_argument(f"--{name}", type=Path, required=True)
    check.add_argument("--draft", action="store_true", help="compare provisional variants against manual notes")
    retrieval = commands.add_parser("retrieval", help="compare block selection without calling a model")
    for name in ("manifest", "inputs", "variant-inputs"):
        retrieval.add_argument(f"--{name}", type=Path, required=True)
    retrieval.add_argument("--max-context-chars", type=int, default=6500)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            prepare(args.inputs, args.checked_paraphrases, args.output_dir, 8, draft=args.draft)
        elif args.command == "retrieval":
            originals = load_records(args.inputs, "input")
            variants = load_records(args.variant_inputs, "input")
            manifest = load_records(args.manifest, "variant", key="variant_instance_id")
            print(json.dumps(retrieval_check(originals, variants, manifest, args.max_context_chars), indent=2))
        else:
            original = load_records(args.original, "prediction")
            variants = load_records(args.variants, "prediction")
            gold = load_records(args.gold, "annotation")
            cross_check("prediction", original, load_records(args.inputs, "input"))
            cross_check("prediction", variants, load_records(args.variant_inputs, "input"))
            cross_check("annotation", gold, load_records(args.inputs, "input"))
            reference = "manual" if args.draft else "final"
            if any(row["method"] != reference for row in gold.values()) or (
                not args.draft and any(row["review_status"] not in {"agreed", "resolved"} for row in gold.values())
            ):
                raise ValueError(f"--gold must contain only {reference} annotations")
            manifest = load_records(args.manifest, "variant", key="variant_instance_id")
            results = {"reference": reference, **compare(original, variants, manifest, gold, draft=args.draft)}
            print(json.dumps(results, ensure_ascii=False, indent=2))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
