import argparse
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

from src.agent import agent
from src.baseline import baseline
from src.llm import APIModel, LocalModel, ModelError
from src.paper_loader import jsonl, load_records, paper_for, write_jsonl
from src.retrieval import BM25Index
from src.validation import validate, validate_eids


def save_checkpoint(path, logs):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as pending:
        temporary = Path(pending.name)
    try:
        write_jsonl(temporary, logs)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def completed_from_log(path, inputs, indexes, settings):
    reused = {}
    if path is None:
        return reused
    requested = {item["instance_id"]: item for item in inputs}
    for _, old in jsonl(path):
        iid = old["instance_id"]
        if iid in reused:
            raise ValueError(f"{iid}: duplicate completed run in prior log")
        if iid not in requested or old.get("failure"):
            continue
        item = requested[iid]
        comparable = {key: value for key, value in settings.items() if key != "request_timeout_seconds"}
        if any(old["settings"].get(key) != value for key, value in comparable.items()) or (
            old["paper_id"] != item["paper_id"] or old["article_path"] != item["article_path"]
        ):
            raise ValueError(f"{iid}: prior run used other settings or another article")
        stage = old["stages"][-1]
        expected = "self_check" if settings["self_check"] else "verification"
        result = stage["prediction"]
        if stage["stage"] != expected or result["instance_id"] != iid:
            raise ValueError(f"{iid}: prior log has no matching final prediction")
        validate("prediction", result, iid)
        validate_eids(result, "predicted_eids", set(stage["context_ids"]))
        validate_eids(result, "predicted_eids", {block["bid"] for block in indexes[item["article_path"]].blocks})
        reused[iid] = (result, old)
    return reused


def main():
    parser = argparse.ArgumentParser(description="Run the SciAudit baseline or agent.")
    parser.add_argument("--method", choices=("baseline", "agent"), required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--resume-log", type=Path, help="reuse successful predictions with matching settings")
    parser.add_argument("--model", default=os.environ.get("SCIAUDIT_MODEL"))
    parser.add_argument("--local-model", type=Path)
    parser.add_argument("--base-url", default=os.environ.get("SCIAUDIT_API_BASE"))
    parser.add_argument("--max-context-chars", type=int, default=12000)
    parser.add_argument("--max-output-tokens", type=int, default=384)
    parser.add_argument("--request-timeout", type=int, default=300, help="HTTP timeout in seconds")
    parser.add_argument("--paper-id", action="append", help="use only the specified paper(s)")
    parser.add_argument("--instance-id", action="append", help="use only the specified claim ID(s)")
    parser.add_argument("--no-self-check", action="store_true", help="agent ablation")
    args = parser.parse_args()
    if args.max_context_chars < 256 or args.max_output_tokens < 1:
        parser.error("context must be at least 256 characters and output at least 1 token")
    if args.request_timeout < 1:
        parser.error("--request-timeout must be positive")
    if args.no_self_check and args.method != "agent":
        parser.error("--no-self-check requires --method agent")
    if not args.local_model and not (args.model and args.base_url):
        parser.error("set --local-model, or supply both --model and --base-url")
    log_path = args.log or Path("logs") / f"{args.method}_{args.output.stem}.jsonl"
    all_paths = [args.input, args.output, log_path]
    if args.resume_log:
        all_paths.append(args.resume_log)
    if len({path.resolve() for path in all_paths}) != len(all_paths):
        parser.error("input, output and logs must be distinct files")

    try:
        records = load_records(args.input, "input")
        requested = set(args.instance_id or ())
        if unknown := requested - records.keys():
            raise ValueError(f"unknown instance IDs: {sorted(unknown)}")
        inputs = [
            item for iid, item in records.items()
            if (not args.paper_id or item["paper_id"] in args.paper_id)
            and (not requested or iid in requested)
        ]
        if not inputs:
            raise ValueError("no matching input records")
        indexes = {}
        for item in inputs:
            key = item["article_path"]
            paper = paper_for(item)
            if key not in indexes:
                indexes[key] = BM25Index(paper["blocks"])
        if args.local_model:
            model = LocalModel(args.local_model, args.max_output_tokens)
            model_name = str(args.local_model)
        else:
            model = APIModel(args.model, args.base_url, args.max_output_tokens, args.request_timeout)
            model_name = args.model
    except (ImportError, OSError, ValueError, ModelError) as exc:
        parser.exit(1, f"{exc}\n")

    settings = {
        "backend": "transformers" if args.local_model else "chat_completions",
        "model": model_name,
        "temperature": 0,
        "method": args.method,
        "max_article_context_chars": args.max_context_chars,
        "max_output_tokens": args.max_output_tokens,
        "request_timeout_seconds": args.request_timeout if not args.local_model else None,
        "self_check": args.method == "agent" and not args.no_self_check,
    }
    try:
        reused = completed_from_log(args.resume_log, inputs, indexes, settings)
    except (OSError, ValueError, KeyError, IndexError) as exc:
        parser.exit(1, f"Could not resume: {exc}\n")
    if reused:
        print(f"Reused {len(reused)} successful predictions", flush=True)

    predictions, logs = [], []
    for item in inputs:
        if item["instance_id"] in reused:
            result, log = reused[item["instance_id"]]
            predictions.append(result)
            logs.append(log)
            save_checkpoint(log_path, logs)
            continue
        claim = item["claim"]["text"]
        log = {
            "instance_id": item["instance_id"],
            "paper_id": item["paper_id"],
            "article_path": item["article_path"],
            "settings": settings,
            "stages": [],
        }
        logs.append(log)
        index = indexes[item["article_path"]]
        log["total_blocks"] = len(index.blocks)
        try:
            if args.method == "baseline":
                result = baseline(model, claim, index, args.max_context_chars, log)
            else:
                result = agent(
                    model, claim, index, args.max_context_chars, log,
                    self_check=not args.no_self_check,
                )
            predictions.append(result)
        except (ValueError, ModelError) as exc:
            log["failure"] = str(exc)
            print(f"{item['instance_id']}: {exc}", file=sys.stderr)
        log["model_calls"] = sum(
            stage["stage"] in {"verification", "self_check"} for stage in log["stages"]
        )
        save_checkpoint(log_path, logs)
        print(f"{len(logs)}/{len(inputs)} processed: {item['instance_id']}", flush=True)

    if len(predictions) != len(inputs):
        parser.exit(1, f"{len(predictions)}/{len(inputs)} valid predictions. See {log_path}.\n")
    write_jsonl(args.output, predictions)
    print(f"{len(predictions)} predictions in {args.output}. Logs: {log_path}")


if __name__ == "__main__":
    main()
