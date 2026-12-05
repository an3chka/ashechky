import argparse
import os
import sys
from pathlib import Path

from src.agent import agent
from src.baseline import baseline
from src.llm import APIModel, LocalModel, ModelError
from src.paper_loader import load_records, paper_for, write_jsonl
from src.retrieval import BM25Index


def main():
    parser = argparse.ArgumentParser(description="Run the SciAudit baseline or agent.")
    parser.add_argument("--method", choices=("baseline", "agent"), required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--model", default=os.environ.get("SCIAUDIT_MODEL"))
    parser.add_argument("--local-model", type=Path)
    parser.add_argument("--base-url", default=os.environ.get("SCIAUDIT_API_BASE"))
    parser.add_argument("--max-context-chars", type=int, default=12000)
    parser.add_argument("--max-output-tokens", type=int, default=384)
    parser.add_argument("--paper-id", action="append", help="use only the specified paper(s)")
    parser.add_argument("--no-self-check", action="store_true", help="agent ablation")
    args = parser.parse_args()
    if args.max_context_chars < 256 or args.max_output_tokens < 1:
        parser.error("context must be at least 256 characters and output at least 1 token")
    if args.no_self_check and args.method != "agent":
        parser.error("--no-self-check requires --method agent")
    if not args.local_model and not (args.model and args.base_url):
        parser.error("set --local-model, or supply both --model and --base-url")
    log_path = args.log or Path("logs") / f"{args.method}_{args.output.stem}.jsonl"
    paths = {path.resolve() for path in (args.input, args.output, log_path)}
    if len(paths) != 3:
        parser.error("input, output and log must be distinct files")

    try:
        inputs = [
            item for item in load_records(args.input, "input").values()
            if not args.paper_id or item["paper_id"] in args.paper_id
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
            model = APIModel(args.model, args.base_url, args.max_output_tokens)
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
        "self_check": args.method == "agent" and not args.no_self_check,
    }
    predictions, logs = [], []
    for item in inputs:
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

    write_jsonl(log_path, logs)
    if len(predictions) != len(inputs):
        parser.exit(1, f"{len(predictions)}/{len(inputs)} valid predictions. See {log_path}.\n")
    write_jsonl(args.output, predictions)
    print(f"{len(predictions)} predictions in {args.output}. Logs: {log_path}")


if __name__ == "__main__":
    main()
