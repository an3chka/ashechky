from .baseline import verify
from .retrieval import analyze_claim, pack_context
from .validation import validate_eids


def agent(model, claim, index, budget, log, *, self_check=True):
    hints = analyze_claim(claim)
    log["stages"].append({"stage": "claim_analysis", **hints})

    rank = index.rank(claim, hints["names"] + hints["numbers"] + hints["metrics"])
    context, context_ids, excerpts = pack_context([block for block, _ in rank], budget)
    log["stages"].append({
        "stage": "retrieval",
        "strategy": "bm25_with_claim_hints",
        "candidates": [{"bid": block["bid"], "score": score} for block, score in rank],
        "context_ids": context_ids,
        "excerpt_ids": excerpts,
    })

    provisional = verify(model, claim, context, context_ids, log)
    log["stages"][-1]["invalid_eids"] = sorted(set(provisional["predicted_eids"]) - set(context_ids))
    result = provisional
    if self_check:
        result = verify(model, claim, context, context_ids, log, previous=provisional)

    validate_eids(result, "predicted_eids", set(context_ids))
    return result
