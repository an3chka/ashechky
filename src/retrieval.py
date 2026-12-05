import math
import re
import unicodedata
from collections import Counter

WORDS = re.compile(r"\d+(?:[.,]\d+)?%?|[^\W\d_]+\d*", re.UNICODE)
NUMBERS = re.compile(r"(?<!\w)[−-]?\d+(?:[.,]\d+)?\s*%?(?!\w)")
METRICS = re.compile(
    r"\b(?:accuracy|precision|recall|f1|auc|rouge|bleu|mae|rmse|latency|"
    r"throughput|loss|error rate|exact match|pass rate)\b",
    re.IGNORECASE,
)
NAMES = re.compile(r"\b(?:[A-Z]{2,}[\w-]*|[A-Z][a-z]+[A-Z][\w-]*)\b")


def tokens(text):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return WORDS.findall(normalized)


def analyze_claim(claim):
    """Extract search hints without using the source location or any annotation."""
    numbers = sorted({match.strip() for match in NUMBERS.findall(claim)})
    metrics = sorted({match.lower() for match in METRICS.findall(claim)})
    names = sorted(set(NAMES.findall(claim)))
    return {"numbers": numbers, "metrics": metrics, "names": names}


class BM25Index:
    def __init__(self, blocks):
        self.blocks = blocks
        self.terms = [Counter(tokens(block["text"])) for block in blocks]
        self.lengths = [sum(counts.values()) for counts in self.terms]
        self.mean_length = max(1, sum(self.lengths) / len(blocks))
        document_frequency = Counter(term for counts in self.terms for term in counts)
        self.idf = {
            term: math.log1p((len(blocks) - count + 0.5) / (count + 0.5))
            for term, count in document_frequency.items()
        }

    def rank(self, claim, focus=()):
        weights = dict.fromkeys(tokens(claim), 1.0)
        for term in tokens(" ".join(focus)):
            weights[term] = 1.7
        scores = []
        for document, length in zip(self.terms, self.lengths):
            normalization = 1.5 * (0.25 + 0.75 * length / self.mean_length)
            score = sum(
                weight * self.idf[term] * 2.5 * document[term]
                / (document[term] + normalization)
                for term, weight in weights.items()
                if term in document
            )
            scores.append(score)
        order = sorted(range(len(scores)), key=lambda index: -scores[index])
        return [(self.blocks[index], scores[index]) for index in order]


def render_block(block):
    location = " | ".join(
        str(block[field]) for field in ("bid", "kind", "section", "page", "label")
        if field in block
    )
    return f"[{location}]\n{block['text']}"


def pack_context(blocks, budget):
    selected = []
    excerpt_ids = []
    used = 0
    for block in blocks:
        rendered = render_block(block)
        separator = 2 if selected else 0
        if used + separator + len(rendered) <= budget:
            selected.append((block["bid"], rendered))
            used += separator + len(rendered)
        elif not selected:
            marker = "\n[excerpt truncated]"
            rendered = rendered[: budget - len(marker)] + marker
            selected.append((block["bid"], rendered))
            excerpt_ids.append(block["bid"])
            used = len(rendered)
    return "\n\n".join(text for _, text in selected), [bid for bid, _ in selected], excerpt_ids
