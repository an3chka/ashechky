import argparse
import json
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

from lxml import html

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.paper_loader import ROOT, load_records
from src.validation import validate

LABEL = re.compile(r"^(Table|Figure|Listing|Algorithm)\s+([\w.]+):", re.IGNORECASE)
BLOCK_TAGS = {"p", "ol", "ul", "dl", "figure", "table", "pre", "blockquote", "section"}


def compact(text):
    return re.sub(r"[\W_]", "", unicodedata.normalize("NFKC", text).casefold())


def article_pages(path):
    raw = subprocess.check_output(["pdftotext", "-raw", str(path), "-"], text=True)
    return [compact(page) for page in raw.rstrip("\f").split("\f")]


def page_of(text, pages):
    probe = compact(text)
    if not probe:
        return "unresolved"
    if len(probe) < 34:
        matches = [number for number, page in enumerate(pages, 1) if probe in page]
        return matches[0] if len(matches) == 1 else "unresolved"
    starts = range(0, len(probe) - 33, max(17, len(probe) // 12))
    samples = [probe[start:start + 34] for start in starts]
    weights = [sum(sample in page for sample in samples) for page in pages]
    if max(weights) == 0:
        return "unresolved"
    return weights.index(max(weights)) + 1


def get_text(element):
    return " ".join(element.text_content().split())


def replaced_math(article):
    for math in article.xpath(".//*[local-name()='math']"):
        alt = math.get("alttext") or get_text(math)
        tail = math.tail
        math.clear()
        math.text = alt
        math.tail = tail


def class_has(element, name):
    return name in element.get("class", "").split()


def table_rows(table):
    rows = []
    for row in table.xpath("./tr | ./thead/tr | ./tbody/tr | ./tfoot/tr"):
        cells = []
        for cell in row.xpath("./th | ./td"):
            spans = [
                f"{attribute}={cell.get(attribute)}"
                for attribute in ("rowspan", "colspan")
                if int(cell.get(attribute, "1")) > 1
            ]
            text = get_text(cell)
            cells.append(f"{text} [{', '.join(spans)}]" if spans else text)
        if any(cells):
            rows.append(" | ".join(cells))
    return rows


def table_chunks(rows, limit=2300):
    if not rows:
        return
    header = rows[0]
    chunk = [header]
    for row in rows[1:]:
        if len(chunk) > 1 and sum(map(len, chunk)) + len(row) > limit:
            yield "\n".join(chunk)
            chunk = [header]
        chunk.append(row)
    yield "\n".join(chunk)


class Extractor:
    def __init__(self, pages):
        self.pages = pages
        self.blocks = []

    def add(self, text, kind, section, label=None, anchor=None):
        if not text:
            return
        page = page_of(anchor or text, self.pages)
        if page == "unresolved" and anchor:
            page = page_of(text, self.pages)
        record = {"bid": f"b{len(self.blocks) + 1:03d}", "kind": kind,
                  "section": section, "page": page, "text": text}
        if label:
            record["label"] = label
        self.blocks.append(record)

    def figure(self, element, section):
        captions = [get_text(node) for node in element.xpath("./figcaption")]
        caption = " ".join(captions)
        match = LABEL.match(caption)
        label = " ".join(match.groups()) if match else None
        if class_has(element, "ltx_table"):
            tables = element.xpath(".//table[contains(concat(' ', normalize-space(@class), ' '), ' ltx_tabular ')]")
            for table in tables:
                for chunk in table_chunks(table_rows(table)):
                    self.add("\n".join(filter(None, [caption, chunk])), "table", section, label, caption)
            if tables:
                return
        self.add(caption, "caption", section, label)
        for child in element:
            if child.tag != "figcaption":
                self.visit(child, section)

    def visit(self, element, section):
        if not isinstance(element.tag, str):
            return
        tag = element.tag
        if tag == "section" or class_has(element, "ltx_abstract"):
            headings = element.xpath("./h1 | ./h2 | ./h3 | ./h4 | ./h5 | ./h6")
            if headings:
                section = get_text(headings[0])
        if tag in {"script", "style", "img"}:
            return
        if tag == "figure":
            self.figure(element, section)
        elif tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            self.add(get_text(element), "heading", section)
        elif tag == "table":
            if class_has(element, "ltx_eqn_table"):
                self.add(get_text(element), "other", section)
            else:
                for chunk in table_chunks(table_rows(element)):
                    self.add(chunk, "table", section)
        elif tag in {"p", "pre", "blockquote"} or (
            class_has(element, "ltx_bibitem") or class_has(element, "ltx_authors")
        ):
            self.add(get_text(element), "text", section)
        elif tag in {"article", "div", "section", "ol", "ul", "dl", "li"} and any(
            child.tag in BLOCK_TAGS or len(child) for child in element
        ):
            if element.text and element.text.strip():
                self.add(" ".join(element.text.split()), "text", section)
            for child in element:
                self.visit(child, section)
                if child.tail and child.tail.strip():
                    self.add(" ".join(child.tail.split()), "text", section)
        else:
            self.add(get_text(element), "text", section)


def prepare(source, directory):
    paper_id = source["paper_id"]
    pages = article_pages(directory / f"{paper_id}.pdf")
    document = html.parse(str(directory / f"{paper_id}.html"), html.HTMLParser(encoding="utf-8"))
    articles = document.xpath("//article")
    if len(articles) != 1:
        raise ValueError(f"{paper_id}: expected one article in the HTML document")
    extractor = Extractor(pages)
    replaced_math(articles[0])
    extractor.visit(articles[0], "Front matter")
    paper = {
        "paper_id": paper_id, "title": source["title"],
        "source": {"url": source["source"], "authors": source["authors"], "year": source["year"]},
        "blocks": extractor.blocks,
    }
    validate("paper", paper)
    output = ROOT / "data" / "papers" / f"{paper_id}.json"
    output.write_text(json.dumps(paper, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    blocks = paper["blocks"]
    tables = sum(block["kind"] == "table" for block in blocks)
    unresolved = sum(block["page"] == "unresolved" for block in blocks)
    print(f"{paper_id}: {len(pages)} PDF pages, {len(blocks)} blocks, {tables} table blocks, "
          f"{unresolved} unresolved page links")


def main():
    parser = argparse.ArgumentParser(description="Extract ordered blocks from versioned arXiv HTML and PDF.")
    parser.add_argument("--source-dir", type=Path, required=True, help="directory with PAPER_ID.html and PAPER_ID.pdf")
    parser.add_argument("--metadata", type=Path, default=ROOT / "data/submission/paper_sources.jsonl")
    args = parser.parse_args()
    for source in load_records(args.metadata, "source", key="paper_id").values():
        prepare(source, args.source_dir)


if __name__ == "__main__":
    main()
