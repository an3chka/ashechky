import json
from functools import lru_cache
from pathlib import Path

from jsonschema import Draft202012Validator

SCHEMAS = Path(__file__).resolve().parents[1] / "schemas"
KINDS = {
    "paper": "paper",
    "input": "claim_input",
    "prediction": "prediction",
    "annotation": "student_annotation",
    "review": "review",
    "source": "paper_source",
    "variant": "robustness_manifest",
}


@lru_cache
def schema(kind):
    path = SCHEMAS / f"{KINDS[kind]}.schema.json"
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache
def validator(kind):
    return Draft202012Validator(schema(kind))


def validate(kind, record, location=""):
    error = next(validator(kind).iter_errors(record), None)
    if error:
        raise ValueError(f"{location} {error.json_path}: {error.message}".strip())


def validate_eids(record, field, allowed):
    invalid = set(record.get(field, [])) - allowed
    if invalid:
        raise ValueError(
            f"{record['instance_id']}: {field} contains unavailable IDs: {sorted(invalid)}"
        )
