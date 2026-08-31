"""Validate HOSIA ontology CSV seed files without third-party dependencies."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ONTOLOGY = ROOT / "ontology"


def read_csv(name: str) -> list[dict[str, str]]:
    with (ONTOLOGY / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def main() -> int:
    concepts = read_csv("concepts.csv")
    relations = read_csv("relations.csv")
    lexical = read_csv("lexical-layer.csv")
    errors: list[str] = []
    ids = [row["id"].strip() for row in concepts]
    known_ids = set(ids)

    if len(ids) != len(known_ids):
        errors.append("Duplicate concept IDs found.")
    for row in concepts:
        if not row["id"].strip() or not row["concept"].strip() or not row["type"].strip():
            errors.append(f"Incomplete required concept fields: {row}")
    for row in relations:
        for endpoint in ("subject", "object"):
            if row[endpoint].strip() not in known_ids:
                errors.append(f"Unknown relation {endpoint}: {row[endpoint]}")
    for row in lexical:
        if row["concept_id"].strip() not in known_ids:
            errors.append(f"Unknown lexical concept_id: {row['concept_id']}")
        if not row["language"].strip() or not row["preferred_label"].strip():
            errors.append(f"Incomplete lexical mapping: {row}")

    if errors:
        print("Validation failed:")
        print("\n".join(f"- {error}" for error in errors))
        return 1
    print(f"Validation passed: {len(concepts)} concepts, {len(relations)} relations, {len(lexical)} lexical mappings.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
