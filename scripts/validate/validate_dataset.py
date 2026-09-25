"""Validate a HOSIA intent JSONL draft using only the Python standard library."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INTENTS = ROOT / "data" / "config" / "hosia_v0.1_intents.json"
LANGUAGES = {"tr", "en", "de", "ru"}
MAIN_SPLITS = {"train", "validation", "test"}
REQUIRED_FIELDS = {
    "id",
    "language",
    "domain",
    "user_message",
    "intent",
    "entities",
    "department",
    "action",
    "information_dependency",
    "contains_pii",
    "allowed_for_training",
    "scenario_group",
    "source",
    "reviewed",
    "split",
}


def check_dataset(
    dataset_path: Path,
    *,
    hard_negatives: bool = False,
    intents_path: Path = DEFAULT_INTENTS,
    require_balanced: bool = False,
) -> list[str]:
    """Return validation errors for a main or hard-negative JSONL draft."""
    errors: list[str] = []
    try:
        known_intents = set(json.loads(intents_path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"Cannot load intent config {intents_path}: {exc}"]

    records: list[tuple[int, dict[str, Any]]] = []
    try:
        with dataset_path.open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    errors.append(f"Line {line_number}: blank lines are not allowed")
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    errors.append(f"Line {line_number}: invalid JSON: {exc.msg}")
                    continue
                if not isinstance(record, dict):
                    errors.append(f"Line {line_number}: record must be a JSON object")
                    continue
                records.append((line_number, record))
    except OSError as exc:
        return [f"Cannot read dataset {dataset_path}: {exc}"]

    if not records:
        errors.append("Dataset has no valid records")
        return errors

    ids: dict[str, int] = {}
    messages: dict[tuple[str, str], int] = {}
    group_splits: dict[str, tuple[str, int]] = {}
    counts: dict[tuple[str, str], int] = defaultdict(int)

    for line_number, record in records:
        missing = REQUIRED_FIELDS - record.keys()
        if missing:
            errors.append(f"Line {line_number}: missing fields: {', '.join(sorted(missing))}")

        for field in ("id", "language", "domain", "user_message", "intent", "department", "action", "information_dependency", "scenario_group", "source", "split"):
            if field in record and (not isinstance(record[field], str) or not record[field].strip()):
                errors.append(f"Line {line_number}: {field} must be a non-empty string")

        language = record.get("language")
        if not isinstance(language, str) or language not in LANGUAGES:
            errors.append(f"Line {line_number}: unsupported language {language!r}")
        intent = record.get("intent")
        if not isinstance(intent, str) or intent not in known_intents:
            errors.append(f"Line {line_number}: unknown intent {intent!r}")
        elif isinstance(language, str) and language in LANGUAGES:
            counts[(intent, language)] += 1

        if not isinstance(record.get("entities"), dict):
            errors.append(f"Line {line_number}: entities must be a JSON object")
        if not isinstance(record.get("contains_pii"), bool):
            errors.append(f"Line {line_number}: contains_pii must be boolean")
        elif record["contains_pii"]:
            errors.append(f"Line {line_number}: draft contains a record flagged as PII")
        for flag in ("allowed_for_training", "reviewed"):
            if not isinstance(record.get(flag), bool):
                errors.append(f"Line {line_number}: {flag} must be boolean")
        if record.get("allowed_for_training") is True:
            errors.append(f"Line {line_number}: draft record must not be allowed for training")
        if record.get("reviewed") is True:
            errors.append(f"Line {line_number}: draft record must remain unreviewed")

        expected_split = "hard_negative_eval" if hard_negatives else None
        allowed_splits = {expected_split} if hard_negatives else MAIN_SPLITS
        split = record.get("split")
        if not isinstance(split, str) or split not in allowed_splits:
            errors.append(f"Line {line_number}: invalid split {split!r}")

        record_id = record.get("id")
        if isinstance(record_id, str) and record_id in ids:
            errors.append(f"Line {line_number}: duplicate id {record_id!r} (first at line {ids[record_id]})")
        elif isinstance(record_id, str):
            ids[record_id] = line_number

        message_key = (str(record.get("language")), str(record.get("user_message", "")).strip().casefold())
        if message_key in messages:
            errors.append(f"Line {line_number}: duplicate message for language {message_key[0]!r} (first at line {messages[message_key]})")
        else:
            messages[message_key] = line_number

        group = record.get("scenario_group")
        split = record.get("split")
        if isinstance(group, str) and isinstance(split, str):
            prior = group_splits.get(group)
            if prior and prior[0] != split:
                errors.append(f"Line {line_number}: scenario_group {group!r} leaks across splits (first at line {prior[1]})")
            else:
                group_splits[group] = (split, line_number)

        if hard_negatives:
            target = record.get("contrast_target_intent")
            if not isinstance(target, str) or target not in known_intents:
                errors.append(f"Line {line_number}: unknown contrast_target_intent {target!r}")
            if target == intent:
                errors.append(f"Line {line_number}: hard-negative intent must differ from contrast target")

    if require_balanced and not hard_negatives:
        for intent in sorted(known_intents):
            intent_counts = {counts.get((intent, lang), 0) for lang in LANGUAGES}
            if 0 in intent_counts or len(intent_counts) != 1:
                errors.append(f"Intent {intent!r} does not have equal nonzero counts across all four languages")

    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Path to JSONL dataset")
    parser.add_argument("--hard-negatives", action="store_true", help="Validate hard-negative evaluation rows")
    parser.add_argument("--intents", type=Path, default=DEFAULT_INTENTS, help="Intent config JSON path")
    parser.add_argument("--require-balanced", action="store_true", help="Require every configured intent in all four languages with equal counts")
    args = parser.parse_args(argv)
    errors = check_dataset(args.dataset, hard_negatives=args.hard_negatives, intents_path=args.intents, require_balanced=args.require_balanced)
    if errors:
        print("Dataset validation failed:")
        print("\n".join(f"- {error}" for error in errors))
        return 1
    print(f"Dataset validation passed: {args.dataset}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
