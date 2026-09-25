"""AI-assisted review and multilingual expansion of the HOSIA pilot.

This builds a balanced 10-intent x 4-language x 25-scenario draft. EVREN
reviews labels and extracts normalized entities, then translates the aligned
scenarios. Records remain explicitly not human-reviewed and not training-ready.
Raw prompts/responses are stored under the ignored data/generated directory.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

from generate_with_evren import OUT, GENERATORS, call_model, content, parse_json

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "data" / "config" / "hosia_v0.1_intents.json"
INPUT = OUT / "hosia_v0.1_tr_draft.jsonl"
OUTPUT = OUT / "hosia_v0.2_multilingual_ai_reviewed.jsonl"
CHECKPOINT = OUT / "hosia_v0.2_multilingual_checkpoint.jsonl"
AUDIT = OUT / "multilingual_review_calls.jsonl"
LANGUAGES = ("tr", "en", "de", "ru")
REVIEWER = "deepseek-v4-flash"
TARGET_PER_LANGUAGE = 25
MAX_TOKENS = 1_500_000
PRIVACY = re.compile(
    r"[\w.+-]+@[\w.-]+\.[a-z]{2,}|(?:\+?90\s*)?0?5\d{2}[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}|"
    r"\b(?:booking|reservation|rezervasyon)\s*(?:id|no|number|numarası|numarasi)\s*[:#-]?\s*(?=[A-Z0-9-]{5,}\b)(?=[A-Z0-9-]*\d)[A-Z0-9-]+\b",
    re.I,
)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def log_call(stage: str, intent: str, model: str, response: dict) -> None:
    AUDIT.parent.mkdir(parents=True, exist_ok=True)
    with AUDIT.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"stage": stage, "intent": intent, "model": model,
                                 "response": response}, ensure_ascii=False) + "\n")


def invoke(stage: str, intent: str, prompt: object, model: str = REVIEWER,
           max_tokens: int = 8192, reasoning_effort: str | None = "low") -> object:
    global used_tokens, last_call
    candidates = list(dict.fromkeys([model, REVIEWER, *GENERATORS]))
    failures = []
    for selected_model in candidates:
        delay = 6.2 - (time.monotonic() - last_call)
        if delay > 0:
            time.sleep(delay)
        try:
            response = call_model(
                selected_model,
                "You are a careful multilingual hospitality dataset reviewer. Return valid JSON only. Do not invent facts or personal data.",
                json.dumps(prompt, ensure_ascii=False), max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
            )
            last_call = time.monotonic()
            used_tokens += response.get("usage", {}).get("total_tokens", 0)
            log_call(stage, intent, selected_model, response)
            if used_tokens > MAX_TOKENS:
                raise RuntimeError("1,500,000-token local run budget reached")
            return parse_json(content(response))
        except (ValueError, json.JSONDecodeError, OSError, TimeoutError) as error:
            failures.append(f"{selected_model}: {error}")
    raise RuntimeError(f"No EVREN model returned parseable JSON for {stage}/{intent}: {failures}")


def stable_split(group: str) -> str:
    # Independently assign exactly 21/2/2 groups per intent after sorting a
    # deterministic hash. Every translation of a scenario shares its split.
    intent, index = group.rsplit("_", 1)
    order = sorted(range(1, TARGET_PER_LANGUAGE + 1),
                   key=lambda n: hashlib.sha256(f"hosia-v0.2:{intent}:{n}:17".encode()).hexdigest())
    rank = order.index(int(index))
    if rank < 2:
        return "test"
    if rank < 4:
        return "validation"
    return "train"


def review_batch(intent: str, definitions: dict, items: list[dict]) -> list[dict]:
    result = invoke("review_and_entities", intent, {
        "task": "For each message independently verify the exact canonical intent and extract only explicit normalized entities. Reject wrong, unclear, multi-intent, unnatural, or privacy-risky text. Return JSON array: index, accepted (boolean), predicted_intent, entities (object), reason (short). Empty entities is {}. Entity values must be normalized English concepts or literal quantities/dates, with keys such as facility, item, quantity, date_range, party_size, room_type, duration, transport_mode, destination, requested_time, cleaning_issue.",
        "language": "tr", "target_intent": intent,
        "all_intents": {name: row["definition"] for name, row in definitions.items()},
        "messages": [{"index": i, "text": item["text"]} for i, item in enumerate(items)],
    }, model=REVIEWER, max_tokens=8192, reasoning_effort="low")
    if not isinstance(result, list):
        raise ValueError(f"Review response is not an array for {intent}")
    return result


def clean_candidates(items: list[dict], previously_used: set[str] | None = None) -> list[dict]:
    seen = previously_used if previously_used is not None else set()
    cleaned = []
    for row in items:
        text = row.get("text", "")
        if not isinstance(text, str) or not 12 <= len(text.strip()) <= 240:
            continue
        if row.get("difficulty") not in ("easy", "medium", "hard") or PRIVACY.search(text):
            continue
        normalized = re.sub(r"\s+", " ", text.casefold())
        if normalized in seen:
            continue
        seen.add(normalized)
        row["text"] = text.strip()
        cleaned.append(row)
    return cleaned


def generate_tr_candidates(intent: str, spec: dict, definitions: dict, count: int,
                           existing_messages: list[str], model: str) -> list[dict]:
    generated = invoke("generate_tr", intent, {
        "task": f"Generate exactly {count} distinct, natural Turkish hotel-guest messages expressing the target intent. Return JSON array of {{text, difficulty}} only. Vary vocabulary, length, channel and phrasing. Do not use personal names, contact data, reservation identifiers, room numbers, addresses, payment/health/child data, or hotel-specific factual answers.",
        "target_intent": intent, "definition": spec["definition"],
        "other_intents": {k: v["definition"] for k, v in definitions.items() if k != intent},
        "existing_messages": existing_messages,
    }, model=model)
    if not isinstance(generated, list):
        raise ValueError(f"Generation response is not an array for {intent}")
    return clean_candidates([{"text": row.get("text", ""), "difficulty": row.get("difficulty", "medium"), "source_id": None}
                             for row in generated if isinstance(row, dict)])


def main() -> int:
    global used_tokens, last_call
    used_tokens, last_call = 0, 0.0
    definitions = json.loads(CONFIG.read_text(encoding="utf-8"))
    existing = read_jsonl(INPUT)
    if Counter(row["intent"] for row in existing) != dict.fromkeys(definitions, 10):
        raise ValueError("Expected exactly 10 existing Turkish examples per intent")
    output: list[dict] = read_jsonl(CHECKPOINT) if CHECKPOINT.exists() else []
    completed_intents = {intent for intent in definitions if sum(r["intent"] == intent for r in output) == TARGET_PER_LANGUAGE * len(LANGUAGES)}
    total_scenarios = 0

    for intent_index, (intent, spec) in enumerate(definitions.items()):
        if intent in completed_intents:
            print(f"{intent}: resumed from checkpoint", flush=True)
            total_scenarios += TARGET_PER_LANGUAGE
            continue
        seed_rows = sorted((r for r in existing if r["intent"] == intent), key=lambda r: r["id"])
        rows = [{"text": r.get("user_message", ""), "difficulty": r.get("difficulty", "medium"), "source_id": r["id"]} for r in seed_rows]
        rows = clean_candidates(rows)
        used_text = {re.sub(r"\s+", " ", r["text"].casefold()) for r in rows}
        rows += generate_tr_candidates(intent, spec, definitions,
                                       TARGET_PER_LANGUAGE - len(seed_rows) + 7,
                                       [r["text"] for r in rows],
                                       GENERATORS[intent_index % len(GENERATORS)])
        rows = clean_candidates(rows, set())
        if len(rows) < TARGET_PER_LANGUAGE:
            raise ValueError(f"Need at least 25 clean, unique Turkish messages for {intent}; got {len(rows)}")

        verdicts = review_batch(intent, definitions, rows)
        by_index = {v["index"]: v for v in verdicts if isinstance(v, dict) and isinstance(v.get("index"), int)}
        accepted_rows = []
        for i, row in enumerate(rows):
            verdict = by_index.get(i, {})
            if verdict.get("accepted") is True and verdict.get("predicted_intent") == intent and isinstance(verdict.get("entities", {}), dict):
                row["entities"] = verdict.get("entities", {})
                accepted_rows.append(row)
        for attempt in range(3):
            if len(accepted_rows) >= TARGET_PER_LANGUAGE:
                break
            fill_count = TARGET_PER_LANGUAGE - len(accepted_rows) + 3
            additions = generate_tr_candidates(intent, spec, definitions, fill_count,
                                               [r["text"] for r in rows],
                                               GENERATORS[intent_index % len(GENERATORS)])
            additions = clean_candidates(additions, used_text)
            if not additions:
                continue
            extra_verdicts = review_batch(intent, definitions, additions)
            for i, row in enumerate(additions):
                verdict = next((v for v in extra_verdicts if isinstance(v, dict) and v.get("index") == i), {})
                if verdict.get("accepted") is True and verdict.get("predicted_intent") == intent and isinstance(verdict.get("entities", {}), dict):
                    row["entities"] = verdict.get("entities", {})
                    accepted_rows.append(row)
            rows += additions
        if len(accepted_rows) < TARGET_PER_LANGUAGE:
            raise ValueError(f"Only {len(accepted_rows)}/25 accepted for {intent} after candidate refill")
        rows = accepted_rows[:TARGET_PER_LANGUAGE]

        group_ids = [f"{intent}_{n:02d}" for n in range(1, TARGET_PER_LANGUAGE + 1)]
        translations = invoke("translate", intent, {
            "task": "Translate every Turkish message naturally into English, German and Russian while preserving meaning, intent, politeness and explicit entity values. Do not add hotel facts or personal details. Return JSON object with keys en, de, ru; each value is an array of exactly 25 objects {index (same 0-based source index), text, difficulty}.",
            "target_intent": intent, "definition": spec["definition"],
            "messages": [{"index": i, "text": row["text"]} for i, row in enumerate(rows)],
        }, model=GENERATORS[intent_index % len(GENERATORS)])
        if not isinstance(translations, dict):
            raise ValueError(f"Translation response is not an object for {intent}")
        lang_rows: dict[str, list[dict]] = {"tr": rows}
        for lang in ("en", "de", "ru"):
            items = translations.get(lang)
            if not isinstance(items, list):
                raise ValueError(f"Missing {lang} translations for {intent}")
            indexed = {v.get("index"): v for v in items if isinstance(v, dict) and isinstance(v.get("index"), int)}
            if set(indexed) != set(range(TARGET_PER_LANGUAGE)):
                raise ValueError(f"Incomplete {lang} translation indices for {intent}")
            lang_rows[lang] = [{"text": indexed[i].get("text", "").strip(), "difficulty": rows[i]["difficulty"]} for i in range(TARGET_PER_LANGUAGE)]
            for i, translated in enumerate(lang_rows[lang]):
                if isinstance(translated["text"], str) and 12 <= len(translated["text"]) <= 360 and not PRIVACY.search(translated["text"]):
                    continue
                repaired = invoke("repair_translation_screen", intent, {
                    "task": "Provide a concise faithful translation of source_text into target_language. Return JSON object {text}. Do not add personal/contact data, identifiers, or facts.",
                    "source_language": "tr", "target_language": lang,
                    "target_intent": intent, "source_text": rows[i]["text"],
                }, model=GENERATORS[intent_index % len(GENERATORS)])
                if not isinstance(repaired, dict) or not isinstance(repaired.get("text"), str):
                    raise ValueError(f"Could not repair screened translation {intent}/{lang}/{i}")
                translated["text"] = repaired["text"].strip()
                if not 12 <= len(translated["text"]) <= 360 or PRIVACY.search(translated["text"]):
                    raise ValueError(f"Repaired translation did not pass screening {intent}/{lang}/{i}")

        translations_to_check = [{"language": lang, "index": i, "text": r["text"]}
                                 for lang in ("en", "de", "ru") for i, r in enumerate(lang_rows[lang])]
        tmap = {}
        for lang in ("en", "de", "ru"):
            translation_verdicts = invoke("validate_translations", intent, {
                "task": "Check each translation is natural, preserves the corresponding source scenario, and expresses target_intent. Return JSON array of {index, accepted, predicted_intent, reason}.",
                "language": lang, "target_intent": intent,
                "all_intents": {k: v["definition"] for k, v in definitions.items()},
                "source_messages": [{"index": i, "text": r["text"]} for i, r in enumerate(rows)],
                "translations": [{"index": i, "text": lang_rows[lang][i]["text"]} for i in range(TARGET_PER_LANGUAGE)],
            })
            if not isinstance(translation_verdicts, list):
                raise ValueError(f"Translation validation response is not an array for {intent}/{lang}")
            tmap.update({(lang, v.get("index")): v for v in translation_verdicts if isinstance(v, dict)})
        invalid = [(lang, i) for lang in ("en", "de", "ru") for i in range(TARGET_PER_LANGUAGE)
                   if not (tmap.get((lang, i), {}).get("accepted") is True and tmap.get((lang, i), {}).get("predicted_intent") == intent)]
        for lang, i in invalid:
            old = lang_rows[lang][i]["text"]
            reason = tmap.get((lang, i), {}).get("reason", "translation did not pass")
            repaired = invoke("repair_translation", intent, {
                "task": "Produce one natural, faithful translation. Return JSON object {text} only.",
                "source_language": "tr", "target_language": lang,
                "target_intent": intent, "source_text": rows[i]["text"],
                "rejected_translation": old, "review_reason": reason,
            }, model=GENERATORS[intent_index % len(GENERATORS)])
            if not isinstance(repaired, dict) or not isinstance(repaired.get("text"), str):
                raise ValueError(f"Could not repair {lang} translation {intent}/{i}")
            fixed = repaired["text"].strip()
            if not 12 <= len(fixed) <= 360 or PRIVACY.search(fixed):
                raise ValueError(f"Invalid repaired translation {intent}/{lang}/{i}")
            lang_rows[lang][i]["text"] = fixed
            check = invoke("revalidate_translation", intent, {
                "task": "Check whether the translation is natural, faithful to the source, and still expresses target_intent. Return JSON array with one object: index (0), accepted, predicted_intent, reason.",
                "language": lang, "target_intent": intent,
                "all_intents": {k: v["definition"] for k, v in definitions.items()},
                "source_text": rows[i]["text"], "translation": fixed,
            })
            verdict = check[0] if isinstance(check, list) and check else {}
            if not (verdict.get("accepted") is True and verdict.get("predicted_intent") == intent):
                raise ValueError(f"EVREN still flags repaired {lang} translation {intent}/{i}: {verdict.get('reason')}")

        for i, group in enumerate(group_ids):
            split = stable_split(group)
            for lang in LANGUAGES:
                row = lang_rows[lang][i]
                output.append({
                    "id": f"{lang}_{len(output) + 1:06d}", "language": lang, "domain": "hotel",
                    "user_message": row["text"], "intent": intent,
                    "entities": rows[i]["entities"], "department": spec["department"], "action": spec["action"],
                    "information_dependency": spec["information_dependency"], "contains_pii": False,
                    "allowed_for_training": False, "difficulty": rows[i]["difficulty"],
                    "scenario_group": group, "source": "synthetic_evren",
                    "generator_model": "qwen3.8-flash-next+translation",
                    "validator_model": REVIEWER, "ai_reviewed": True,
                    "ai_review_status": "passed", "reviewed": False, "split": split,
                })
            total_scenarios += 1
        CHECKPOINT.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output), encoding="utf-8")
        print(f"{intent}: 25 aligned scenarios x 4 languages; running token usage {used_tokens}", flush=True)

    if len(output) != 1000:
        raise ValueError(f"Expected 1000 records, got {len(output)}")
    counts = Counter((r["intent"], r["language"]) for r in output)
    if any(counts[(intent, lang)] != 25 for intent in definitions for lang in LANGUAGES):
        raise ValueError("Per-intent/per-language balance check failed")
    if len({(r["language"], re.sub(r"\s+", " ", r["user_message"].casefold())) for r in output}) != len(output):
        raise ValueError("Duplicate message check failed")
    OUTPUT.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output), encoding="utf-8")
    print(f"Wrote {len(output)} AI-reviewed draft records to {OUTPUT}; {total_scenarios} scenario groups; tokens {used_tokens}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
