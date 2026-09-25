"""Create a separately held-out, multilingual contrast set for HOSIA intents."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

from generate_with_evren import OUT, GENERATORS, VALIDATOR, call_model, content, parse_json

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "data" / "config" / "hosia_v0.1_intents.json"
OUTPUT = OUT / "hosia_v0.2_hard_negatives.jsonl"
CHECKPOINT = OUT / "hosia_v0.2_hard_negatives_checkpoint.jsonl"
AUDIT = OUT / "hard_negative_calls.jsonl"
LANGUAGES = ("tr", "en", "de", "ru")
FOILS = {
    "extra_towel_request": "room_cleaning_request",
    "air_conditioning_issue": "hotel_information_request",
    "facility_opening_hours_request": "hotel_information_request",
    "late_checkout_request": "booking_modify",
    "hotel_information_request": "facility_opening_hours_request",
    "booking_create": "booking_modify",
    "booking_modify": "booking_cancel",
    "booking_cancel": "booking_modify",
    "transfer_request": "hotel_information_request",
    "room_cleaning_request": "extra_towel_request",
}
PRIVACY = re.compile(r"[\w.+-]+@[\w.-]+\.[a-z]{2,}|(?:\+?90\s*)?0?5\d{2}[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}|\b(?:booking|reservation|rezervasyon)\s*(?:id|no|number|numarası|numarasi)\s*[:#-]?\s*(?=[A-Z0-9-]{5,}\b)(?=[A-Z0-9-]*\d)[A-Z0-9-]+\b", re.I)


def ask(model: str, stage: str, target: str, prompt: object) -> object:
    global last_call, used_tokens
    failures = []
    for selected_model in dict.fromkeys([model, VALIDATOR, *GENERATORS]):
        delay = 6.2 - (time.monotonic() - last_call)
        if delay > 0:
            time.sleep(delay)
        try:
            response = call_model(selected_model, "Create or review synthetic hospitality contrast examples. Return valid JSON only.",
                                  json.dumps(prompt, ensure_ascii=False), reasoning_effort="low")
            last_call = time.monotonic()
            used_tokens += response.get("usage", {}).get("total_tokens", 0)
            AUDIT.parent.mkdir(parents=True, exist_ok=True)
            with AUDIT.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"stage": stage, "target_intent": target, "model": selected_model, "response": response}, ensure_ascii=False) + "\n")
            return parse_json(content(response))
        except (ValueError, json.JSONDecodeError, OSError, TimeoutError) as error:
            failures.append(f"{selected_model}: {error}")
    raise RuntimeError(f"No EVREN model returned parseable JSON for {stage}/{target}: {failures}")


def main() -> int:
    global last_call, used_tokens
    last_call, used_tokens = 0.0, 0
    labels = json.loads(CONFIG.read_text(encoding="utf-8"))
    records = [json.loads(line) for line in CHECKPOINT.read_text(encoding="utf-8").splitlines() if line.strip()] if CHECKPOINT.exists() else []
    completed = {target for target in FOILS if sum(r.get("contrast_target_intent") == target for r in records) == 8}
    seq = len(records) + 1
    for n, (target, foil) in enumerate(FOILS.items()):
        if target in completed:
            print(f"{target}: resumed from checkpoint", flush=True)
            continue
        generated = ask(GENERATORS[n % len(GENERATORS)], "generate", target, {
            "task": "Generate 2 natural hotel guest messages in each listed language. Each message must genuinely belong to foil_intent, while being a plausible confusing near-negative for target_intent. Do not include both intents or ambiguity. Return JSON array of {language, text, difficulty:'hard'} with exactly 8 rows.",
            "target_intent": target, "target_definition": labels[target]["definition"],
            "foil_intent": foil, "foil_definition": labels[foil]["definition"],
            "languages": list(LANGUAGES), "constraints": ["No names, IDs, phone/email, room numbers, payment, health or child data.", "No hotel-specific answers or promises."]
        })
        if not isinstance(generated, list):
            raise ValueError(f"Generator did not return an array for {target}")
        candidates = [r for r in generated if isinstance(r, dict) and r.get("language") in LANGUAGES
                      and isinstance(r.get("text"), str) and 12 <= len(r["text"].strip()) <= 240
                      and not PRIVACY.search(r["text"])]
        if len(candidates) != 8 or {lang: sum(r["language"] == lang for r in candidates) for lang in LANGUAGES} != dict.fromkeys(LANGUAGES, 2):
            raise ValueError(f"Expected two clean candidates per language for {target}")
        verdicts = ask(VALIDATOR, "validate", target, {
            "task": "Strictly verify each message has the foil_intent (the actual correct label), is natural and clear, and plausibly contrasts target_intent. Return JSON array of {index, accepted, predicted_intent, entities, reason}.",
            "target_intent": target, "foil_intent": foil,
            "all_intents": {k: v["definition"] for k, v in labels.items()},
            "messages": [{"index": i, "language": r["language"], "text": r["text"]} for i, r in enumerate(candidates)]
        })
        if not isinstance(verdicts, list):
            raise ValueError(f"Validator did not return an array for {target}")
        checked = {v.get("index"): v for v in verdicts if isinstance(v, dict) and isinstance(v.get("index"), int)}
        if any(not (checked.get(i, {}).get("accepted") is True and checked.get(i, {}).get("predicted_intent") == foil) for i in range(8)):
            raise ValueError(f"A hard-negative candidate did not pass validation for {target}")
        lang_indices = {lang: 0 for lang in LANGUAGES}
        for i, row in enumerate(candidates):
            spec = labels[foil]
            entities = checked[i].get("entities", {})
            if not isinstance(entities, dict):
                entities = {}
            scenario_index = lang_indices[row["language"]] // 2 + 1
            lang_indices[row["language"]] += 1
            records.append({
                "id": f"hn_{seq:05d}", "language": row["language"], "domain": "hotel",
                "user_message": row["text"].strip(), "intent": foil,
                "entities": entities, "entity_annotation_status": "annotated" if entities else "not_annotated", "department": spec["department"],
                "action": spec["action"], "information_dependency": spec["information_dependency"],
                "contains_pii": False, "allowed_for_training": False, "difficulty": "hard",
                "scenario_group": f"hardneg_{target}_{row['language']}_{scenario_index:02d}", "contrast_target_intent": target,
                "source": "synthetic_evren", "generator_model": GENERATORS[n % len(GENERATORS)],
                "validator_model": VALIDATOR, "ai_reviewed": True, "ai_review_status": "passed",
                "reviewed": False, "split": "hard_negative_eval",
            })
            seq += 1
        CHECKPOINT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
        print(f"{target} vs {foil}: 2/language accepted", flush=True)
    OUTPUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    print(f"Wrote {len(records)} held-out contrast records; tokens {used_tokens}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
