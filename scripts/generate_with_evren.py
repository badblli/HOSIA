"""Generate and independently validate a Turkish HOSIA pilot with EVREN LLMs.

Usage: set EVREN_API_KEY in the environment or in the ignored repository .env,
then run this script. Raw model outputs, accepted candidates and provenance
stay in the ignored data/generated/evren-v0.1/ directory.
No generated record is marked as human-reviewed or published automatically.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import argparse
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

try:
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "data" / "config" / "hosia_v0.1_intents.json"
OUT = ROOT / "data" / "generated" / "evren-v0.1"
BASE_URL = "https://evren-llmapi.ssyz.org.tr/v1"
GENERATORS = ("qwen3.8-flash-next", "glm-5.3")
VALIDATOR = "deepseek-v4-flash"
TARGET_PER_INTENT = 10
MAX_ATTEMPTS_PER_INTENT = 5
MAX_RUN_TOKENS = 200_000


def call_model(model: str, system: str, user: str, *, max_tokens: int = 8192,
               reasoning_effort: str | None = None) -> dict:
    key = os.environ.get("EVREN_API_KEY")
    if not key:
        env_file = ROOT / ".env"
        if env_file.exists():
            for line in env_file.read_text(encoding="utf-8-sig").splitlines():
                if line.startswith("EVREN_API_KEY="):
                    key = line.partition("=")[2].strip().strip("\"'")
                    break
    if not key:
        raise RuntimeError("EVREN_API_KEY is required; do not put keys in source files")
    payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.7 if model != VALIDATOR else 0,
            "max_tokens": max_tokens,
            "stream": False,
        }
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        f"{BASE_URL}/chat/completions",
        data=body,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    for retry in range(4):
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code not in (429, 503) or retry == 3:
                details = error.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"EVREN HTTP {error.code}: {details[:500]}") from error
            time.sleep(min(2 ** retry * 5, 40))
    raise AssertionError("Unreachable retry state")


def content(response: dict) -> str:
    message = response["choices"][0]["message"]
    result = message.get("content", "")
    if not isinstance(result, str) or not result.strip():
        raise ValueError("Model returned no text content")
    return result.strip()


def parse_json(text: str) -> object:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
    return json.loads(cleaned)


def generate_prompt(intent: str, labels: dict, existing: list[str]) -> str:
    return json.dumps(
        {
            "task": "Generate 12 diverse, realistic TURKISH hotel guest messages for the exact intent. Return only a JSON array of objects with keys text and difficulty (easy, medium, hard).",
            "target_intent": intent,
            "definition": labels[intent]["definition"],
            "all_intents": {name: spec["definition"] for name, spec in labels.items()},
            "rules": [
                "Each message must express the guest's own need, not an employee response.",
                "For operational intents the guest must request the action; a question about price, policy, or possibility alone belongs to hotel_information.",
                "No real or invented names, phone numbers, email addresses, booking IDs, room numbers, passports, card data, or exact addresses.",
                "No hotel-specific factual answers or promises.",
                "Vary length, tone, colloquial wording, and some natural spelling errors without repeating templates.",
                "Avoid ambiguous multi-intent requests and near duplicates of existing messages.",
            ],
            "existing_messages": existing,
        },
        ensure_ascii=False,
    )


def validate_prompt(intent: str, labels: dict, candidates: list[dict]) -> str:
    return json.dumps(
        {
            "task": "Independently check each candidate's correct intent. Return only a JSON array with one object per candidate: index (0-based), accepted (boolean), predicted_intent (one of all_intents), and reason (short). Reject unclear, unnatural, or multi-intent messages.",
            "target_intent": intent,
            "all_intents": {name: spec["definition"] for name, spec in labels.items()},
            "candidates": [item["text"] for item in candidates],
        },
        ensure_ascii=False,
    )


def screening(item: object) -> bool:
    if not isinstance(item, dict):
        return False
    text = item.get("text")
    if not isinstance(text, str) or not 12 <= len(text.strip()) <= 240:
        return False
    if item.get("difficulty") not in ("easy", "medium", "hard"):
        return False
    if re.search(r"[\w.+-]+@[\w.-]+\.[a-z]{2,}|(?:\+?90\s*)?0?5\d{2}[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}", text, re.I):
        return False
    return True


def append_jsonl(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a reviewed-later HOSIA Turkish pilot with EVREN.")
    parser.add_argument("--resume", action="store_true", help="Resume from the saved raw calls and candidate audit.")
    args = parser.parse_args()
    labels = json.loads(CONFIG.read_text(encoding="utf-8"))
    if len(labels) != 10:
        raise ValueError("Expected 10 pilot intents")
    OUT.mkdir(parents=True, exist_ok=True)
    raw_path = OUT / "model_calls.jsonl"
    candidate_path = OUT / "candidates.jsonl"
    draft_path = OUT / "hosia_v0.1_tr_draft.jsonl"
    existing_output = raw_path.exists() or candidate_path.exists() or draft_path.exists()
    if existing_output and not args.resume:
        raise FileExistsError("Output already exists; use --resume to continue the saved run")
    if draft_path.exists():
        raise FileExistsError("Draft dataset already exists; refusing to overwrite it")
    raw_calls = read_jsonl(raw_path)
    candidates = read_jsonl(candidate_path)
    used_tokens = sum(
        row.get("response", {}).get("usage", {}).get("total_tokens", 0)
        for row in raw_calls
    )
    seen = {
        re.sub(r"\s+", " ", row["text"].casefold())
        for row in candidates
        if isinstance(row.get("text"), str)
    }
    accepted: list[dict] = []

    for intent_index, intent in enumerate(labels):
        picked = [
            {key: row[key] for key in ("text", "difficulty", "generator_model", "validator_model")}
            for row in candidates
            if row.get("intent") == intent and row.get("accepted") is True
        ][:TARGET_PER_INTENT]
        completed_attempts = [
            row.get("attempt", 0)
            for row in raw_calls
            if row.get("intent") == intent and isinstance(row.get("attempt"), int)
        ]
        first_attempt = max(completed_attempts, default=0)
        for attempt in range(first_attempt, MAX_ATTEMPTS_PER_INTENT):
            if len(picked) >= TARGET_PER_INTENT:
                break
            if used_tokens >= MAX_RUN_TOKENS:
                raise RuntimeError("Local 200,000-token run budget reached")
            generator = GENERATORS[(intent_index + attempt) % len(GENERATORS)]
            response = call_model(generator, "You create synthetic research data. Follow the JSON format exactly.", generate_prompt(intent, labels, [r["text"] for r in picked]))
            used_tokens += response.get("usage", {}).get("total_tokens", 0)
            append_jsonl(raw_path, {"intent": intent, "stage": "generation", "model": generator, "attempt": attempt + 1, "response": response})
            try:
                generated = parse_json(content(response))
            except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as error:
                print(f"Skipped unusable generation response for {intent} (attempt {attempt + 1}): {error}", file=sys.stderr, flush=True)
                continue
            if not isinstance(generated, list):
                print(f"Skipped non-array generation response for {intent} (attempt {attempt + 1}).", file=sys.stderr, flush=True)
                continue
            batch: list[dict] = []
            for item in generated:
                if not screening(item):
                    continue
                text = item["text"].strip()
                normalized = re.sub(r"\s+", " ", text.casefold())
                if normalized in seen:
                    continue
                seen.add(normalized)
                batch.append({"text": text, "difficulty": item["difficulty"]})
            if not batch:
                continue
            if used_tokens >= MAX_RUN_TOKENS:
                raise RuntimeError("Local 200,000-token run budget reached")
            check = call_model(VALIDATOR, "You are a strict, independent dataset quality reviewer. Return JSON only.", validate_prompt(intent, labels, batch))
            used_tokens += check.get("usage", {}).get("total_tokens", 0)
            append_jsonl(raw_path, {"intent": intent, "stage": "validation", "model": VALIDATOR, "attempt": attempt + 1, "response": check})
            try:
                verdicts = parse_json(content(check))
            except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as error:
                print(f"Skipped unusable validation response for {intent} (attempt {attempt + 1}): {error}", file=sys.stderr, flush=True)
                continue
            if not isinstance(verdicts, list):
                print(f"Skipped non-array validation response for {intent} (attempt {attempt + 1}).", file=sys.stderr, flush=True)
                continue
            by_index = {v.get("index"): v for v in verdicts if isinstance(v, dict) and isinstance(v.get("index"), int)}
            for index, item in enumerate(batch):
                verdict = by_index.get(index, {})
                is_accepted = verdict.get("accepted") is True and verdict.get("predicted_intent") == intent
                candidate_record = {"intent": intent, "generator_model": generator, "validator_model": VALIDATOR, **item, "validator": verdict, "accepted": is_accepted}
                append_jsonl(candidate_path, candidate_record)
                candidates.append(candidate_record)
                if is_accepted and len(picked) < TARGET_PER_INTENT:
                    picked.append({**item, "generator_model": generator, "validator_model": VALIDATOR})
        if len(picked) < TARGET_PER_INTENT:
            print(f"Only {len(picked)}/{TARGET_PER_INTENT} accepted for {intent}; raw audit saved. No release file written.", file=sys.stderr)
            return 1
        spec = labels[intent]
        department, action = spec["department"], spec["action"]
        for item in picked:
            accepted.append({
                "id": f"tr_{len(accepted) + 1:06d}",
                "language": "tr",
                "domain": "hotel",
                "user_message": item["text"],
                "intent": intent,
                "entities": {},
                "department": department,
                "action": action,
                "information_dependency": spec["information_dependency"],
                "contains_pii": False,
                "allowed_for_training": False,
                "difficulty": item["difficulty"],
                "scenario_group": "unassigned",
                "source": "synthetic_evren",
                "generator_model": item["generator_model"],
                "validator_model": item["validator_model"],
                "reviewed": False,
                "split": "unassigned",
            })
        print(f"{intent}: {len(picked)} accepted", flush=True)

    if Counter(r["intent"] for r in accepted) != dict.fromkeys(labels, TARGET_PER_INTENT):
        raise ValueError("Class balance check failed")
    for record in accepted:
        append_jsonl(draft_path, record)
    print(f"Wrote {len(accepted)} EVREN-generated records to {draft_path}; reported usage: {used_tokens} tokens")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
