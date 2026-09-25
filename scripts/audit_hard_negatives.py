"""Blindly audit hard-negative labels with available EVREN models."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

from generate_with_evren import OUT, call_model, content, parse_json

ROOT = Path(__file__).resolve().parents[1]
DATASET = OUT / "hosia_v0.2_hard_negatives.jsonl"
CONFIG = ROOT / "data" / "config" / "hosia_v0.1_intents.json"
RAW_AUDIT = OUT / "hard_negative_blind_audit.jsonl"
REPORT_JSON = OUT / "hard_negative_blind_audit.json"
REPORT_MD = OUT / "hard_negative_blind_audit.md"
MODELS = ("deepseek-v4-flash", "glm-5.3", "qwen3.8-flash-next")
LANGUAGES = ("tr", "en", "de", "ru")


def read_completed(case_map: dict[str, dict]) -> dict[str, dict[str, str]]:
    completed = {model: {} for model in MODELS}
    if not RAW_AUDIT.exists():
        return completed
    for line in RAW_AUDIT.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        model = entry.get("model")
        predictions = entry.get("predictions", {})
        if model in completed and isinstance(predictions, dict):
            completed[model].update({case: label for case, label in predictions.items()
                                     if case in case_map and isinstance(label, str)})
    return completed


def main() -> int:
    labels = json.loads(CONFIG.read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines() if line.strip()]
    rng = random.Random(73025)
    shuffled = list(rows)
    rng.shuffle(shuffled)
    case_to_gold = {f"case_{i:03d}": row for i, row in enumerate(shuffled, 1)}
    cases_by_language = {
        lang: [{"case_id": case_id, "language": row["language"], "message": row["user_message"]}
               for case_id, row in case_to_gold.items() if row["language"] == lang]
        for lang in LANGUAGES
    }
    audit = read_completed(case_to_gold)
    last_call = 0.0

    for model in MODELS:
        for language in LANGUAGES:
            cases = cases_by_language[language]
            if all(case["case_id"] in audit[model] for case in cases):
                print(f"{model}/{language}: resumed; {len(cases)} cases already saved", flush=True)
                continue
            prompt = {
                "task": "Blindly classify each synthetic hotel guest message by its single most likely actual intent. Choose only one canonical intent from the list. Judge the expressed request, not a similar intent. If genuinely unclear, select the closest intent. Return JSON array with exactly one object per case: {case_id, predicted_intent}.",
                "intents": {name: spec["definition"] for name, spec in labels.items()},
                "cases": cases,
            }
            delay = 6.2 - (time.monotonic() - last_call)
            if delay > 0:
                time.sleep(delay)
            response = call_model(
                model,
                "You are an independent multilingual hospitality intent annotator. Apply the supplied definitions literally. Return valid JSON only.",
                json.dumps(prompt, ensure_ascii=False),
                max_tokens=3072,
                reasoning_effort="low",
            )
            last_call = time.monotonic()
            parsed = parse_json(content(response))
            if not isinstance(parsed, list):
                raise ValueError(f"{model}/{language} returned a non-list response")
            predictions: dict[str, str] = {}
            for item in parsed:
                if not isinstance(item, dict):
                    continue
                case_id, intent = item.get("case_id"), item.get("predicted_intent")
                if isinstance(case_id, str) and case_id in case_to_gold and isinstance(intent, str) and intent in labels:
                    predictions[case_id] = intent
            expected_cases = {case["case_id"] for case in cases}
            if set(predictions) != expected_cases:
                missing = len(expected_cases - set(predictions))
                raise ValueError(f"{model}/{language} returned incomplete/invalid labels for {missing} cases")
            audit[model].update(predictions)
            RAW_AUDIT.parent.mkdir(parents=True, exist_ok=True)
            with RAW_AUDIT.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({
                    "model": model,
                    "language": language,
                    "usage_tokens": response.get("usage", {}).get("total_tokens", 0),
                    "predictions": predictions,
                    "response": response,
                }, ensure_ascii=False) + "\n")
            print(f"{model}/{language}: classified {len(predictions)} blind cases", flush=True)

    if any(len(audit[model]) != len(case_to_gold) for model in MODELS):
        print("Audit incomplete; successful batches were checkpointed. Rerun to resume.")
        return 2

    details = []
    for case_id, row in case_to_gold.items():
        votes = {model: audit[model][case_id] for model in MODELS}
        tally = {label: sum(vote == label for vote in votes.values()) for label in set(votes.values())}
        majority = next((label for label, count in tally.items() if count >= 2), None)
        details.append({
            "id": row["id"], "language": row["language"], "message": row["user_message"],
            "expected_intent": row["intent"], "contrast_target_intent": row["contrast_target_intent"],
            "model_votes": votes, "majority_intent": majority,
            "unanimous": len(set(votes.values())) == 1,
            "majority_matches_existing": majority == row["intent"],
            "all_models_match_existing": all(vote == row["intent"] for vote in votes.values()),
        })

    disagreements = [item for item in details if not item["all_models_match_existing"]]
    usage: dict[str, int] = {model: 0 for model in MODELS}
    for line in RAW_AUDIT.read_text(encoding="utf-8").splitlines():
        if line.strip():
            entry = json.loads(line)
            usage[entry["model"]] += entry.get("usage_tokens", 0)
    result = {
        "dataset": DATASET.name,
        "models": list(MODELS),
        "blind_audit": True,
        "labels_changed": False,
        "records": len(details),
        "all_model_unanimity_with_existing": sum(item["all_models_match_existing"] for item in details),
        "majority_agreement_with_existing": sum(item["majority_matches_existing"] for item in details),
        "disagreements": disagreements,
        "model_token_usage_reported": usage,
        "warning": "Model votes are second opinions, not human ground truth. Disagreements require adjudication; no labels were changed.",
    }
    REPORT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# HOSIA hard-negative blind label audit", "",
        "Three available EVREN models independently classified shuffled messages without seeing existing labels or contrast targets.", "",
        f"- Records: {len(details)}", f"- All-three agreement with existing labels: {result['all_model_unanimity_with_existing']}/{len(details)}",
        f"- 2-of-3 majority agreement with existing labels: {result['majority_agreement_with_existing']}/{len(details)}",
        f"- Records with at least one disagreement: {len(disagreements)}", "- Labels changed: no", "",
        "Model agreement is not human ground truth. Review every disagreement before revising the challenge set.", "",
        "| ID | Lang | Existing foil | Contrast target | DeepSeek | GLM | Qwen | Majority agrees? | Message |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for item in disagreements:
        v = item["model_votes"]
        msg = item["message"].replace("|", "\\|")
        lines.append(f"| {item['id']} | {item['language']} | {item['expected_intent']} | {item['contrast_target_intent']} | {v[MODELS[0]]} | {v[MODELS[1]]} | {v[MODELS[2]]} | {item['majority_matches_existing']} | {msg} |")
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Existing label agreement: unanimity {result['all_model_unanimity_with_existing']}/{len(details)}, majority {result['majority_agreement_with_existing']}/{len(details)}; disagreements {len(disagreements)}")
    print(f"Wrote review report: {REPORT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
