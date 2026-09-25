"""Development-only TF-IDF intent baseline on the scenario-group split."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, f1_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "generated" / "evren-v0.1" / "hosia_v0.2_multilingual_ai_reviewed.jsonl"
HARD_NEG = ROOT / "data" / "generated" / "evren-v0.1" / "hosia_v0.2_hard_negatives.jsonl"
OUT = DATA.parent


def main() -> int:
    rows = [json.loads(s) for s in DATA.read_text(encoding="utf-8").splitlines() if s.strip()]
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    if not train or not test or set(r["scenario_group"] for r in train) & set(r["scenario_group"] for r in test):
        raise ValueError("Train/test data missing or scenario group leakage detected")
    model = Pipeline([
        ("features", FeatureUnion([
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=1, sublinear_tf=True)),
        ])),
        ("classifier", LinearSVC(class_weight="balanced", random_state=17)),
    ])
    model.fit([r["user_message"] for r in train], [r["intent"] for r in train])
    predicted = model.predict([r["user_message"] for r in test])
    report = {
        "model": "word+character TF-IDF + LinearSVC",
        "purpose": "development-only sanity baseline on synthetic, AI-reviewed data; not a publishable benchmark result",
        "train_records": len(train), "test_records": len(test),
        "scenario_group_leakage": False,
        "accuracy": accuracy_score([r["intent"] for r in test], predicted),
        "macro_f1": f1_score([r["intent"] for r in test], predicted, average="macro", zero_division=0),
        "per_language": {},
        "per_intent": classification_report([r["intent"] for r in test], predicted, output_dict=True, zero_division=0),
    }
    for lang in ("tr", "en", "de", "ru"):
        indices = [i for i, row in enumerate(test) if row["language"] == lang]
        gold = [test[i]["intent"] for i in indices]
        guess = [predicted[i] for i in indices]
        report["per_language"][lang] = {"records": len(indices), "accuracy": accuracy_score(gold, guess),
                                       "macro_f1": f1_score(gold, guess, average="macro", zero_division=0)}
    hard_rows = [json.loads(s) for s in HARD_NEG.read_text(encoding="utf-8").splitlines() if s.strip()] if HARD_NEG.exists() else []
    if hard_rows:
        hard_pred = model.predict([r["user_message"] for r in hard_rows])
        report["hard_negative_eval"] = {
            "records": len(hard_rows),
            "actual_foil_accuracy": accuracy_score([r["intent"] for r in hard_rows], hard_pred),
            "misclassified_as_contrast_target_rate": sum(pred == row["contrast_target_intent"] for pred, row in zip(hard_pred, hard_rows)) / len(hard_rows),
            "per_language": {},
        }
        for lang in ("tr", "en", "de", "ru"):
            indexes = [i for i, row in enumerate(hard_rows) if row["language"] == lang]
            report["hard_negative_eval"]["per_language"][lang] = {
                "records": len(indexes),
                "actual_foil_accuracy": accuracy_score([hard_rows[i]["intent"] for i in indexes], [hard_pred[i] for i in indexes]),
                "misclassified_as_contrast_target_rate": sum(hard_pred[i] == hard_rows[i]["contrast_target_intent"] for i in indexes) / len(indexes),
            }
    (OUT / "tfidf_baseline.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# HOSIA TF-IDF development baseline", "", "Synthetic pilot only; this is a development sanity check, not a publishable benchmark result.", "",
             f"- Train records: {len(train)}", f"- Test records: {len(test)}", "- Split leakage: none (scenario groups kept together)",
             f"- Accuracy: {report['accuracy']:.3f}", f"- Macro F1: {report['macro_f1']:.3f}", "", "## By language", "",
             "| Language | N | Accuracy | Macro F1 |", "|---|---:|---:|---:|"]
    for lang, stats in report["per_language"].items():
        lines.append(f"| {lang} | {stats['records']} | {stats['accuracy']:.3f} | {stats['macro_f1']:.3f} |")
    if hard_rows:
        challenge = report["hard_negative_eval"]
        lines.extend(["", "## Hard-negative challenge", "", f"- Actual foil accuracy: {challenge['actual_foil_accuracy']:.3f}",
                      f"- Mistaken for the contrast target: {challenge['misclassified_as_contrast_target_rate']:.3f}", "",
                      "| Language | N | Actual foil accuracy | Mistaken for target |", "|---|---:|---:|---:|"])
        for lang, stats in challenge["per_language"].items():
            lines.append(f"| {lang} | {stats['records']} | {stats['actual_foil_accuracy']:.3f} | {stats['misclassified_as_contrast_target_rate']:.3f} |")
    (OUT / "tfidf_baseline.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
