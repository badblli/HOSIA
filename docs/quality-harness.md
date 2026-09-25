# HOSIA quality harness

The local quality harness uses pytest for unit tests and standard-library validators for the ontology CSV files and generated JSONL drafts. GitHub Actions installs the development dependency and runs the unit tests plus ontology validation on pushes and pull requests.

## Setup and routine checks

From the repository root in PowerShell:

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
python scripts/validate/validate_ontology.py
```

## Validate generated drafts

Generated examples are intentionally excluded from Git. After running the EVREN generation pipeline, validate the local output explicitly:

```powershell
python scripts/validate/validate_dataset.py data/generated/evren-v0.1/hosia_v0.2_multilingual_ai_reviewed.jsonl --require-balanced
python scripts/validate/validate_dataset.py data/generated/evren-v0.1/hosia_v0.2_hard_negatives.jsonl --hard-negatives
```

The dataset validator checks required fields and types, configured intent and language values, draft review/training/privacy flags, unique IDs and language-message pairs, leakage of scenario groups across splits, hard-negative labels/split, and optional balanced intent coverage across TR/EN/DE/RU. It does not establish linguistic quality, semantic correctness, legal rights, or comprehensive PII absence; generated drafts still need human review.

The optional TF-IDF baseline requires scikit-learn. Install it separately with `python -m pip install -r requirements-ml.txt` before running `python scripts/evaluate_tfidf_baseline.py`.

The local `.env`, generated JSONL, API logs, and model outputs are ignored and are never needed by CI. CI exercises validator behavior with synthetic fixtures instead of downloading or publishing private/local dataset artifacts.
