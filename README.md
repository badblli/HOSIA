# HOSIA

**HOSIA — Hospitality Ontology for Semantic Intent Analysis** is a research project for multilingual hospitality AI. It studies whether an ontology-guided dataset and supervised fine-tuning improve intent detection, entity extraction, department routing, tool selection, and safe knowledge handling for hotel guest messages.

The project intentionally separates stable behaviour from changing hotel facts:

> Fine-tune the behavior, retrieve the knowledge, protect the identity.

## Research question

Can a multilingual hospitality ontology improve structured understanding and operational routing in small open-weight language models compared with a base model and generic SFT?

## Scope for v0.1

- Languages: Turkish, English, German, Russian
- Domain: hotel guest interactions
- Outputs: canonical intent, entities, department, action, and information dependency
- Safety: no raw personal data in the training dataset; hotel-specific facts are retrieved at runtime

## Repository map

| Path | Purpose |
| --- | --- |
| `docs/` | research plan, methodology, annotation guidance and quality harness |
| `ontology/` | versioned concepts, relations, intents and multilingual lexical mappings |
| `data/config/` | canonical intent definitions used by the validators and generation scripts |
| `data/generated/` | local synthetic drafts and audit logs; ignored by Git |
| `scripts/validate/` | ontology and generated-dataset validation tools |
| `huggingface/` | Dataset Card source and Hub publication notes |

## Quick start

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
python scripts/validate/validate_ontology.py
```

The ontology and dataset validators use only Python's standard library. The dataset validator commands for ignored local JSONL files are documented in [the quality harness guide](docs/quality-harness.md).

## Current project status

The ontology seed currently contains 40 concepts, 40 relations, and 80 multilingual lexical mappings. A synthetic draft covering 10 intents × 4 languages × 25 scenarios (1,000 records), an 80-record hard-negative set, and a development-only TF-IDF report are published at [Hugging Face](https://huggingface.co/datasets/badblli/HOSIA-Intent). They remain unreviewed and are not approved for training or benchmark claims. The public hard-negative file is not an undisclosed benchmark holdout. Generated examples and model audit logs are excluded from this Git repository. See [dataset-generation progress](docs/dataset-generation-progress.md), [the hard-negative audit summary](docs/hard-negative-audit-summary.md), [the quality harness](docs/quality-harness.md), and [the roadmap](docs/project-roadmap.md).

## Contributing and data ethics

Never commit guest identifiers, booking data, room numbers, payment data, passport/identity data, or unredacted conversations. Every external source must have a documented usage right before inclusion.

## License

HOSIA is published under a proprietary **all-rights-reserved** license. Viewing the repository grants no right to copy, modify, train on, redistribute, or commercially use its contents; prior written permission from the copyright holder is required. See [LICENSE](LICENSE).

See [the roadmap](docs/project-roadmap.md), [annotation guidelines](docs/annotation-guidelines.md), and the [Hugging Face publication plan](huggingface/README.md).
