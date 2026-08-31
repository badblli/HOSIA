# HOSIA

**HOSIA — Hospitality Ontology for Semantic Intent Analysis** is an open research project for multilingual hospitality AI. It studies whether an ontology-guided dataset and supervised fine-tuning improve intent detection, entity extraction, department routing, tool selection, and safe knowledge handling for hotel guest messages.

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
| `docs/` | research plan, methodology and annotation guidance |
| `ontology/` | versioned concepts, relations, intents and multilingual lexical mappings |
| `data/examples/` | small public, schema-valid examples only |
| `scripts/validate/` | ontology and dataset validation tools |
| `huggingface/` | Dataset Card and Model Card drafts for future Hub releases |

## Quick start

```powershell
python scripts/validate/validate_ontology.py
```

The validator uses only Python's standard library. It checks IDs, parent references, duplicate concepts, relation endpoints, and lexical mappings.

## First milestone

Build and review **Hospitality Ontology v0.1**: 100–150 canonical concepts with multilingual labels, relations, definitions and source notes. Only after that should corpus-scale annotation and model training begin.

## Project status

Early research / ontology-engineering stage. The included records are illustrative seed data, not a training corpus and not performance claims.

## Contributing and data ethics

Never commit guest identifiers, booking data, room numbers, payment data, passport/identity data, or unredacted conversations. Every external source must have a documented usage right before inclusion.

## License

HOSIA is published under a proprietary **all-rights-reserved** license. Viewing the repository grants no right to copy, modify, train on, redistribute, or commercially use its contents; prior written permission from the copyright holder is required. See [LICENSE](LICENSE).

See [the roadmap](docs/project-roadmap.md), [annotation guidelines](docs/annotation-guidelines.md), and the [Hugging Face publication plan](huggingface/README.md).
