---
language:
- tr
- en
- de
- ru
license: other
task_categories:
- text-classification
- token-classification
pretty_name: HOSIA-Intent
size_categories: unknown
---

# HOSIA-Intent

> Draft Dataset Card — do not publish until the dataset license, source provenance and privacy review are complete.

## Dataset description

HOSIA-Intent is planned as a multilingual dataset for structured hospitality guest-message understanding: intent, entities, department, next action, and information dependency.

## Intended use

Research on multilingual hospitality intent analysis, routing and safe retrieval decisions. It is not for answering hotel-specific policies from model weights.

## Data fields

`id`, `language`, `user_message`, `intent`, `entities`, `department`, `action`, `information_dependency`, `contains_pii`, and `allowed_for_training`.

## Privacy and licensing

Only synthetic examples or materials released with compatible, documented rights may be included. Records containing personal or sensitive data are excluded. A final release will document collection, transformations, limitations, intended uses, and known biases.

## License

All rights reserved. Viewing the repository grants no permission to copy, modify, redistribute, train on, or otherwise use the dataset. Prior written permission from the copyright holder is required.
