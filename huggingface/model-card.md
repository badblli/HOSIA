---
language:
- tr
- en
- de
- ru
library_name: peft
tags:
- hospitality
- intent-classification
- multilingual
---

# HOSIA adapter — draft Model Card

> Draft only. No trained model is included in this repository.

## Planned model

A LoRA/QLoRA adapter for a compatible multilingual open-weight base model. Its purpose is structured hospitality routing, not storage of hotel-specific or guest-specific facts.

## Evaluation required before release

Report base-model, generic-SFT and ontology-guided-SFT performance on held-out semantic groups: intent accuracy, entity F1, department routing accuracy, action accuracy, information-dependency accuracy, structured-output validity, multilingual consistency and privacy/safety cases.

## Limitations

The adapter must be used with application-layer validation, an approved retrieval source for live hotel facts, and human escalation for operational or safety-critical cases.
