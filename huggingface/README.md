---
title: HOSIA publication plan
emoji: "🏨"
colorFrom: blue
colorTo: indigo
sdk: static
pinned: false
---

# Hugging Face publication plan

Create two distinct Hub repositories once v0.1 has reviewed records and clear licensing:

1. `HOSIA-Intent` — a **dataset** repository for released, non-PII annotations and its Dataset Card.
2. `HOSIA-<base-model>-adapter` — a **model** repository for a trained LoRA/QLoRA adapter, tokenizer/configuration, evaluation results and Model Card.

Do not publish raw hotel material, guest messages, proprietary policies, access tokens, or model checkpoints until their origin and release rights are confirmed.

The project page may later link the GitHub source repository, Dataset Card, Model Card, benchmark report, paper/preprint, and a Space demo. Start with the dataset; publish a model only after reproducible evaluation.
