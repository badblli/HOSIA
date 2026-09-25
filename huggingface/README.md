---
title: HOSIA publication plan
emoji: "🏨"
colorFrom: blue
colorTo: indigo
sdk: static
pinned: false
---

# Hugging Face publication plan

## Current staging status

`badblli/HOSIA-Intent` is a public dataset repository. The current draft now covers 10 intents × 25 scenarios × 4 languages (TR/EN/DE/RU), plus a separate 80-example hard-negative challenge set and a development-only TF-IDF report. It remains unreviewed and is not approved for training or benchmark claims. Every record is marked `reviewed: false` and `allowed_for_training: false`.

EVREN assisted generation and validation. Its dashboard currently has no text dataset upload modality for this account, so EVREN is not the dataset host.

## Planned repositories

Keep intended release artifacts separate:

1. `HOSIA-Intent` — a **dataset** repository for reviewed annotations and its Dataset Card.
2. `HOSIA-<base-model>-adapter` — a **model** repository for a trained LoRA/QLoRA adapter, tokenizer/configuration, evaluation results, and Model Card.

Do not publish raw hotel material, guest messages, proprietary policies, access tokens, or model checkpoints until their origin and release rights are confirmed.

The project page may later link the GitHub source repository, Dataset Card, Model Card, benchmark report, paper/preprint, and a Space demo. Publish a model only after reproducible evaluation and release approval.
