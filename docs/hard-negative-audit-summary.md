# HOSIA hard-negative audit summary

Date: 2026-09-25

## Method and result

All 80 public challenge examples were shuffled and presented to the three models currently available from the EVREN API: `deepseek-v4-flash`, `glm-5.3`, and `qwen3.8-flash-next`. Each model received the intent definitions and the guest messages, but not the current label or contrast target. The classifier's existing predictions and the labels under review were not included in the prompts.

- 2-of-3 majority matched the current label on 80/80 examples.
- All three models matched the current label on 74/80 examples.
- Six examples had one dissenting model; no labels were changed.
- The TF-IDF baseline predicted the contrast target instead of the current foil on 31/80 examples.

This is a blind, model-assisted second opinion, not human ground truth. Baseline errors indicate difficult distinctions; they do not establish that the foil label is wrong. Raw calls and the full row-level report are stored locally under ignored `data/generated/evren-v0.1/hard_negative_blind_audit.*` files.

## Dissenting examples

| Record | Current label | Dissent | Message intent boundary |
|---|---|---|---|
| `hn_00036` | `facility_opening_hours_request` | `hotel_information_request` | Indoor-pool time restrictions; facility access hours are the narrower label. |
| `hn_00019` | `hotel_information_request` | `facility_opening_hours_request` | Restaurant guest/reservation access, not opening hours. |
| `hn_00011` | `hotel_information_request` | `air_conditioning_issue` | How-to question about AC controls; no malfunction is reported. |
| `hn_00067` | `hotel_information_request` | `facility_opening_hours_request` | Asks whether airport shuttle service exists and its schedule; does not request a transfer. |
| `hn_00016` | `hotel_information_request` | `facility_opening_hours_request` | Asks about the hotel's AC operating schedule, not a fault. |
| `hn_00035` | `facility_opening_hours_request` | `hotel_information_request` | Asks about rooftop-bar closing times; facility opening hours are the narrower label. |

The existing labels appear consistent with the current intent definitions, but the rows stay unreviewed pending human adjudication.

## Next action

Use these boundaries when reviewing or generating future hard negatives: service fault vs usage/policy question; facility hours vs access rules; asking about transport availability vs arranging a transfer; and explicit reservation cancellation vs modification. This public challenge set is not an undisclosed benchmark holdout. Any formal benchmark needs a new reviewed, held-out set kept separate from public training artifacts.
