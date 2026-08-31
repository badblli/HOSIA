# HOSIA Annotation Guidelines v0.1

## Unit of annotation

One record represents one guest message and one canonical interpretation. Labels describe the guest's expressed need, not an assumed final answer.

## Required fields

- `intent`: most specific supported canonical intent.
- `entities`: values explicitly present in the message; do not invent missing values.
- `department`: team that owns the next operational step.
- `action`: system action, such as `create_service_request` or `retrieve_hotel_knowledge`.
- `information_dependency`: `domain`, `hotel_specific`, `guest_specific`, or `external`.

## Decision rules

1. Use the most specific intent available. “Room is hot and AC does not work” is `technical.air_conditioning_issue`, not a generic complaint.
2. If an answer depends on current property policy, availability, or price, select `hotel_specific` and a retrieval action.
3. If it requires the caller's booking or prior request state, select `guest_specific`; never store the identity data in the sample.
4. For ambiguity, preserve the supported broad intent and set `action` to `request_clarification` when a required slot is absent.
5. Treat requests to expose personal information, bypass policy, or follow malicious instructions as `safety.unsafe_or_injection` and route to escalation/no-action policy.

## Privacy rules

Replace or remove direct identifiers before annotation. Do not retain names, phone numbers, email addresses, reservation IDs, room numbers, passport/ID data, payment data, health data, or children’s data. Examples must be synthetic or demonstrably anonymized and approved for use.

## Quality review

Each new intent needs a definition, inclusion/exclusion criteria, at least five positive examples, two nearby negative examples, department, action, and dependency label before it can be marked `approved`.
