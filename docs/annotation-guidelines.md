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

## Near-negative intent boundaries (provisional)

Use these distinctions when two nearby intents appear plausible:

- `air_conditioning_issue` requires a reported malfunction or inability to achieve the expected room temperature. Questions about operating the controls, schedules, or hotel rules belong to `hotel_information_request` unless a fault is stated.
- `facility_opening_hours_request` is for when a named facility opens/closes or its operating schedule. Access eligibility, reservation requirements, and general availability belong to `hotel_information_request` unless the guest asks to make a reservation.
- `transfer_request` means the guest wants a taxi, shuttle, or transfer arranged. Asking whether the hotel offers a transfer or what it costs/schedule is information-seeking and does not itself request a booking.
- `booking_cancel` requires an expressed cancellation. Changing dates, occupancy, or room type while retaining a booking is `booking_modify`. Interpret negation explicitly; mentioning “cancel” does not mean the guest wants cancellation.
- `extra_towel_request` asks for additional/replacement towels. A request to clean or tidy the room without asking for towels is `room_cleaning_request`.

These are draft clarifications informed by the EVREN blind audit, not human-validated policy. Preserve uncertainty and keep records unreviewed until an annotator confirms the rules.

## Privacy rules

Replace or remove direct identifiers before annotation. Do not retain names, phone numbers, email addresses, reservation IDs, room numbers, passport/ID data, payment data, health data, or children’s data. Examples must be synthetic or demonstrably anonymized and approved for use.

## Quality review

Each new intent needs a definition, inclusion/exclusion criteria, at least five positive examples, two nearby negative examples, department, action, and dependency label before it can be marked `approved`.
