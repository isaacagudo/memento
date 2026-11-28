# 0006. Places from image content through optional plugins

- Status: Accepted
- Date: 2026-11-28

## Context

Many old photos have no GPS and no sibling with GPS. Vision services (Gemini, Cloud Vision landmark detection) can
estimate a place from what the picture shows, but they cost quota, can be wrong, and receive personal pictures.
New services will appear, so memento should not be tied to one.

## Decision

- Location help is provided by **plugins**, one or more per capability (`geolocate`, `landmark`, `reverse_geocode`,
  `faces`), registered through the entry-point group `memento.plugins`, all returning the same place record.
- Services are **off by default**; the user enables each one with their own key, stored in the system keychain.
- memento sends **one representative per scene** (sharp, wide, few faces), escalates only when unsure, and spreads
  the answer to the scene as candidates. Answers are cached by content hash, service, model and prompt version.
- Before upload, **faces are blurred locally** (on by default) and the copy is resized and stripped of metadata.
- Results are candidates with a confidence, never written directly.

## Consequences

- Details in [features/places.md](../features/places.md).
- An offline `geolocate` plugin (GeoCLIP, StreetCLIP) can replace the cloud for users who want nothing to leave
  the machine.
- Each remote plugin must declare what it sends, so the interface can show it before a run.
