# LightMem-Ego Application Wire Protocols

Version: `1.0.0`

Cross-language JSON Schemas defining the authoritative wire contract between Clients (Web, Rokid Glasses, Mobile) and Backend Ingress/API services.

## Schemas

- `schemas/observation.schema.json` — Unified multimodal Observation envelope (`image`, `video`, `audio`, `text`, `sensor`) with source/arrival timestamps and clock domain ID.
- `schemas/stream.schema.json` — Stream lifecycle and ingest ack / status contract.
- `schemas/session.schema.json` — Agent Session creation, frozen configuration snapshot, and bound harness metadata.
- `schemas/capture_profile.schema.json` — Client capture budget & telemetry feedback contract.
- `schemas/capability.schema.json` — Harness, Model, and Transport capability descriptor for compatibility negotiation.
- `schemas/memory.schema.json` — Capability-driven memory record envelope.
- `schemas/event.schema.json` — Session-scoped bidirectional agent event envelope (`agent.response`, `agent.proactive_alert`, `task.updated`, `memory.updated`, `stream.status`).
