---
title: "WitsV3 Architecture Documentation"
created: "2025-06-09"
last_updated: "2026-12-09"
status: "active"
---

# WitsV3 Architecture Documentation

## Documents

- **[paths-and-layout.md](paths-and-layout.md)** — three-bucket taxonomy (`docs/` vs `var/user_files/` vs `var/data/`)
- **[chat-stream.md](chat-stream.md)** — the events of `/api/chat` (the trace contract): every stream payload type, token streaming rules, what guests never see
- **[system-architecture.md](system-architecture.md)** — component overview (treat mid-2025 “status” sections as historical)

For live product status and install steps use the root [`README.md`](../../README.md).
For what to build next use [`../roadmap/suggested-features-2026-07.md`](../roadmap/suggested-features-2026-07.md).

## Guidelines

- Prefer updating the roadmap and README for user-facing changes  
- Add new durable design notes here; date them in the filename when transient  
- Link implementation docs under `../implementation/` when relevant  
