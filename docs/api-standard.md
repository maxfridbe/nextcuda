# The API standard: every HTTP route, classified

The rule (nextsycl's, docs/api-standard.md there, settled 2026-12-01; ported here 2026-12-07):

- **Public**: `POST /rpc/<kind>.<method>` - dotted names, POST only, every variable in the JSON body, answers
  `{"ok": true, "result": ...}` / `{"ok": false, "error": {...}}`, `Authorization: Bearer <token>`.
- **No exception under /rpc**: the binary methods are named and POSTed like the rest. `/rpc/blob.upload` takes a file's raw
  bytes as the body and `/rpc/blob.download` answers raw bytes (headers `X-Blob-Id`, `X-Blob-Size`, `X-Blob-Offset`), each
  with its variables in headers or the JSON body (no path variable, no Range), and errors in the usual envelope; `blob.stat`
  and `blob.delete` are plain JSON methods (docs/api/blob.md). No verb other than POST is served under /rpc.
- **Established standards** are the only other public routes: the OpenAI paths served (`/v1/models`,
  `/v1/chat/completions`, `/v1/images/generations`, `/v1/images/edits`, `/v1/audio/speech`, `/v1/audio/transcriptions`,
  `/v1/realtime`) and `GET /openapi.yml`.
- `/health` and `/cert.pem` stay as they are, everywhere.
- Pages - `/`, `/index.html`, `/roll`, `/open/<id>/...` - and their static files (`/ui/*`, `/static/*`) are not API routes.
- The file links answers give (`/v1/images/files/`, `/v1/audio/files/`, `/v1/video/files/`, `/v1/video/thumbs/`,
  `/v1/model3d/files/`, `/v1/audio/voices/`) are **deprecated** and allowed by name.
- **Everything else is internal and lives under `/internal_api/`**: called only by the box's own processes (the front
  door, the switcher, the studio, the daemon, the CLI) and by the pages for their own back ends. GET / POST, path ids
  and query strings are allowed there.

`cli/nextcuda/tests/architecture.rs` `every_route_follows_the_api_standard` reads every route the servers register and
fails on anything else. Its PENDING list (the routes still to move) is empty since the port; it stays as the ratchet.

## What the port moved (2026-12-07)

| server | before | now |
|---|---|---|
| front door | `GET /api/state`, `/api/config`, `/api/spec`; `POST /api/action` | `/internal_api/...` the same names |
| front door | `GET /api/runs/{id}`, `/openapi.json`, aliases `/openapi.yaml`, `/cert.crt` | removed |
| front door | `POST /v1/model3d/generate`, `/v1/model3d/rig` | removed (duplicates of `model3d.generate` / `model3d.rig`) |
| image | `GET /api/gpu`, `/api/info`, `/api/progress`, `/api/history`; `POST /api/cancel` | `/internal_api/...` |
| image | `POST /v1/images/upscale`, `/remove-background`, `/svg-fit`, `/describe` | `POST /internal_api/images/...` |
| image | `POST /v1/videos/upscale`, `/v1/videos/depth`; `POST /v1/ocr` | `/internal_api/videos/...`; `/internal_api/ocr` |
| image | aliases `/models`, `/images/generations`, `/images/edits` | removed (the `/v1/` paths stay) |
| audio | `/api/gpu`, `info`, `progress`, `history`, `cancel`, `voices`, `voices/add`, `voices/remove` | `/internal_api/...` |
| audio | `POST /v1/audio/edit`, `/v1/audio/isolate` | `POST /internal_api/audio/edit`, `/internal_api/audio/isolate` |
| audio | aliases `/models`, `/audio/speech`, `/audio/transcriptions`, `/realtime` | removed |
| 3D | `/api/gpu`, `info`, `progress`, `history`, `cancel` | `/internal_api/...` |
| 3D | `POST /v1/model3d/generate`, `/v1/model3d/rig`; alias `/models` | `POST /internal_api/model3d/...`; removed |
| chat server | `GET /status`; `/server/status`, `/server/requests[/{id}]`, `/server/cache`, `POST /server/cache/clear`, `/server/shutdown` (socket only) | `/internal_api/status`; `/internal_api/server/...` (still socket only) |
| chat server | `POST /api/chat`; aliases `/models`, `/chat/completions` | `POST /internal_api/chat`; removed |
| switcher | `GET /keep`; any `*/models`; every `/images/*`, `/v1/images/*` passed to the image server | `GET /internal_api/keep`; `GET /v1/models`; `POST /v1/images/generations|edits` and the `/v1/images/files/` links only |
| video studio | `/api/*` (gpu, summary, engines, canvases, plan, status, list, templates, films, join, timeline, scene, clip, job/{name}, types.ts, upload, gen, queue/pause, queue/clear, scene/import) | `/internal_api/...` the same names |
| video studio | `/engine/*` (passed to the daemon); `GET /out/{name}`, `/thumb/{name}` | `/internal_api/engine/*`; `/internal_api/out/{name}`, `/internal_api/thumb/{name}` (new answers link there; an old record's `/out/` link is still read) |
| video daemon (socket) | `/engine/status`, `gpus`, `jobs`, `jobs/{id}`, `jobs/{id}/cancel`, `jobs/{id}/remove`, `keep`, `unload`, `shutdown` | `/internal_api/engine/...` |

Where this differs from nextsycl: the engine servers' OpenAI-shaped routes (`/v1/models`, `/v1/images/generations` ...)
stay where they are here (OpenAI's own paths are public by the rule), and the studio's `POST /rpc/<method>` envelope
was not renamed. The daemon and the studio come from the same binary as everything else, so they move together on a
deploy.

Change a route: edit its `#[route]`, run `cargo run -p nextcuda -- gen-api`, commit what it writes (the documents in
docs/api/ and the pages' `src/gen/` clients).
