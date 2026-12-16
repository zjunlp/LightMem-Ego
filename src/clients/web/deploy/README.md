# LightMem-Ego Frontend Deployment

This document describes how to deploy the LightMem-Ego web frontend as static files behind Nginx.

## Build Output

The frontend has three entries built together: `/`, `/memories/` and `/history-demo/`. Production files are generated into:

```text
web/dist/
```

The deployment server only needs the files in `dist/` plus an Nginx configuration that serves them and routes API requests to the backend.
Vite bundles the replay modules from `src/features/video_replay/`. Publish `dist/scenarios/` alongside the hashed assets.

## Build

```bash
cd src/clients/web
npm ci
npm test
npm run test:history
npm run build
```

If you need to point the frontend at a different backend, set `VITE_API_BASE_URL` before building:

```bash
VITE_API_BASE_URL=https://your-domain.example.com/api npm run build
```

On Windows PowerShell:

```powershell
$env:VITE_API_BASE_URL="https://your-domain.example.com/api"
npm run build
```

## Nginx Static Deployment

Copy the generated files to the web root:

```bash
sudo mkdir -p /var/www/lightmem-ego
sudo rsync -a web/dist/ /var/www/lightmem-ego/
```

Install the example Nginx config:

```bash
sudo cp deploy/nginx-online-web.conf.example /etc/nginx/conf.d/lightmem-ego.conf
sudo nginx -t
sudo systemctl reload nginx
```

Update `server_name`, TLS paths, and proxy settings in the Nginx config for your environment.
The example forwards `/api/` to `127.0.0.1:8000` and allows a 100 MiB request body, accommodating the backend's 95 MiB upload limit. Upload responses return a task receipt promptly; memory construction proceeds in the background.

Back up the existing web root before publishing. Copy hashed assets before updating entry HTML files, and preserve old hashed resources while existing browser tabs may still use them. The Docker frontend build also includes the sibling replay source and all three HTML entries.

## HTTPS Requirement

Browser camera, microphone, and WebRTC features require a secure context in production. Use HTTPS for public deployments. `localhost` is the usual browser exception for development.

## Backend Requirements

The backend must allow the frontend origin in its CORS configuration. For example, if the site is served from:

```text
https://lightmem-ego.zjukg.cn
```

then the backend CORS allowlist must include that origin.

The frontend expects the backend to expose the LightMem-Ego stream and query APIs:

```text
POST /stream/start
POST /stream/{session_id}/frame
POST /stream/{session_id}/audio_chunk
POST /stream/{session_id}/live/ingest/start
POST /stream/{session_id}/live/ingest/stop
GET  /stream/{session_id}/status
POST /ask/{session_id}
GET  /query_task/{task_id}
GET  /session/{session_id}/file?path=...
POST /video-uploads
GET  /video-uploads/{upload_id}
POST /video-uploads/{upload_id}/resume
GET  /session/{session_id}/demo-media
GET  /session/{session_id}/demo-video
GET  /session/{session_id}/memories
GET  /memories/sessions
PUT  /session/{session_id}/memories/30sec
POST /session/{session_id}/memories/30sec/rollback
GET  /session/{session_id}/memory-graph
POST /session/{session_id}/ask
GET  /session/{session_id}/status
GET  /session/{session_id}/query_warmup
POST /memory-imports
GET  /memory-imports/{task_id}
GET  /session/{session_id}/memories/{memory_id}/export?format=json
GET  /openapi.json
```

Video uploads and text-memory imports return task receipts and build memory in
the background. Keep their session directories on persistent storage and retain
the configured LLM and text-embedding services. The import service recovers
queued/processing jobs when the API starts. The existing query workers serve
questions once the new session is ready.

After publishing, check all three HTML entries and the `/api/openapi.json`
capability response through the same public proxy. Use a saved session to check
video seeking, memory navigation, editing/rollback, and a JSON record download.
See the [frontend workflows](../README.md) and [import/export
contract](../../../backend/docs/memory_import_export.md) for file limits and task states.

## Troubleshooting

- If camera or microphone access is unavailable, check HTTPS and browser permissions.
- If API requests fail, check `VITE_API_BASE_URL`, Nginx proxy routing, backend availability, and backend CORS settings.
- If refreshing a frontend route returns 404, ensure Nginx uses `try_files $uri $uri/ /index.html;`.
- If static assets return 404, confirm that the contents of `web/dist/` were copied to the configured web root.
- If upload, replay, import/export or compact task polling is unavailable, use the corresponding updated backend; copying frontend files does not install backend routes.
- Optional import/rename/export actions follow backend OpenAPI capabilities. They remain hidden if unsupported or capability discovery fails.

## Offline Browser Checks

```bash
cd src/clients/web
npx playwright install chromium
npm run test:browser
```

These tests use local API fixtures and a generated video; they do not contact a model or require private sessions. FFmpeg must be on PATH. CI can set `LIGHTMEM_BROWSER_EXECUTABLE` to an existing compatible Chromium binary. Screenshots and generated media stay ignored under `src/features/video_replay/tests/artifacts/`.


## Optional public Playground

Build with `VITE_PUBLIC_PLAYGROUND=1 npm run build` and the same-origin default `/api`. Run a separate single-process platform with `LIGHTMEM_PUBLIC_PLAYGROUND=1`, its own database and media root, and a server-managed model. Configure credentials in the service environment only. Public inference is billed to the deployment and sampled media can be sent to the model provider. See the [backend guide](../../../backend/docs/platform_v2.md).

Include `public-playground.http.conf` in the Nginx http context and `public-playground.locations.conf` in the HTTPS server. Adjust the allowed origin and Unix socket for your deployment. Keep the original v2 namespace behind authentication apart from health, capabilities and model compatibility. The ordinary HTTP example assumes trusted local access. Visitor cookies require HTTPS.

Only session endpoints use the visitor namespace. The gateway limits new sessions per IP and the API checks ownership for all session operations including event streams and media. The browser administrator toggle controls editing in the UI. Protect shared archive endpoints at the gateway according to your deployment's access policy.
