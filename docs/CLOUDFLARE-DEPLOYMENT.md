# Cloudflare deployment — JagX AI Sharp

## Deployed service

- Worker: `jagx-ai-sharp`
- Workers account subdomain: `gbadamositajudeenwan`
- Base URL: `https://jagx-ai-sharp.gbadamositajudeenwan.workers.dev`
- Main model: `@cf/qwen/qwen3.8-27b`
- Cloudflare bindings: Workers AI (`AI`) and `CHAT_LIMITER`
- Rate limiter: 12 inference requests per 60 seconds per IP key, per Cloudflare location. Cloudflare documents that this binding is approximate and not a strict global cap.
- Worker observability: enabled at 20% sampling. The Worker does not log request bodies or prompts.
- Conversation persistence: disabled.
- Model Gateway caching: not enabled for private prompts.

The Worker was deployed on 24 December 2026. The existing `jagx-ai-v2` and `jagx-ota` Workers were left untouched.

## One-time secret setup

The Worker intentionally rejects all inference requests until its private API secret is configured. Do not remove authentication.

### Dashboard route

1. Open Cloudflare Dashboard → Workers & Pages.
2. Open `jagx-ai-sharp`.
3. Open Settings → Variables and Secrets.
4. Add a new secret named `JAGX_API_KEY`.
5. Set its value to the key delivered privately with this deployment handoff.
6. Save and deploy the Worker.

### Wrangler alternative

From the repository root:

~~~bash
npx wrangler secret put JAGX_API_KEY --name jagx-ai-sharp
~~~

Paste the same key when prompted. Do not commit it to GitHub or put it in a browser bundle, Android APK, or iOS app.

## Endpoints

| Method | Route | Authentication |
|---|---|---|
| GET | `/health` | Public |
| GET | `/v1/capabilities` | Public |
| POST | `/v1/chat` | Bearer key |
| POST | `/v1/agent/run` | Bearer key |
| POST | `/v1/vision/analyze` | Bearer key |
| POST | `/v1/robotics/plan` | Bearer key |

Example chat request:

~~~bash
curl -X POST "https://jagx-ai-sharp.gbadamositajudeenwan.workers.dev/v1/chat" \
  -H "Authorization: Bearer $JAGX_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "mode": "coding",
    "reasoning_effort": "high",
    "messages": [{"role": "user", "content": "Write a tested Python function to parse CSV safely."}]
  }'
~~~

Image analysis uses multipart form data with a `file` field and optional `question` field. The direct chat route also accepts validated base64 JPEG, PNG, and WebP image parts.

## Connect the existing JagX Python backend

Set these server-side environment variables on the backend that serves the JagX app:

~~~dotenv
JAGX_DEFAULT_PROVIDER=cloudflare
JAGX_CLOUDFLARE_AI_BASE_URL=https://jagx-ai-sharp.gbadamositajudeenwan.workers.dev
JAGX_CLOUDFLARE_AI_API_KEY=<same-worker-secret>
~~~

The Python gateway now has a `cloudflare` provider adapter that forwards the server-owned system instructions and user/assistant conversation to the Worker. The secret stays on the backend.

## Model and billing notes

The selected Workers AI model is Cloudflare-hosted Qwen 3.8 27B. Cloudflare's model page currently lists vision, reasoning, function calling, zero data retention, a 262,144-token context window, and unit pricing of $0.45 per million input tokens and $3.20 per million output tokens. Actual cost depends on token use and current account pricing.

No paid model inference was run during deployment. The free `/health` and `/v1/capabilities` endpoints do not invoke the model.

## Current limitations

- Video and audio input/output are not enabled on this Worker yet.
- There is no live camera, browser, mouse, keyboard or desktop control.
- The bounded agent loop has only three tools: calculator, project-plan generator, and capability lookup. These tools do not run code, write files or deploy systems.
- The robotics endpoint returns simulation-only proposals. It cannot actuate a robot or vehicle.
- The Worker does not persist chat history or user memory.
- The model is a managed Cloudflare-hosted Qwen model, not a JagX-trained checkpoint. The private JagX model registry and Qwen4 fine-tuning route remain separate.

## Security notes

- All inference endpoints require a long random bearer secret.
- Request body limit: 8 MB; image limit: 5 MB.
- Images are checked for JPEG/PNG/WebP signatures.
- User-supplied system-role messages are rejected; trusted instructions are added by the server.
- The tool allowlist is fixed in code, and there is no arbitrary shell, browser, or hardware tool.
- Per-IP rate limiting is approximate and location-scoped; use account-level quotas and stronger identity-aware limits before a public launch.
- Keep the bearer secret on a server only. A mobile app or website must authenticate users with its own backend and call this Worker through that backend.
