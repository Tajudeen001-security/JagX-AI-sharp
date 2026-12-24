# Security and deployment review

## Current security controls

- Production startup refuses to run without JAGX_API_KEY.
- Requests use constant-time comparison for the configured API key.
- External provider keys are read from server environment variables.
- Provider fallback is off by default to avoid unexpected cross-provider prompt transfer.
- Public chat requests cannot inject a system-role message.
- Inline image inputs are restricted to base64 JPEG, PNG, and WebP, decoded and inspected, and bounded by size and pixel count.
- Research content is inserted as untrusted reference material; system instructions tell the model not to follow instructions inside retrieved content.
- No endpoint sends commands to physical actuators, vehicles, drones, or robots.

## Important limitations

This is an early engineering baseline, not a production-ready public multi-user service.

1. JAGX_API_KEY is a single shared API credential. It is not an account, tenant, or end-user identity system.
2. Do not place JAGX_API_KEY in a browser bundle, mobile APK, desktop client, or public repository. Use a trusted backend until per-user authentication is implemented.
3. Rate limiting, per-user quotas, abuse detection, billing limits, and request concurrency controls are not implemented yet.
4. There is no durable audit log or observability pipeline yet.
5. There is no per-tenant data isolation or configurable retention policy because persistence has not been added.
6. Provider-specific tool calling, audio/video, and browser automation are not exposed by this starter.
7. The current research connector forwards user queries and retrieved material to the configured search provider. The model provider receives the resulting context.
8. The system prompt is not a substitute for application authorization or deterministic safety controls.
9. Claude Opus 5.6 currently requires 30-day data retention on the Claude API unless the organization qualifies for zero data retention. Confirm eligibility and contractual terms before routing sensitive public-sector, defense, customer, or personal data to this model.

## Before opening a public beta

- Add OAuth/OIDC or signed short-lived user sessions on the server.
- Add organization/tenant isolation and explicit role-based access control.
- Add distributed rate limiting and daily/monthly provider spend limits.
- Add request and output size limits at the edge, plus abuse monitoring.
- Add structured audit records with secret and personal-data redaction.
- Add a user-visible model/provider and data-processing disclosure.
- Add per-provider capability checks and explicit opt-in before sending data to another provider.
- Add dependency scanning, image/container scanning, secret scanning, and pinned production dependencies.
- Complete prompt-injection tests for every retriever and tool.
- Complete data-retention, deletion, export, and backup policies.
- Complete independent safety and privacy review before any government or safety-critical deployment.

## Before any device or vehicle pilot

The AI service must remain separate from deterministic safety control. Add a dedicated hardware gateway, verified device identity, least-privilege commands, emergency stop, watchdogs, geofence and force/speed limits, simulator and hardware-in-the-loop tests, independent safety review, and a qualified human operator. The LLM must not be the safety controller.
