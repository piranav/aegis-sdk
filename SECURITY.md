# SDK security boundaries

The SDK transports actions/results to an authenticated Aegis gateway. It does not
contain the policy engine and does not enforce policies without a reachable
server. Gateway errors deny tool calls/results in the framework adapters.

Use HTTPS for remote gateways and protect agent API keys as credentials. Use
trusted application identity when resolving user IDs or human approval; tool
arguments are not proof of authentication or approval. Governance after execution
cannot reverse tool side effects.

Framework hooks and optional traces can retain arguments and results. Protect
logs and memory containing them. Attach guardrails to each governed function tool;
SDK function-tool guardrails do not cover provider-hosted tools.

Session telemetry sends prompt and answer previews unless `capture_content=False`.
Customer attribution (`customer_id`, `end_user_id`, `attributes`) is self-reported
by your runtime and used only for reporting; set it from authenticated application
context and use opaque identifiers rather than personal data.

Report suspected issues privately to the repository owner. Do not include active
credentials or sensitive action/result content in public issues.

## Assistant plugins

Use only invitations from a verified administrator. A connection code includes a gateway address. The plugin requires HTTPS for remote connections and refuses redirects. Treat invitation codes, host history and the state directory as sensitive. Keep the default per-assistant directory private. If overriding AEGIS_STATE_DIR, use a separate private directory for each assistant.

A connected plugin sends account and machine metadata, inventory, prompts, tool inputs, results and usage to the gateway. AEGIS_CAPTURE_CONTENT=0 disables session turn previews only. Local confirmation state can contain prompt text even with previews disabled. Interrupted sessions may leave files behind.

An absent, disabled or disconnected hook cannot enforce rules. Administrators should manage installation, check host permissions and select blocking behavior during outages where required. A post-tool decision cannot reverse side effects. For a lost device or suspected exposure revoke the subscription on the server.
