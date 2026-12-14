# Aegis plugin for coding assistants

Connects a person's company-managed coding assistant to their organization's Aegis.
IT sees the subscription as connected, the person's team and personal rules apply to
the tool calls and prompts delivered to its hooks, and IT is told when the plugin goes quiet.

Supported: **Claude Code** and **Codex**. One plugin directory serves both.

## Install

Use Python 3.9+ and a current client with plugin hooks enabled. Accept codes only from your administrator. A code identifies the gateway that will receive your data. Use the final HTTPS gateway URL, with HTTP reserved for loopback development. Redirects are rejected.

The marketplace commands install the version published on the configured repository branch. For a local checkout see the [development checks](../../CONTRIBUTING.md).

**Claude Code**

```bash
claude plugin marketplace add https://github.com/piranav/aegis-sdk.git
claude plugin install aegis@aegis
```

The HTTPS URL works without a GitHub SSH key; the `piranav/aegis-sdk` shorthand tries
SSH first.

**Codex** (update Codex first if `codex plugin` is not recognized)

```bash
codex plugin marketplace add piranav/aegis-sdk
codex plugin add aegis@aegis
```

Then, in Codex, send `/hooks` and trust the Aegis hooks.

Then start a new session and send this as a message:

```text
aegis connect aegc_...
```

`aegis status` and `aegis disconnect` work the same way. The plugin answers these
locally when hooks are active. Confirm the hooks are installed and trusted before sending any code. The host may retain message history. Check the server shown by `aegis status` against your invitation. Disconnect and contact IT if it differs.

## What it does

| Event | Behavior |
| --- | --- |
| Session start | Reports liveness and, when it changed, the assistant's inventory; reminds the person to connect if they haven't |
| Prompt | Answers `aegis ...` commands; evaluates other prompts and blocks denied ones |
| Before a tool call | Allow, deny, or ask the person when a rule needs their OK (below) |
| After a tool call | Evaluates the result against output rules |
| End of a turn | Reports the turn's model usage, and its request and final answer (first 4,000 characters each) so the session shows them |
| Session end | Reports the session ended |

Set `AEGIS_CAPTURE_CONTENT=0` in the assistant environment to disable turn previews. Prompt evaluation still sends up to 32,000 characters to the gateway. Tool arguments, results, confirmation messages and usage data also leave the machine. The plugin temporarily stores the latest prompt for confirmations and reads local transcripts for usage reporting. See [security and privacy](../../SECURITY.md).

When a rule needs the person's OK before a call runs, Claude Code shows its own
permission prompt with Aegis's question, and the plugin tells Aegis when the person
allowed the call. Codex can't show that prompt yet, and Claude Code skips it when
permission prompts are turned off, so there the agent asks in the conversation and the
person's next message is sent to Aegis as their answer. A model on the Aegis side reads
the answer in context; a yes lets that exact call run once. If the agent already asked in
its own words, its question goes with the answer, so the person isn't asked twice.

Each tool call is sent with its canonical action (`file.read`, `file.write`,
`shell.exec`, `mcp.call`, `web.fetch`) and the files it touches, so one rule can hold
across assistants.

At session start the plugin also reports what the assistant is set up with in the
current project: MCP servers, enabled plugins (with their skills, subagents, and MCP
servers), skills, subagents, and the default model, read from the same files the
assistant reads (`~/.claude.json`, `.mcp.json`, Claude settings and plugin installs,
`~/.codex/config.toml`, the Codex plugin cache, and skills folders). Only names and
locations are sent: never server environment variables, headers, arguments, or tokens,
and URLs are reduced to scheme, host, and path. A manifest is sent only when it changed.
Each adapter names its `Scanner` in `aegis_plugin/inventory.py`.

Keys are stored per assistant at `~/.aegis/<assistant>/credentials.json` (mode 0600).
Requires `python3` (standard library only). If Aegis is unreachable, the plugin follows
the organization's setting: allow with a warning, or block. Authentication failures block prompts and pre-tool events when the plugin is connected. Disconnected clients can run without checks.

To make the plugin mandatory, deploy it through managed configuration: Claude Code
managed settings (`enabledPlugins`, `strictKnownMarketplaces`) or Codex
`requirements.toml`.

## Adding an assistant

Add an adapter in `scripts/aegis_plugin/adapters.py` (event names, canonical tool
actions, account details, decision formats, and a `Scanner` for its configuration), a hooks file that calls
`aegis.py hook <assistant> <Event>`, and the assistant's manifest. The engine,
connection handling, and API client are shared.


## Troubleshooting

- If the plugin is silent, start a new session and check the hook trust settings and availability of `python3` in the assistant environment.
- If a code is rejected, verify the assistant matches the invitation. Ask IT for a new code if yours expired or was used.
- If the gateway times out, check network access and the configured URL. The default request timeout is eight seconds. Set `AEGIS_TIMEOUT_SECONDS` below the host hook timeout.
- To remove access, run `aegis disconnect`, then uninstall through the host plugin manager. Ask IT to revoke the subscription if credentials may have been exposed.

Distributed under the [MIT license](../../LICENSE).
