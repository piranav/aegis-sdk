# Aegis SDK and coding assistant plugins

Use Aegis to check a tool call before running it and screen the result before returning it to a model. You need a reachable [Aegis platform](https://github.com/piranav/aegis-platform-oss) and credentials from its administrator.

| Integration | What to use |
| --- | --- |
| Custom Python runtime | [Gateway client](#custom-agent) |
| OpenAI Agents | [Function tool guardrails](#openai-agents) |
| Claude Agent SDK | [PreToolUse and PostToolUse hooks](#claude-agent-sdk) |
| Claude Code or Codex | [Install the assistant plugin](plugins/aegis/README.md) with an invitation code. No Python package installation is needed. |

## Which keys do I need?

- **Python gateway client** — register an agent under **Agents** in the Aegis
  dashboard and save its one-time `AEGIS_API_KEY`. This key authorizes gateway
  checks. A gateway-only client needs no model provider key.
- **OpenAI Agents or Claude Agent SDK** — configure model access separately in
  the agent runtime using [OpenAI](https://platform.openai.com/api-keys) or
  [Claude](https://platform.claude.com/keys/api-keys) credentials as applicable.
  Model calls can incur provider charges.
- **Claude Code or Codex plugin** — use the invitation code from the Aegis
  administrator and your usual host sign-in.
- **Platform operators** — configure [Jev and other platform keys](https://github.com/piranav/aegis-platform-oss#prerequisites-and-api-keys)
  on the server. Never distribute those keys to agents or plugin users.

## Install

Use Python 3.11+ in a virtual environment. From this checkout, choose the command for your runtime.

```sh
python -m pip install .
python -m pip install '.[openai-agents]'
python -m pip install '.[claude-agent]'
python -m pip install '.[openai-agents,claude-agent]'
```

The adapter tests use OpenAI Agents 0.27.0 and Claude Agent SDK 0.2.193 with mocked gateway responses. For reproducible installations pin a reviewed Git commit and lock the resolved dependencies in your application.

## Configure

Register your agent with the Aegis platform and supply its API key at runtime:

```bash
export AEGIS_API_URL=https://your-aegis-gateway.example
export AEGIS_API_KEY=your-agent-api-key
```

Use the final HTTPS endpoint. Redirects are rejected. Plain HTTP is limited to localhost, 127.0.0.1 and ::1. `http://127.0.0.1:8080` is the default for local
platform development. The SDK sends the agent key as a bearer token. Keep keys
out of source control.

To verify the key without making a model request, run `python examples/custom_agent.py`.
Check the decision in the dashboard audit log. A 401 or 403 means you should check the gateway, agent key and permissions. Stop the tool on gateway errors. Never print raw requests or credentials.

## Custom agent

```python
from aegis_sdk import ActionContext, AegisGatewayClient

with AegisGatewayClient.from_env() as client:
    decision = client.evaluate(
        ActionContext(
            agent_name="support-agent",
            tool_name="lookup_order",
            tool_args={"order_id": "example-order"},
        )
    )
    if not decision.allowed:
        raise RuntimeError("Aegis denied this tool call")

    # Execute the approved tool, then evaluate its result before exposing it.
    result = "Your order is in transit."
    output_decision = client.evaluate_result(decision.audit_id, result)
    if not output_decision.allowed:
        raise RuntimeError("Aegis denied this tool result")
    print(result)
```

## OpenAI Agents

```python
from agents import function_tool
from aegis_sdk import AegisGatewayClient
from aegis_sdk.integrations.openai_agents import (
    make_aegis_gateway_guardrail,
    make_aegis_gateway_output_guardrail,
)

client = AegisGatewayClient.from_env()


@function_tool(
    tool_input_guardrails=[make_aegis_gateway_guardrail(client)],
    tool_output_guardrails=[make_aegis_gateway_output_guardrail(client)],
)
def lookup_order(order_id: str) -> str:
    """Look up a shipping status."""
    return "In transit"


# Attach lookup_order to your Agent and close client after the run.
```

Guardrails must be attached to every function tool requiring governance. They
are not enforcement for hosted tools or an entire sandbox. Optional
`AegisRunHooks` records lifecycle events; its trace may contain sensitive tool
arguments/results and should be protected accordingly.

## Claude Agent SDK

```python
from claude_agent_sdk import ClaudeSDKClient
from aegis_sdk import AegisGatewayClient
from aegis_sdk.integrations.claude_agent import AegisClaudeGatewayProvider


async def main():
    with AegisGatewayClient.from_env() as gateway:
        options = AegisClaudeGatewayProvider(gateway).get_options(max_turns=3)
        async with ClaudeSDKClient(options=options) as client:
            await client.query("Run the governed workflow.")
            async for message in client.receive_response():
                print(message)
```

The provider attaches PreToolUse and PostToolUse callbacks. Input denials block
tool execution; output denials replace the result in the current SDK's
`hookSpecificOutput.updatedToolOutput`. Output checks run after the tool has
executed and cannot undo side effects. Use one provider per runtime/session and
retain default SDK permission controls. Do not override governance hook outputs
with permissive custom hooks.

## Confirming actions with the user

When an organization rule holds a tool call for review (`then escalate`), the OpenAI and
Claude integrations ask the person using the agent, in the conversation, with no extra code:

1. The call is not run. The agent is told to ask its user a plain-language question, for
   example "Deleting a customer record permanently removes their data. Should I go ahead?"
2. The user answers in the chat. The integration relays their next message (never the
   model's words) to the gateway.
3. A model on the Aegis side reads the reply in context ("No problem, go ahead" is a yes;
   "Yes, but the other one" is not). A yes lets the agent's retry of the exact same call
   (same tool and arguments) run once; anything else keeps it on hold. Activity records the
   question, the reply, how it was read, and who confirmed it (the `user_id` your
   `user_id_resolver` returns). Pending questions are stored by the gateway, so an Aegis
   restart doesn't lose them.

If the agent asks in its own words before calling the tool, its question goes with the
user's answer, so the user isn't asked twice. That counts only if the question named the
action (for example which record); a vague question gets Aegis's own question instead.

Clients can't approve calls themselves: `has_human_approval` is ignored unless it comes
from a confirmation the user gave. Rules that block still block. See
`examples/confirmation_chat` for a runnable chat.

## Session telemetry

Aegis can show each agent run as a session: the request, every model call with its
token usage, every governed tool call, and the answer. Usage is filterable by agent,
model, and customer in the dashboard's Sessions page.

```python
from aegis_sdk import AegisGatewayClient, AegisTelemetry, TokenUsage, bind_session

gateway = AegisGatewayClient.from_env()
telemetry = AegisTelemetry.from_client(gateway)
```

**OpenAI Agents**: pass the hooks to each run. Tool guardrails attached to the same run
are linked to its session automatically.

```python
from aegis_sdk.integrations.openai_agents import AegisRunHooks

hooks = AegisRunHooks(telemetry=telemetry)
with bind_session(customer_id="acme", end_user_id=user.id):
    result = await Runner.run(agent, prompt, hooks=hooks)
```

**Claude Agent SDK**: give the provider telemetry and wrap the message stream, which is
where Claude reports token usage and cost.

```python
provider = AegisClaudeGatewayProvider(gateway, telemetry=telemetry)
async with ClaudeSDKClient(options=provider.get_options()) as client:
    with bind_session(customer_id="acme"):
        await client.query(prompt)
        async for message in provider.instrument(client.receive_response()):
            ...
```

**Custom agents** report sessions directly:

```python
with telemetry.session(input=prompt, customer_id="acme") as session:
    response = llm.responses.create(model="gpt-4.1-mini", input=prompt)
    session.record_llm_call(
        model=response.model,
        call_id=response.id,
        usage=TokenUsage(
            input_tokens=response.usage.input_tokens, output_tokens=response.usage.output_tokens
        ),
    )
```

- `bind_session` attributes every session started inside it. Pass `session_id` to
  group several runs (for example, a chat's turns) into one session.
- `input_tokens` includes cached tokens; integrations normalize provider usage.
- Events are batched on a background thread and never block the agent. Network
  errors, 429s, and 5xx responses are retried with backoff. If the gateway stays
  unreachable until the bounded queue fills, new events are dropped rather than
  growing memory (`telemetry.exporter.dropped_events` counts them). Call
  `telemetry.shutdown()` before exit; an `atexit` hook also drains the queue.
- Prompts and answers are sent as previews (truncated by the gateway). Use
  `AegisTelemetry.from_client(gateway, capture_content=False)` to send metadata only.

### Attributing usage to customers

Aegis does not detect who a run is for; your code declares it. Wrap each run in
`bind_session` (or pass the same fields to `telemetry.session(...)`):

```python
with bind_session(
    customer_id=account.id,  # who the work is for: drives "usage by customer"
    end_user_id=user.id,  # the person inside that customer, if any
    attributes={"plan": "enterprise", "region": "eu"},  # extra dimensions to filter on
):
    result = await Runner.run(agent, prompt, hooks=hooks)
```

How it flows: the values are sent once, on the session's start event, and stored on
the Aegis session. Every model call, token count, and governed tool call in that run
is attributed through the session, so you tag the run, not each call.

| Field | Use it for | Avoid |
| --- | --- | --- |
| `customer_id` | Your stable account/tenant id (`acct_8812`) | Names, emails, or ids you might reissue |
| `end_user_id` | A stable, pseudonymous user id | Emails, phone numbers, names |
| `attributes` | Up to 32 low-sensitivity scalars (plan, region, feature) | Secrets, tokens, personal data |

Rules worth knowing:

- **One customer per session.** The first value Aegis receives wins; later events
  cannot reassign a session. If one process serves many customers, start a separate
  session (a separate `bind_session` block) per customer's work.
- **Untagged runs** are grouped as "No customer set" in the dashboard.
- **Ids are matched exactly.** `acme` and `ACME` are different customers, so use the
  same canonical id everywhere.
- **Attribution is self-reported.** Aegis records what your runtime sends and uses it
  for reporting only, never for access control. Set it from your application's
  authenticated context, not from model output or tool arguments.

## Agent inventory

Aegis keeps each agent's bill of materials: the models, tools, MCP servers, connectors
(hosted MCP), skills, plugins, and subagents it is configured with, and which of them
each run actually uses. The dashboard flags declared-but-unused components (excess
capability), used-but-undeclared ones (shadow dependencies), and MCP servers whose tool
definitions changed.

```python
from aegis_sdk import AegisInventory

inventory = AegisInventory.from_client(gateway)
```

**OpenAI Agents**: the hooks describe the whole agent graph (handoffs and agents-as-tools
included, MCP servers with their tools) and report usage guardrails can't see: MCP tool
calls, hosted connector calls, handoffs, and skills loaded through the shell tool.

```python
hooks = AegisRunHooks(telemetry=telemetry, inventory=inventory)
```

**Claude Agent SDK**: each session's `init` message becomes its manifest.

```python
provider = AegisClaudeGatewayProvider(gateway, telemetry=telemetry, inventory=inventory)
async for message in provider.instrument(client.receive_response()):
    ...
```

**Custom agents** describe themselves with `Component`:

```python
from aegis_sdk import Component

inventory.report_manifest(
    [
        Component.model("gpt-4.1-mini", provider="openai"),
        Component.mcp_server("github", transport="http", locator=url, tools=["create_issue"]),
    ]
)
inventory.record_usage([("mcp_server", "github"), ("tool", "create_issue")])
```

- Manifests are sent on a background thread and only when they change; a failed send
  is retried on the next report. Usage is batched like telemetry.
- Never pass credentials: components have no field for env, headers, or arguments, and
  `locator` is reduced to scheme, host, and path (or an executable name).
- A manifest replaces earlier ones with the same `scope` (default `runtime`).

See `examples/inventory_demo/` for a runnable agent with a local MCP server, a hosted
connector, a skill, and a governed function tool.

## Development and security

See [CONTRIBUTING.md](CONTRIBUTING.md) for tests, builds and plugin checks.
Read [SECURITY.md](SECURITY.md) before enabling telemetry or sending sensitive tool results.
The SDK and plugins use the [MIT license](LICENSE).
