# Cursor Agent CLI (`cursor_agent`)

Direct LiteLLM provider for the **Cursor Agent CLI** Connect route. This is
**not** [Cursor Cloud Agents](/docs/pass_through/cursor).

| Property | Details |
|----------|---------|
| Provider | `cursor_agent` |
| Turn host | `https://agentn.global.api5.cursor.sh` |
| Turn RPC | `POST /agent.v1.AgentService/Run` (HTTP/2 Connect) |
| Dashboard / auth host | `https://api2.cursor.sh` |
| Credential | `CURSOR_AUTH_TOKEN` or `CURSOR_API_KEY` |
| Not used | `CURSOR_CLI_KEY`, Cloud Agents `cursor`, `CURSOR_API_BASE` |

Cloud Agents stay on `custom_llm_provider="cursor"` and
`LITELLM_PROXY_BASE_URL/cursor`. Do not send Agent CLI turns through
`/cursor` or `api.cursor.com`. This route is not `openai_like`.

## Inbound CLI intercept (`--agent-endpoint`)

The default CLI turn is HTTP/2 Connect `POST /agent.v1.AgentService/Run` on
Cursor `agentn` (`https://agentn.global.api5.cursor.sh`). LiteLLM intercepts
that turn only when the client passes hidden `--agent-endpoint <url>` at a
named container (`:4000` prod `cursoral`, `:4001` dev `cursoralt`, `:4011`
alpha `cursorala`). The flag has no environment twin; do not invent
`CURSOR_AGENT_ENDPOINT`.

`CURSOR_API_ENDPOINT` / `--endpoint` is dashboard login on
`https://api2.cursor.sh` only. Pointing it at a LiteLLM host drops stored
`api2` login and never intercepts HTTP/2 `Run`. A mis-aimed dashboard
override is an auth/login failure, not a successful turn intercept. Default
(no `--agent-endpoint`) still uses server `agentnUrl` / `agentUrl`, not
LiteLLM `/cursor`.

Host wrappers pass `--agent-endpoint` and must not set `CURSOR_API_ENDPOINT`
to LiteLLM. Example:

```bash
cursor-agent --agent-endpoint http://127.0.0.1:4011 --print "hello"
```

Inbound `Run` requires HTTP/2. HTTP/1.1 on that path is rejected (`505
http2_required`). Named containers start Hypercorn (`--run_hypercorn`) so
prior-knowledge HTTP/2 can complete the handshake without converting the
whole proxy. HTTP/1.1 `RunSSE` + `BidiAppend` is a compatibility lane, not
the first inbound landing and not a substitute for HTTP/2 `Run`.

Inbound auth is `Authorization: Bearer <accessToken>` from stored login /
`CURSOR_AUTH_TOKEN`. `CURSOR_CLI_KEY` does not authenticate the route.
Cloud Agents Basic `API_KEY:` is unchanged on `/cursor` and is not accepted
here. Raw `CURSOR_API_KEY` is not sent as the Connect credential; API-key
exchange stays on `api2`.

Healthy inbound Connect diagnostics (`lifecycle`, Run/RunSSE start, opened
stream, agentn response/data/EOF, auto-answered `request_context`, wrote
agentn bytes, forwarded bytes) are DEBUG. Named containers keep
`AAWM_CURSOR_AGENT_CLI_INBOUND_DEBUG=0`. Exact `1` promotes those same
messages to INFO for a debug window. WARNING/ERROR (stream closed, connect
or proxy failures) stay visible.

`session_history` / Langfuse rows for inbound `Run` use provider
`cursor_agent_cli_inbound`, tags `route:cursor_agent_cli_inbound` /
`inbound-versus-outbound:inbound`, and metadata
`inbound_versus_outbound=inbound`. They are not outbound `cursor_agent`
adapter rows (`codex-cursor-agent-aiserver-adapter`) and not Cloud Agents
`cursor:agent:*` `/v0` operations. Inbound turns do not write candidate-loop
tool-activity rows.

## API key

The raw API key is **not** the request credential. LiteLLM sends
`Authorization: Bearer <accessToken>`.

```python
import os

os.environ["CURSOR_API_KEY"] = ""          # raw key; sent as Bearer until exchanged
# or
os.environ["CURSOR_AUTH_TOKEN"] = ""       # already an access token
```

`CURSOR_AUTH_TOKEN` is preferred over `CURSOR_API_KEY`. `CURSOR_CLI_KEY` is
ignored.

## Sample usage

```python
from litellm import completion
import os

os.environ["CURSOR_API_KEY"] = ""
response = completion(
    model="cursor_agent/composer-2.5",
    messages=[{"role": "user", "content": "hello from litellm"}],
)
print(response)
```

Supported first slugs: `composer-2.5`, `cursor-grok-4.7-high`. Catalog keys
are `cursor_agent/composer-2.5` and `cursor_agent/cursor-grok-4.7-high`.

The `cursor-grok-4.7-high` selector resolves to `grok-4.7` with the native
`reasoning_effort=high` parameter. It does not change the published model ID.

Composer 2.5 standard is not Fast (`composer-2.5-fast`) and is not xAI
`grok-composer-2.5-fast`. Cursor Grok 4.7 is not `oa_xai/grok-4.6` or
`xai/grok-4.6`. Alias YAML uses `provider: cursor_agent` with
`codex_cursor_agent_aiserver_adapter` /
`anthropic_cursor_agent_aiserver_adapter`. Cloud Agents `cursor` stays
untouched.

Public Cursor list rates (2026-08-19, `https://cursor.com/docs/models-and-pricing`)
are stored as reference-only catalog rows with
`actual_invoice_cost_known=false`:

| Catalog key | Input / M | Cache read / M | Output / M |
|---|---:|---:|---:|
| `cursor_agent/composer-2.5` | $0.50 | $0.20 | $2.50 |
| `cursor_agent/cursor-grok-4.7-high` | $2.00 | $0.50 | $6.00 |

Cursor Grok 4.7 uses the $2/$0.50/$6 standard tier for prompts up to and
including 256K input tokens. Cursor documents a long-context tier above 256K
input tokens, through 500K input tokens, at $4/$1/$12 per million
input/cache-read/output tokens. Cache-write pricing is not published and is
omitted from both reference rows.

These are not Cursor Models pool / subscription invoice economics. Do not
bake the temporary Grok 4.7 launch discount into the cost map. Alias
dispatch for these families uses official schema field 2,
`UserMessageAction.requestContext`. For a fresh clean dispatch, LiteLLM
intentionally sends that field as an empty message (`requestContext: {}`).
The official CLI normally computes and populates `RequestContext` from local
context; it does not itself prove an explicit `{}` send. AgentRunRequest field
12 is never sent. The direct `cursor_agent` provider route remains available.

Direct OpenAI-compatible Responses requests for both catalog keys use the
Cursor Agent aiserver adapter. The same dispatch applies with Codex OAuth
inventory and with ordinary API-key ingress. LiteLLM records the requested
catalog key as the selected model and attributes session history to
`cursor_agent`. For `cursor_agent/cursor-grok-4.7-high`, Cursor receives
`grok-4.7` with high effort and Fast mode disabled. The published catalog key
remains unchanged.

## Monthly usage

Account-scoped monthly included spend is read from Dashboard Connect
`POST /aiserver.v1.DashboardService/GetCurrentPeriodUsage` on
`https://api2.cursor.sh`. That RPC is not Cloud Agents `GET /v0/me` and
is not the `agentn` turn.

When the provider-status sidecar is explicitly enabled
(`AAWM_CURSOR_AGENT_USAGE_POLL_ENABLED=1` or
`--cursor-agent-usage-poll-enabled`), it maps:

| Observation field | Dashboard field |
|---|---|
| `quota_used` | `planUsage.includedSpend` (USD cents) |
| `quota_limit` | `planUsage.limit` |
| `quota_remaining` | `planUsage.remaining` |
| `quota_period` | `monthly` |

The included fraction is `includedSpend / limit`. Do not treat
`totalPercentUsed` / `autoPercentUsed` / `apiPercentUsed` as
`totalSpend / limit`. Account identity is hashed. Failed refreshes keep
the last valid `public.rate_limit_observations` row.

Weekly Cursor Grok Bot used/limit/reset is still unknown. There is no
weekly `quota_key`. Do not treat xAI Grok Build weekly credits or BugBot
license RPCs as Grok Bot. Set
`AAWM_CURSOR_AGENT_GROK_BOT_USAGE_SOURCE` only when a verified weekly
source exists; until then the checkpoint stays unknown.

The poller is disabled by default so LiteLLM does not send live
dashboard traffic.

The provider-status sidecar can separately maintain the GUI auth file at
`/home/zepfu/.config/cursor/auth.json` using the verified API-key exchange
endpoint. LiteLLM proxies consume the containing directory read-only, while the
sidecar writes a complete replacement atomically under a filesystem lock. The
sidecar does not execute or depend on the Cursor CLI. If no exchangeable
`apiKey` is available, it fails closed rather than continuing with an expired
or unusable access token. Optional usage polling remains disabled and is not
auth-refresh evidence.

## Inbound CLI sessions

The inbound Agent CLI route is request-owned. HTTP/2 `Run` keeps receiving
after the request body half-closes, because request `END_STREAM` does not mean
that the client can no longer receive response data. A later client
disconnect, upstream reset, send failure, or request cancellation terminates
the owned `agentn` session and cancels sibling work.

The HTTP/1.1 `RunSSE` and `BidiAppend` compatibility lanes use the same
ownership rule. A lane is removed only when the closing request still owns
that lane. Cleanup aborts the upstream transport before bounded task joins,
drains flow-controlled request bytes before sending one upstream `END_STREAM`,
and does not impose a turn-age or heartbeat deadline on valid long turns.

Lifecycle records use sanitized termination reasons and an explicit
non-sensitive header allowlist. Request payloads, access credentials, cookies,
and arbitrary custom headers are excluded from persisted telemetry.

## Automatic approval reviews

Requests identified by the canonical auto-review alias are decision-only.
The Cursor adapter sends an explicitly empty built-in tool allowlist and an
empty derived MCP tool list, preserving the approval policy and request
context. Executable tool results are rejected rather than forwarded as review
decisions. Ordinary Cursor tool use and unknown-operation rejection are
unchanged.

When the canonical `codex-auto-review` caller supplies a Responses
`text.format` JSON Schema, the adapter preserves the full policy and
conversation history, then appends a decision-only JSON response instruction
with the exact schema to the final user text sent as native
`userMessage.text`. The schema also remains in the supported review
instructions. This placement avoids the unsupported `customSystemPrompt`
field and is prompt guidance, not provider-enforced constrained decoding.
Returned assessment text is unchanged and remains subject to the client's
approval validation.

## Stock Codex child agents

The Codex adapter advertises configured `collaboration` namespace tools as child
functions with their input schemas, not as a callable namespace container.
JSON and SSE responses restore their namespace identity for fresh runs and
retained-session continuations; replay state preserves the original tool
definitions. Bounded full-history replay preserves a function call's optional
namespace as a nonempty string without surrounding whitespace, alongside its
original name, arguments, and call ID.

For stock `collaboration.wait_agent` and its supported namespace/tool aliases,
Cursor's build/restoration copies narrow `timeout_ms` from `number` to `integer`
to match the client's integer parser without changing the advertised names.
The native Grok and managed xAI Codex fallback routes apply the same correction.
Finite integral protobuf values are returned as JSON integers; fractional values
and unrelated numeric arguments are not coerced. Canonical replay tool
definitions remain unchanged.

Stock Codex child-agent requests arrive from Cursor as ExecServerMessage field
28 (`SubagentArgs`). LiteLLM bridges the portable fields to the advertised
`spawn_agent` tool:

| SubagentArgs field | spawn_agent argument |
|---|---|
| `subagent_type` | `agent_type` |
| `model_id` | `model` |
| `prompt` | `message` |
| `readonly` | `readonly` |

When Cursor advertises `spawn_agent`, its input schema must be an object with
`properties`. The bridged properties must use the canonical names above, declare
the matching scalar types, and accept the requested values. Required properties
that cannot be represented, ambiguous schema definitions, invalid schema
payloads, and explicit `readonly=true` values that the schema cannot represent
are rejected before child dispatch. An explicit `readonly=false` is omitted
when the advertised schema has no `readonly` property. Without an advertised
schema, LiteLLM uses the canonical argument names.

Unsupported subagent fields and schema failures are deterministic candidate
ineligibility (`aawm_codex_auto_agent_candidate_ineligible`) with no candidate
cooldown. LiteLLM does not forward unsupported child-agent context such as
credentials, resume/fork state, selected context, parent state, environment,
or model parameters. Protocol framing and transport failures remain separate
upstream errors.

Before Codex ownership or provider-route admission, LiteLLM normalizes only
recognized V2 collaboration message schemas. The stock client is asked to
place the exact assignment in a versioned plaintext frame inside the `message`
string; LiteLLM validates that frame, supports `NEW_TASK`, `MESSAGE`, and
`FINAL_ANSWER` envelopes, checks their author/recipient identities, and then
makes readable assignment text visible in the existing `agent_message`.
Opaque, unknown, malformed, mixed, or stale single-part payloads fail closed
before provider dispatch. Direct and native xAI parent routes use the same
framing instruction. Regenerate and resend the assignment after correction;
retries or profile changes cannot repair an existing ciphertext blob. Other
envelope shapes, encrypted reasoning, and provider-owned continuation state
remain subject to the existing ownership guards.

Generated `send_message` output is normalized at the response boundary: a
strict frame is unchanged, plain readable text is wrapped in a strict frame
with its exact text preserved, and a four-key frame is projected only when its
`task_name` exactly equals the call target and its other fields are valid.
Other unsafe shapes carry a corrective marker rejected by Codex before
delivery; a locally unrepresentable call raises
`aawm_cfg072_send_message_output_rejected`. Request history is not rewritten.
Replay recovery of a captured MESSAGE requires exact request-local capture
evidence for its delivered bytes, author, recipient, and target resolution;
supported prose and four-key payloads then project to the same strict frame.

For native OpenAI Responses egress, reserved `collaboration.*` function names
are replaced only for the recognized V2 identities with deterministic,
request-local `aawm_cfg047_v1_...` wire aliases. The inverse preserves the exact
function name and namespace in JSON and SSE responses. Alias collisions with an
unrelated advertised function fail closed; foreign-provider tool names and
ordinary encrypted state are not rewritten. A source request that already
contains an unreadable assignment still requires regeneration rather than
retrying the old ciphertext.

At the Cursor boundary, stock `agent_message` items with an author, recipient,
and entirely plaintext `input_text` content become user messages in the derived
chat history. The canonical Responses items are not rewritten. Mixed opaque
content, malformed parts, and unsupported fields fail closed before egress.

## Continuations and ownership

Ordinary external-tool continuations retain the Cursor session assignment while
the provider-owned session is live. Generic MCP/function calls (operation field
11) return their actual output through Cursor's `McpResult` on the same open
Run. Native reads (field 7) bridge through an advertised `read` tool with `path`
and `i`; field 2 and field 14 remain command-only shell bridges. Passive
tool-progress notifications do not authorize another execution.
Each bounded HTTP/2 read is fully consumed before pausing at a tool call, with
later Connect frames retained in order and data acknowledged once. Received
terminal or abort evidence prevents continuation result writes. Per-continuation
transport evidence distinguishes result bytes handed to the writer from
subsequent provider data; it contains no tool payloads or credentials.
Tool continuations restore the original readable user assignment as encoded
`userMessage.text`, retain the completed tool result in history, and fail
closed before dispatch if no original user text is available.

For stock full-history requests without `previous_response_id`, lookup requires
the existing guarded owner identity, unchanged assignment and tools, and exact
pending call IDs and qualified namespace/name identities. The trusted history
prefix may contain earlier completed call/result pairs; only the newly
completed pending outputs are sent back. Historical outputs are not executed
again. The derived Cursor history must preserve the original readable user
assignment; a tool result cannot replace it. A mismatched or ambiguous live
session fails closed. Claimed and consumed generations remain non-replayable
within the process-local registry's existing 600-second/256-entry retention
bounds. This is not durable deduplication across worker replacement or eviction.

Alpha can emit scoped `cursor049_observation` records for the exact
`sota-cursor` alias when the route-rollup provenance observation mapping contains
a valid matching request selector. This fingerprint-only observation is off by
default and does not require generic diagnostic or full-payload capture. It does
not change continuation decisions.

`h2_first_result_writer_handoff_attempt`, when present, describes the first
writer invocation whose existing body-boundary calculation includes some
tool-result bytes. It records the serialized buffer length, sampled prefix
length, SHA-256 digest, and truncation flag. The digest covers at most 64 KiB
from the beginning of that entire writer argument, with domain
`cursor-h2-writer-buffer-prefix:v1\0`; the prefix may contain framing or
preceding body bytes without any tool-result bytes. Encoder evidence has a
separate domain.

The record becomes available after the write invocation returns or raises and
observation construction succeeds. It proves an attempted handoff, not complete
tool-result delivery, socket transmission, provider receipt, or progress.
Missing observation does not prove that no write occurred. Loaded-function
fingerprints cover the listed code objects, not the complete deployment.

Missing retained state and recoverable failure of one live transport do not
enter shared cooldown evidence or publication. Socket EOF after complete frames
but before an accepted terminal is a transport failure; malformed framing and
protocol messages do not qualify for this recovery. Failed live continuations carry
separate invocation, result-write and provider-progress evidence; unknown write
status is counted conservatively, not reported as no egress. Full-history
recovery retains the existing single trailing call/output-pair grammar.
Output-only recovery uses a separate snapshot of the stored history with no
live session pointer. A consumed generation does not authorize another recovery
attempt merely because its socket has closed.

LiteLLM only permits provider-neutral
fallback after reconstructing a complete, replay-safe request with the
original assignment and completed tool history; partial incremental bodies,
opaque Cursor state, unresolved tool calls, nested Cursor identifiers, and
ownerless provider state fail closed before egress. A valid replay may then
traverse native `xai` and managed `oa_xai` candidates without migrating the
owned Cursor session.

Oversized stored continuation state receives the distinct
`cursor_replay_state_bound_exceeded` failure with `candidate_status: ineligible`,
no cooldown publication, and no provider call. It terminates the alias with a
fresh-owner redispatch signal rather than continuing to another candidate.

During cooldown recovery, an in-flight non-replay Codex session cannot use a
last-resort Cursor or xAI candidate with its existing identity. LiteLLM returns
`aawm_session_owner_redispatch_required`; start a fresh subagent session before
trying that route. Fresh eligible requests and server-validated replay keep
their existing candidate selection.

Replay validation preserves function namespaces even when the installed OpenAI
SDK predates namespace tools. The compatibility path validates the namespace
shape and each function schema rather than restricting namespace or function
names to a fixed catalog. Unknown fields, malformed children, and duplicate
function names fail closed; accepted replay retains the original tool definitions.

For Responses streams, session ownership is promoted only after the validator
has observed a structurally valid terminal response with `status=completed` and
the response stream has reached its terminal lifecycle. Malformed, incomplete,
failed, or prematurely closed responses release the pending reservation and do
not establish durable affinity.

When validation continues lazily after its bounded stream peek, it also rejects
literal tool-call text before forwarding a successful terminal event. Already
forwarded text is not replayed as executable calls; buffered-response repair
remains separate. Rejection retains the existing malformed-tool-call error and
cleanup path without promoting the pending owner.

## What this is not

- Cloud Agents `/v0/agents` on `https://api.cursor.com`
- OpenAI `/v1/chat/completions`
- A substitute first landing of HTTP/1.1 `RunSSE` + `BidiAppend` for HTTP/2 `Run`
- A `cursor-agent` / `agent` subprocess
- Cloud Agents `GET /v0/me` usage
- `CURSOR_API_ENDPOINT` / `--endpoint` aimed at LiteLLM as a turn intercept
