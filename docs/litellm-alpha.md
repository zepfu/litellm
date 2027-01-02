# LiteLLM Alpha

`litellm-alpha` is the testing-only LiteLLM proxy for code in the persistent
repository root, `/home/zepfu/projects/litellm`. It listens on port `4011`.

Never route production traffic, persistent clients, scheduled jobs, or normal
development traffic to this service. Do not use alpha results as production
deployment evidence. The container intentionally runs code that may be
incomplete, unreviewed, or broken.

## Compose Ownership

Alpha is managed exclusively by `docker-compose.alpha.yml`, which defines only
the `litellm-alpha` service. It manages only alpha: it never includes,
extends, depends on, lists, starts, stops, or recreates `litellm-dev`,
`provider-status-observations`, or the alias-routing Redis service. All
`docker compose` commands for alpha use
`docker compose -f docker-compose.alpha.yml ...`.

The file declares its own Compose project, `name: litellm-alpha`, separate
from the dev project, so its state and naming never collide with
`docker-compose.dev.yml`.

The file defines no Redis, database, or other helper services and declares no
`depends_on`. It preserves alpha's existing connectivity by attaching to two
networks that must already exist:

- `litellm_default` — the dev Compose project's default network, providing
  name resolution for the dev alias-routing Redis container
  (`aawm-alias-routing-redis`).
- `aawm-infrastructure_default` — the shared infrastructure network
  (PgBouncer and friends).

Before starting alpha, make sure those external networks and their dependency
services are already up (normally via `docker-compose.dev.yml` / the
infrastructure stack). Alpha uses its own alias-routing Redis namespace and
does not share candidate cooldown or affinity keys with `litellm-dev`.

## Runtime Contract

- Container: `litellm-alpha`
- Image: `litellm-alpha:local`
- Compose file: `docker-compose.alpha.yml` (alpha only)
- Local endpoint: `http://127.0.0.1:4011`
- Tailscale endpoint: `http://100.109.19.233:4011`
- Config: `/app/litellm-alpha-config.yaml`, mounted from repository-root
  `litellm-alpha-config.yaml`. Do not load
  `litellm-dev-config.yaml` in the alpha process; that file remains the
  `:4001` config.
- Source: `/home/zepfu/projects/litellm`, mounted read-only at `/app`
- OpenAI alias override: repository-root
  `config/alpha-alias-overrides/provider-openai.yaml` is mounted read-only
  over alpha's shared `provider-openai.yaml`. Dev mounts that
  override separately; production continues using the shared file
- Cursor GUI auth directory: `/home/zepfu/.config/cursor`, bind-mounted
  read-only at the same path; the directory mount keeps sidecar atomic
  auth-file replacement visible without recreating alpha
- Cursor auth path variable:
  `LITELLM_CURSOR_AGENT_AUTH_FILE=/home/zepfu/.config/cursor/auth.json`
- Proxy environment label:
  `AAWM_LITELLM_ENVIRONMENT=litellm-alpha`
- Alias-routing Redis namespace:
  `AAWM_ALIAS_ROUTING_STATE_NAMESPACE=aawm-routing-alpha-v1`
- Database application names:
  `AAWM_SESSION_HISTORY_DB_APPLICATION_NAME=aawm-litellm-alpha-session-history`,
  `AAWM_DYNAMIC_INJECTION_DB_APPLICATION_NAME=aawm-litellm-alpha-dynamic-injection`,
  and `PGAPPNAME=aawm-litellm-alpha-runtime`
- Error-log label: `LITELLM_AAWM_ERROR_LOG_ENV=alpha`
- Langfuse trace label: `LITELLM_LANGFUSE_TRACE_ENVIRONMENT=alpha`
- Session-history spool:
  `/app/.analysis/runtime/litellm-alpha/session_history`

The Cursor Agent provider reads the GUI auth file inside the mounted
directory. A fresh
`accessToken` is used directly; an `apiKey`/`api_key` is exchanged with
`https://api2.cursor.sh/auth/exchange_user_api_key`, and the returned
`accessToken` is used as the Agent bearer credential. Only the auth-file path
is supplied through Compose/environment; the auth JSON contents and raw API
key are never placed there.

The image supplies Python dependencies and an editable LiteLLM install.
`PYTHONPATH=/app` resolves imports from the persistent repository-root mount.
All source, configuration, alias and model-map mounts use absolute root paths;
implementation worktrees never supply live runtime source.

Alpha never mounts or scans the development session-history spool at
`/mnt/e/litellm/session_history`. Its durable queue fallback lives under the
repository's ignored `.analysis/runtime/litellm-alpha/` tree, so alpha cannot
claim, replay, quarantine, or delete `litellm-dev` spool records.

`watchfiles` automatically restarts the alpha process when files change under
`litellm/`, `enterprise/`, or `context-replacement/`, or when
`litellm-alpha-config.yaml` or `model_prices_and_context_window.json` changes
in repository root. Dependencies and Docker packaging require an image rebuild
and container recreation. Credential directory mounts expose atomic credential
replacements to the running process.

The alpha supervisor owns the listening socket on `0.0.0.0:4011` for the
container's lifetime. Watchfiles 1.2.0 runs the ordinary LiteLLM CLI as a
callable target through native multiprocessing, which carries the socket into
each child. The child detaches its inherited descriptor and gives it to
Hypercorn 0.15.0 as `fd://<fd>`. The listener therefore accepts new TCP
connections throughout child shutdown and initialization. Other LiteLLM
environments and unsupervised startup continue binding `host:port`.

On reload, Watchfiles waits 65 seconds after SIGINT before sending SIGKILL,
then waits one more second for the worker to exit. The Compose command and
image default use the same deadlines. On Python 3.13, Hypercorn 0.15.0 waits
for open connections to close before its three-second task grace period and
60-second lifespan shutdown timeout begin. A long request can therefore
consume the entire Watchfiles deadline before the proxy starts cleanup.

### Responses disconnect logs

A finalized client disconnect without a provider or policy failure emits
one correlated `AAWM_CLIENT_DISCONNECTED` event at INFO. The stream still
goes through accounting. An absent terminal alone cannot establish a
disconnect. Upstream failures and unexplained truncation retain diagnostics.

## Langfuse delivery

Alpha sets `LANGFUSE_THREADS=2` and `LANGFUSE_TIMEOUT=45` in
`litellm-alpha-config.yaml`. A second SDK consumer can upload another batch
while the first waits for a response. The timeout is in seconds. The SDK
still batches up to 15 events and uses its existing retry policy.

An upload timeout can delay a trace after the model has answered. The
configured Langfuse callback records
[batch outcomes and queue delays](aawm-runtime-error-logs.md).
Match `accepted_after_failure` to the failed attempt by
`langfuse_upload_batch_id`. To verify delivery, compare the request's
`trace_id` in `aawm_tristore.public.session_history` with the Langfuse trace
and generation.

During graceful shutdown the proxy asks the configured SDK client to flush
pending uploads. The queue lives in worker memory. SIGKILL can discard unsent
events even if the model answered and session history was saved. The
session-history spool cannot replay a Langfuse batch.

## Caller addresses on the shared VIP

Alpha and dev share the Tailscale VIP `100.109.19.233`. At boot,
`litellm-dev-transport.service` runs `scripts/litellm-dev-transport.sh prepare`
from the persistent checkout. Its nftables rule preserves the source address
of tailnet clients connecting to the VIP on TCP ports `4011` and `4001`.
It matches the original destination before Docker translation and clears
only Tailscale's subnet routing mark before masquerading. The ingress
restriction on `4001` remains specific to dev. Alpha still publishes only
the VIP and loopback.

Without the rule, alpha sees the Docker gateway as the caller and can label
remote requests as local. Compare the rendered and installed rules after a
transport change. The alpha source watcher does not update host nftables.

```bash
scripts/litellm-dev-transport.sh render-rules
sudo nft list table inet litellm_dev_transport
```

Verify a new connection from a remote client and one from Thoth. Match the
request's trace ID to `client_ip` and `host_name` in `session_history`.
Existing connections retain their original NAT mapping. A routed LAN
client keeps its source address. See
[host attribution](aawm-session-history.md#host-attribution) for DNS lookup
and IP fallback.

## Routing Redis Persistence

The shared alias-routing Redis is owned by the dev Compose file and is not part
of the alpha-only Compose project. It uses AOF-only persistence. The exact
command `["redis-server", "--save", "", "--appendonly", "yes"]` uses an empty
save schedule to explicitly disable RDB.

State is stored in the existing `aawm_alias_routing_redis_data` named volume.
The isolated routing namespaces are `aawm-routing-dev-v1` for dev,
`aawm-routing-alpha-v1` for alpha, and `aawm-routing-prod-v1` for production.
Both Compose consumers retain their established `AAWM_ALIAS_ROUTING_REDIS_DB`
default of `0`; production selects its runtime-configured database when its own
deployment supplies that variable. Keys survive Redis restarts and container
recreation only within their configured namespace and database. Recreating the
shared Redis service requires explicit operator approval because it can disrupt
all consumers of that volume.

## Start

Run Compose from `/home/zepfu/projects/litellm`, never a temporary worktree.
Load the repository `.env` first, then the infrastructure env file for the
two expected Codex OAuth account hashes. Confirm all bind sources exist with
the expected file or directory types before activation. Live testing of the
current temporary role aliases requires the credentials for the candidates
being exercised.

```bash
docker compose --env-file .env \
  --env-file /home/zepfu/projects/aawm-infrastructure/.env.thoth-litellm \
  -f docker-compose.alpha.yml config --quiet
docker compose --env-file .env \
  --env-file /home/zepfu/projects/aawm-infrastructure/.env.thoth-litellm \
  -f docker-compose.alpha.yml up -d --no-deps --build --force-recreate litellm-alpha
```

## Verify

```bash
docker compose --env-file .env \
  --env-file /home/zepfu/projects/aawm-infrastructure/.env.thoth-litellm \
  -f docker-compose.alpha.yml ps litellm-alpha
docker logs --tail=100 litellm-alpha
curl --fail http://127.0.0.1:4011/health/liveliness
curl --fail http://127.0.0.1:4011/health/readiness
docker exec litellm-alpha python -c \
  'import litellm; print(litellm.__file__)'
```

The import path must resolve under `/app/litellm`, with `/app` mounted from
`/home/zepfu/projects/litellm`. Inspect the running container's mounts: none
may point to an implementation worktree. After a reload, rebuild or restart,
wait for both health endpoints before testing.

## Z.AI Coding Plan admission

Alpha uses the operator-reported limits of 30 simultaneous GLM-5.4 calls
and 50 GLM-5.3-Flash calls as separate ceilings for fresh alias assignments.
The Coding Max status API reports credit usage and reset times. It does
not confirm those concurrency figures. A 429 alone cannot identify the
limit that fired.

The admission lease counts each call once per model across aliases, including
pinned work, alongside the existing weighted account budget. Full lanes
allow eligible new sessions to try another candidate before dispatch.
Continuations retain the existing ownership and replay checks. Streaming
calls release their slots on wire finalization. The two GLM models use a
15-minute lease by default to cover long streams. After a worker crash,
orphaned slots can remain occupied until expiry. An explicit
`AAWM_PROVIDER_LANE_ADMISSION_LEASE_TTL_SECONDS` still takes precedence.

Compare `admission_model_inflight` and `admission_model_limit` in attempt
metadata with `zai_business_code`, `zai_throttle_kind` and
`zai_reset_after_seconds` when available. Calls outside this admission
path are absent from the count.

## Luna, Terra and Sol routing

For direct OpenAI API billing on alpha, send `POST /v1/responses` on port
`4011` with `openai/gpt-6-luna`, `openai/gpt-6.1-terra` or `openai/gpt-6.2-sol`.
These deployments use the proxy's `OPENAI_API_KEY`.

Keep existing Codex clients on `POST /openai_passthrough/v1/responses` with
`gpt-6-luna`, `gpt-6.1-terra` or `gpt-6.2-sol`. Those requests use managed
OAuth and have no API key fallback.

## OpenAI embeddings

Send `POST /v1/embeddings` to alpha on port `4011` with
`openai/text-embedding-3-small` (1,536 dimensions by default) or
`openai/text-embedding-3-large` (3,072 by default). Both routes use the
proxy's `OPENAI_API_KEY` for direct OpenAI API billing. Codex Responses
continues to use managed OAuth. The `openrouter/openai/` variants still
route through OpenRouter.

## Current Alpha Routing

The current alpha alias YAML exposes these test paths:

- `basic` references `basic-other`, then low-effort `gpt-6-luna`. The helper
  orders Cohere, Nous, OpenRouter, scheduled Alibaba DeepSeek V4.1 Flash,
  then Z.AI Flash.
- `work` references `work-other`, then medium-effort `gpt-6.2-sol`. The helper
  orders scheduled `sota-zai`, scheduled Alibaba DeepSeek V4.1 Flash at max
  effort, scheduled `sota-deepseek`, then `sota-moonshot` and `sota-xai`.
- `expert` references `expert-other` before high-effort OpenAI `gpt-6.3-astra`;
  `expert-other` orders nightly discounted Alibaba Qwen3.8 Max, stable Qwen4
  Max at max effort, then native xAI.
- `auto-review` references `auto-review-other`, then low-effort
  `gpt-6-luna`. The helper orders scheduled Z.AI GLM 5.3 Flash and Alibaba
  DeepSeek V4.1 Flash, both at low effort.
- `sota-openai` uses OpenAI `gpt-6.3-astra`.
- `sota-zai` uses GLM-5.4 through Z.AI Coding Plan, then GLM-5.3 through
  Z.AI Coding Plan and Alibaba Token Plan.
  `sota-meta` uses native Muse Code `muse-wonder-1.0-contributor`.
- `provider-openai` includes `gpt-6.1-sol` after Luna and Terra, retaining
  Astra as the last candidate. Codex can also select the
  concrete `gpt-6.1-sol` model through alpha's Responses passthrough.
- `sota-xai` orders native xAI/OIDC `xai/grok-4.7`, then managed
  xAI/OAuth `oa_xai/grok-4.7`. Direct Codex Responses requests for
  `oa_xai/` models use the managed xAI account even when the client sends
  Codex authentication headers. Stock Codex can resume with reasoning and
  tool calls delivered to that session and account, including tool outputs
  for those calls. Alpha keeps Redis digests for the six-hour affinity
  window, scoped to the session and account lane. Unverified provider state,
  tool outputs for calls the session never received, and other unproven
  state still return 409. Unavailable managed credentials return a local 503
  before provider dispatch.
  Cursor Agent
  `cursor_agent/cursor-grok-4.7-high` stays on `sota-cursor`.
  `UserMessageAction.requestContext` is official schema field 2. For a fresh
  clean alias dispatch, LiteLLM intentionally sends it as an empty message
  (`requestContext: {}`). The official CLI normally computes and populates
  `RequestContext` from local context; it does not itself prove an explicit
  `{}` send. AgentRunRequest field 12 is never sent, and the direct provider
  route remains available. Guarded replay accepts stock Codex assistant
  `message` and `function_call` items with `status="completed"`, and assistant
  `output_text` with empty `annotations`. It drops those fields from the
  canonical request. After a consumed tool exchange and a completed assistant
  reply, a new user message starts a fresh turn with the same history. Sending
  the consumed tool output again without a new turn still returns 409.

These are alpha-only testing paths for the current alpha root checkout. A passing
alpha call is not `litellm-dev` or production acceptance, deployment evidence, or
authorization to promote candidates or configuration to either environment.

Z.AI Coding Plan streaming responses retain provider-reported cached input and
reasoning token details in terminal usage. When stream options include usage,
LiteLLM reads both nested usage details from dictionary snapshots and preserves
them through the Responses transformation. Non-streaming responses already keep
the provider values. This source behavior does not establish live Z.AI cache
acceptance.

For OpenRouter free candidates, the literal
`free-models-per-day-high-balance` provider error is classified as
OpenRouter-only `usage_limit_reached`, with exact candidate-scoped cooldown
and failover. It is separate from direct-provider quota state. Fresh
replay-safe provider-attributed transient `408`, `500`, `502`, `503`, `504`,
and `529` failures remain finite and request-local; they do not establish a
durable provider-wide cooldown, and stateful requests preserve affinity.

## Rebuild

```bash
docker compose --env-file .env \
  --env-file /home/zepfu/projects/aawm-infrastructure/.env.thoth-litellm \
  -f docker-compose.alpha.yml up -d --no-deps --build --force-recreate litellm-alpha
```

Rebuild for dependency or Dockerfile edits. Repository-root source changes
reload automatically.
An environment-only Compose change needs recreation but not an image rebuild.

## Stop

Only the alpha service can be affected by this file, so `stop` and `down` here
never touch `litellm-dev` or any other service.

```bash
docker compose --env-file .env \
  --env-file /home/zepfu/projects/aawm-infrastructure/.env.thoth-litellm \
  -f docker-compose.alpha.yml stop litellm-alpha
docker compose --env-file .env \
  --env-file /home/zepfu/projects/aawm-infrastructure/.env.thoth-litellm \
  -f docker-compose.alpha.yml rm -f litellm-alpha
```

## Testing Boundary

Use alpha for short-lived live checks after integrating candidate code into
repository root. Attribute each check to the root revision and recheck health
after each reload, restart or recreation.

Alpha shares the development proxy's read-only provider credentials and
development database connections for parity. Treat all calls as real provider
and development-data operations. It is isolated by port, container name,
environment label, process application names, and alias-routing Redis
namespace, but it is not a sandbox for destructive database or provider tests.
The Cursor auth-file wiring is testing-only. Alpha results remain confined to
the alpha service and root revision; they do not promote candidates or
configuration to `litellm-dev` or production.

## Muse Code (alpha only)

Muse Code may use alpha as `--base-url`. Production (`:4000`) and
development (`:4001`) are out of scope for this work. Do not point Muse
at `musel` or `muselt` to exercise the alpha route.

### `musela`

Host launchers (Fish, Bash, and `~/.local/bin/musela`) pin Muse
`endpoint_transport` to alpha and do **not** pass `--base-url`. Muse
1.1.1 withholds the Meta bearer on a `--base-url` flag unless the same
origin is pinned in settings with `auth = "bearer"`; a settings pin
does not vouch for `--base-url`.

```bash
musela
# XDG_CONFIG_HOME=~/.config/aawm-musela muse
# settings.endpoint_transport.base_url =
#   http://litellm-dev.tailf1878c.ts.net:4011
# settings.endpoint_transport.auth = bearer
```

Override with `AAWM_MUSE_LITELLM_ALPHA_URL`. The value must be an origin
only (`http://host:4011`), not `.../v1` and not `.../muse-code`. Muse
then calls `GET /muse-code/models` and `POST /responses` on that origin.
Native `muse` (no overlay) stays on Meta's front door. `musel` /
`muselt` still pass `--base-url` and are not this route.

Confirm the function in a fresh shell:

```bash
bash -lc 'type musela'
fish -c 'type musela'
```

Default client model: `muse-spark-1.3-contributor` (host
`~/.config/muse/settings.json`). Alpha does not synthesize a catalog or
remap those ids. `GET /muse-code/models` is
`GET https://api.meta.ai/muse-code/models`; Muse-shaped
`POST /responses` is `POST https://api.meta.ai/v1/responses`. Codex on
the configured alpha target (`model_provider=litellm-alpha`) may select
the same existing ids `muse-spark-1.3` and
`muse-spark-1.3-contributor` on `POST /openai_passthrough/v1/responses`;
that path uses the same Meta contract and does not create LiteLLM
aliases. Optional host Codex agent `~/.codex/agents/meta.toml` points
at `muse-spark-1.3-contributor` when enabled for a run
(`agents.meta.enabled=true`). Meta keeps `muse-spark-*` ids. Do not
map them onto Z.AI, OpenRouter, TAP, or any other unrelated provider.

Pay-as-you-go list rates for session-history / `get_model_info` come from
Meta Model API [Pricing and rate limits](https://dev.meta.ai/docs/pricing-rate-limits.md)
(verified 2026-09-12). Standard (`muse-spark-1.3`): cached input $0.15 /
input $1.25 / output $4.25 per 1M tokens. Contributor
(`muse-spark-1.3-contributor`): cached input $0.002 / input $0.10 /
output $0.20 per 1M tokens. Cached input is a subset of input tokens,
not an extra charge. Web search grounding is $2.50 per 1,000 queries in
addition. Muse Code monthly subscriptions are a different billing path
and are not these per-token rates.

### Credentials

`musela` is Meta OAuth pass-through. A native Muse client keeps its
inbound `Authorization: Bearer`, `User-Agent`, `x-client-id`, and any
`x-api-version` it sent. Model calls also keep
`x-tbh-session-id`, `x-meta-ai-gateway-session-id`, and `traceparent`.
Muse Code 1.4.25 does not send `x-api-version` on `POST /v1/responses`.
Missing or malformed Bearer from a Muse client fails closed. Do not
treat the Meta token as a LiteLLM virtual key, and do not put Meta
OAuth tokens or API keys in Compose, Langfuse, or `session_history`.
Host Muse login stays in `~/.config/muse/auth.json`. Alpha mounts that
directory read-only so Codex-selected `muse-spark-*` ids and managed
`muse_code` aliases can use the same Meta credential
(`AAWM_MUSE_CODE_AUTH_FILE`, default
`/home/zepfu/.config/muse/auth.json`) without forwarding Codex's
LiteLLM Bearer.

Adapted Codex requests are classified before header replacement, so
tool adaptation stays on and native forwarding stays unchanged. At the
outbound HTTP boundary the gateway replaces Codex `User-Agent` and
`x-client-id` with the native contract (`muse-build/…` and `tbh:exec`),
omits `x-api-version`, and copies the inbound `session_id` onto both
native session headers plus `x-tbh-thread-id`. It also sends
`x-tbh-agent-role: main` and `x-tbh-contributor-mode: 1`, matching the
Muse Code 1.4.25 responses capture. The original Codex user agent, client id, and
`originator` stay on the internal attribution path and are not sent to
Meta. Direct catalog-model calls and managed alias candidates share
that gateway. Another Muse alias is configuration only.

Enable the facade only on alpha:

```yaml
# docker-compose.alpha.yml environment (alpha only)
AAWM_MUSE_CODE_FACADE_ENABLED: "1"
```

Leave that variable unset on `litellm-dev` and production. When unset,
`GET /muse-code/models` remains FastAPI `{"detail":"Not Found"}`.

### Known limitations

- Alpha-only. `musel` / `muselt` are not this route.
- Muse `--base-url` is origin-only. A base that already ends in `/v1`
  is a different join and is not the `musela` contract.
- Tool execution (shell, filesystem, MCP) stays in the client; LiteLLM
  does not run tools. Native Muse namespace tool bodies are forwarded
  unchanged. Codex-to-Muse keeps the client `tool_search` tool available;
  its optional numeric `limit` is nullable and required in the Meta request.
  Codex treats `null` as the default limit, and `tool_search_call` /
  `tool_search_output` items stay in continuation input.
  For Codex app namespace members, LiteLLM trims description whitespace,
  removes only a trailing generated `This tool is part of plugin ...` label,
  and adds the same final period as the stock client. Delayed plugin discovery
  therefore leaves the outbound tool prefix unchanged. Genuine descriptions,
  schemas, and tool identities remain intact.
- Approvals are local Muse/MSP, not Meta HTTP.
- The Harness v2 Spark 1.3 contributor smoke test uses
  `scripts/harnessv2/config/overlays/codex_muse_spark_contributor.yaml`.
- Body limits and stream timeouts remain alpha-config knobs and must
  not be added to `litellm-dev-config.yaml`. Do not add Muse spark
  aliases to `litellm-alpha-config.yaml`.

### Logs

- Container:
  `docker compose -f docker-compose.alpha.yml logs litellm-alpha`
- Error JSONL: repository `.analysis/alpha-error.jsonl`
  (`LITELLM_AAWM_ERROR_LOG_ENV=alpha`)
- Langfuse: `LITELLM_LANGFUSE_TRACE_ENVIRONMENT=alpha`
- Session-history spool:
  `/app/.analysis/runtime/litellm-alpha/session_history`
- Route family for Muse catalog/call attribution: `muse_code` (no
  credentials in tags)
- Rollup effort is the request `reasoning.effort` token as sent (or
  top-level `reasoning_effort`). Catalog rows stay `:none`. Muse TUI
  default `high` renders `:high`. Muse TUI `max` is `ultra` on the
  wire and renders `:ultra`. A GPT Astra model (for example
  `gpt-6-astra` or `gpt-6.3-astra`) sent with an explicit `disabled`
  effort renders `:persistent`. Grouping and history metadata keep
  `disabled`.
- OpenAI account attribution renders the full login email for each
  account hash the server validated on an actual attempt. The mapping
  is a local JSON object at
  `.analysis/runtime/litellm-alpha/codex_oauth_account_display.json`
  (container `/app/.analysis/runtime/litellm-alpha/`), keyed by the
  12-hex account hash. Invalid entries are skipped. A missing file, an
  unmapped hash, or a credential replacement under an unmapped account
  falls back to the masked or redacted display. A replaced credential
  under a mapped account keeps the full email, because the key is the
  stable account hash and never the rotating access token. The mapping
  is display-only, is read once per worker, and is never taken from
  request tokens or headers. Audit events keep the masked display.
- Meta `429` / `5xx` are retried inside the alpha gateway for a short
  budget (`AAWM_MUSE_CODE_HIDDEN_RETRY_BUDGET_SECONDS`, default 12s).
  Recovered attempts log an INFO retry line, not a WARNING, and do not
  stamp rollup `[Failed]` / `Request: [Failed]`. Exhausted retries still
  fail closed to Muse.

### Rollback / removal

Do not use `docker-compose.dev.yml` or production Compose for this
rollback. Alpha-only:

1. Remove `AAWM_MUSE_CODE_FACADE_ENABLED` (and any later
   `AAWM_MUSE_*` / `LITELLM_MUSE_*` keys) from
   `docker-compose.alpha.yml`.
2. Do not add Muse spark `model_list` rows to undo this route. If any
   were added to `litellm-alpha-config.yaml`, remove them there only.
   Do not edit `litellm-dev-config.yaml` to “undo” Muse.
3. If rolling back the source, reverse the Muse facade commit (router
   include + `muse_code_gateway` module) before building. Alias YAML under
   `litellm/proxy/aawm_alias_config/` must not have received Muse entries;
   if it did, revert that as a defect.
4. Rebuild and recreate **only** `litellm-alpha`:

   ```bash
   docker compose --env-file .env \
     --env-file /home/zepfu/projects/aawm-infrastructure/.env.thoth-litellm \
     -f docker-compose.alpha.yml up -d --no-deps --build --force-recreate litellm-alpha
   ```

5. Confirm `curl -sS http://127.0.0.1:4011/muse-code/models` is 404
   `{"detail":"Not Found"}` and that `:4000` / `:4001` were not
   restarted.

Host `musela` can remain; it only pins alpha `endpoint_transport` in
`~/.config/aawm-musela/`. Removing the launcher is optional and is not
required to disable the alpha route.
