# AAWM Session History Metadata

## Module layout (maintainers)

Session-history concerns are intentionally split so the identity callback is not
the sole owner of every persistence artifact:

- `litellm/integrations/aawm_session_history/` — durable session-history package
  with disjoint modules for independent reuse/testing:
  - `runtime.py` — process-local queue/pool/spool/retry control state and the
    identity-host bridge used by tests (`_state` / `_call` / `_set_state`).
  - `writer.py` — bounded queue, daemon worker, batch flush, asyncpg pool cache,
    and process-exit drain hook. Re-exports spool/retry for historical imports.
  - `spool.py` — filesystem degraded-mode spool, encode/decode, and spool
    drainer thread.
  - `retry.py` — flush retry/backoff, exhaustion handling, and retry telemetry.
  - `record.py` — live/Langfuse/spend-log record builders, shared
    `_derive_session_history_*` field helpers, DB payloads, and persist
    entrypoints (primary txn + best-effort side tables). Functions are
    ordinary Python source in this file (not compile/exec of relocated
    strings). At install they are rebound onto
    `aawm_agent_identity` with that module's globals so historical
    monkeypatches on the identity host still apply; `inspect.getsource`
    and tracebacks point at `record.py`.
  - `sql.py` — DDL/DML string constants for `session_history` and related
    observation tables.
  - `identity_selection.py` — ordered first-match identity selection for
    repair/backfill scripts (`select_first_identity`). Field policy stays in
    each script; only the selection contract is shared.
  - `codex_prompt_cache_drops.py` — read-only recent Codex prompt-cache
    drop query over `metadata.codex_prompt_cache_v1` (D1-802). One bounded
    `SELECT`, exact recorded-predecessor join, strict allowlisted
    projection. Shared comparison validation is imported from
    `litellm/proxy/pass_through_endpoints/aawm_codex_prompt_cache/`; it
    re-declares no comparison vocabulary.
  - Compatibility shims:
    - `litellm.integrations.aawm_session_history_sql` re-exports `sql.py`.
    - `litellm.integrations.aawm_agent_identity` re-exports SQL, writer/spool/
      retry, and record APIs for scripts/tests that historically imported them
      from the identity callback module.
    - Package root (`litellm.integrations.aawm_session_history`) re-exports
      underscore SQL/writer APIs via explicit `__all__` (not bare `import *`).
    - The `aawm-litellm-callbacks` wheel force-includes this package under
      `litellm/integrations/aawm_session_history/` plus the sql shim so the
      wheel-shipped agent identity package can import package-owned surfaces.
- `litellm/integrations/aawm_agent_identity/` — request-time identity
  extraction, provider/request normalization, prompt-overhead analysis,
  Langfuse enrichment, and alias/routing helpers. `__init__.py` preserves
  historical imports and monkeypatch surfaces while concern-specific helpers
  live in sibling modules. Session-history record builders and durable writer
  services are package-owned and re-exported for compatibility.
- Primary history + tool-activity rows are written inside one transaction when
  asyncpg transactions are available. Optional side tables (rate limits,
  provider errors, alias routing audit, tool-definition snapshots) remain
  best-effort and must not roll back primary history.

Schema bootstrap at request time is migration-owned: the callback marks schema
ready without issuing DDL on the hot path (DDL/DML strings remain in `sql.py`
for operators/migrations). The writer owns queue/spool lifecycle and process-exit
drain-to-spool behavior; the identity callback only enqueues built records.
Session-history durable service concurrency is threading-only (queue + locks);
asyncio is used only for asyncpg I/O on the worker thread event loop.


This fork stores AAWM-specific routing and observability details in
`aawm_tristore.public.session_history.metadata`. These keys are intended for
maintainer diagnostics and downstream reporting surfaces. They should not be
treated as public LiteLLM API guarantees.

## Monthly session history

The writer checks the table type inside each primary write transaction.
Ordinary tables retain the original call-ID conflict target. On partitioned
Tristore databases, `history_stage.month_for` looks up the first month
assigned to a call. An earlier corrected timestamp changes the recorded
time without moving the call or duplicating it. Wait checkpoints, scores
and local CLI backfills use the same lookup. Session gaps use the local
route table to find adjacent requests across month boundaries.

Deploy compatible writers before changing the table. Keep the local route
table and its triggers with the partitioned schema during recovery.

## Durable request waits

Inference HTTP requests persist `metadata.wait_accounting` through the existing
session-history queue, batch writer, and degraded-mode spool. Checkpoints start
at server admission, accumulate at wait boundaries, and finish when the ASGI
request exits. Intermediate updates are coalesced in request-local state before
queue admission, with at most one snapshot per second. One deferred callback
flushes the latest state even if the request enters a silent wait. Admission,
identity changes and terminal state bypass this interval; request exit cancels
the deferred callback. The first
logging call shares the admission call ID; subsequent provider attempts retain
separate token/cost rows. Request-wide waits remain on the first row, even when
a later attempt succeeds.

The object contains `version`, increasing `sequence`, `status`, UTC
`started_at`/`updated_at`, `current_waits` (`type` and UTC `started_at`), cumulative
closed `durations_ms`, and invocation `counts`. Status is `running`, `completed`,
`failed`, `cancelled`, or `disconnected`; `completed` means the ASGI response
finished, or a 2xx Responses stream delivered its `response.completed` or
`response.done` terminal event before the client disconnected. Provider content
has its own outcome. A terminal snapshot includes
`response_status_code` when ASGI sent response headers. If alias selection
fails, the terminal checkpoint includes the exception class and the deepest
LiteLLM source location in `candidate_selection_failure`. A local Codex alias
HTTP 500 outside selection records the same fields in `terminal_alias_failure`
when the selection recorder has no diagnostic. An unclassified Codex alias
candidate HTTP 500 or 408 records the originating exception there, together
with bounded `selected_provider` and `selected_model` labels and the known
`attempted_provider_call` boolean. This diagnostic excludes exception messages,
request and response bodies, and secrets. A running row with an open wait after
process loss records the last persisted state. For each open
wait, calculate elapsed time from its start to the
observation time and add it to that type's closed duration. Multiple waits can
be active concurrently, and nested spans overlap: do not sum type durations as
total request latency. An empty `current_waits` means no instrumented await was
active at the last checkpoint.

Measured boundaries:

- `request_body`: ASGI receive until the body completes; excludes the subsequent
  disconnect watcher.
- `authentication`: the proxy authentication builder after body parsing.
- `credential_resolution` / `credential_reload`: LiteLLM's Codex credential
  selection/loading and invalidated-token reload.
- `request_hooks`: native and shared proxy hooks and guardrails.
- `candidate_selection`: shared alias candidate selection, including quota
  hydration, routing locks, and credential discovery.
- `session_owner_lookup`, `session_owner_reservation`,
  `session_owner_acquisition`, `session_owner_renewal`,
  `session_owner_renewal_barrier`, `session_owner_promotion`,
  `session_owner_rebind`, `session_owner_release`, `session_owner_refresh`,
  `session_owner_finalization`: the corresponding ownership operations. The
  reservation span includes polling and its lookups; renewal excludes the
  background renewal loop's sleep.
- `retry_backoff`: actual native hidden-retry/capacity-coordinator waiting,
  including shortened or cancelled waits; excludes failed-attempt execution.
- `upstream_response`: native HTTP send through its return (headers for streamed
  sends; complete response for buffered sends).
- `upstream_precommit_read`, `upstream_stream_read`, `upstream_body_read`: native
  precommit byte reads, subsequent stream reads, and buffered body reads.
- `adapter_response`, `adapter_first_chunk`, `adapter_stream_read`: shared
  SDK call, shared first-chunk, and SDK stream-reader awaits. SDK processing
  and callbacks inside those awaited operations are included.
- `downstream_send`: the ASGI send await, including client backpressure.
- `transfer_registry`: publishing live transfer-registry phases/chunks.
- `terminal_bookkeeping`: native completed-stream finalization.
- `cancellation_cleanup` / `resource_cleanup`: settling cancelled tasks and
  closing native responses or retained sessions.

Checkpoints are cumulative and also coalesced per call within each writer batch.
Older queued/spooled snapshots cannot replace a newer sequence. Checkpoints do
not update terminal payloads, costs, tokens, tools, latency fields, or previous
response gaps; checkpoint-only rows are excluded from previous-gap lookups.
Admission resolves `litellm_environment`, `litellm_version`, and
`litellm_fork_version` from the standard runtime identity, and every checkpoint
for the request carries those values. The writer uses only the checkpoint's
own values, so a checkpoint persisted by another worker or build keeps the
requesting runtime's identity, and one queued before checkpoints carried
identity stays null. On conflict an existing non-empty identity takes
precedence over the checkpoint's values; a normal history write still replaces
wait-only identity through its existing merge. Normal history writes preserve
the reserved wait object. Until identity becomes available, the row uses
session `request:<call-id>` and model `unknown`. Normal callbacks populate the
same row with full attribution.

Persistence has the existing writer's flush delay and outage behavior. A hard
exit before a checkpoint flush/spool can lose that checkpoint. Client-side
credential, network, or scheduling waits before LiteLLM admission are outside
this measurement. Existing latency columns and retry `Elapsed Wait` retain their
meanings; these checkpoints supplement them for unfinished requests.

Checkpoint and normal-history batches take primary row locks in sorted call-ID
order across the main writer, overflow writer and spool replay. PostgreSQL
deadlocks (`40P01`) receive retry write-ahead spool protection and bounded retry
without resetting a healthy connection pool. Retry logs report loss risk whenever
the failed batch has no spool protection, regardless of failure classification.
Spool writes flush and synchronize the file before atomic rename, then synchronize
the directory before reporting success. In-memory queued snapshots can still be
lost on an abrupt process exit before persistence or spooling.

### Native Responses cancellation cleanup

The disconnect watcher checks pending asyncio cancellation after each
Starlette disconnect poll. This covers the AnyIO CancelScope collision that
can swallow a concurrent cancellation and leave the watcher polling.
Successful precommit output remains usable; watcher cancellation does not
require another inference.

Both precommit task joins use `asyncio.wait` with a one-second cleanup
deadline, separate from the existing capacity/backoff budget. A controlled
check allows 250 ms of scheduling margin per join. Disconnect detection may
also take one 250 ms polling interval. A timeout around `gather` that waits for
cancellation acknowledgement does not provide this bound.

Unfinished tasks remain referenced and their eventual exceptions are consumed.
Cancelled native sends are fenced before egress and when a response returns;
late responses are retired by the operation that owns them. An unsettled
provider cleanup keeps its held session-owner reservation renewable and defers
failure finalization until cleanup settles. It cannot authorize another
internal send, account fallback, or postcommit replay. Shared HTTP clients
remain open.

An unsettled precommit operation returns local HTTP 503 with
`aawm_cleanup_timeout` and `Retry-After: 1` through the existing error path.
Unmodified Codex can retry this pre-header failure within its normal retry
limits. Caller and disconnect cancellation retain their cancellation outcomes.
The existing ASGI wait tracker closes `cancellation_cleanup` and records the
request's terminal status; background retirement remains task/lease-owned.
These durations measure the request's wait, not background lifetime after the
HTTP request has ended.

Existing disconnect regressions mock the poll. Bounded reproductions using
the deployed Starlette/AnyIO versions are needed to check the CancelScope
collision; passing the mocked checks alone does not cover that race.

## OpenAI passthrough text-watermark audits

When `general_settings.openai_passthrough_text_watermark.mode` is not `off`,
LiteLLM may attach bounded audit objects to session-history metadata:

- `watermark_input_audit` — harness-original / upstream-sent visible request text
- `watermark_output_audit` — provider-received / client-delivered visible response text

These keys are allowlisted in `_AAWM_SESSION_HISTORY_METADATA_KEYS`. Audits
record detector names, hit kinds, counts, JSON paths, and sanitation results.
They must not persist raw matching characters, surrounding text, full prompts,
full responses, detector keys, or unkeyed content hashes. Unicode-carrier
evidence never sets `confirmed_watermark_detected` and `vendor_attribution`
stays `unknown`. Shipped config remains `mode: off` with `removal.enabled: false`.

## Inbound Alias Capture

`public.session_history` includes a nullable `inbound_model_alias` text column.
It stores the model request value exactly as LiteLLM received it before any alias
resolution.

- For AAWM alias requests, this is the inbound alias, for example
  `basic`, `work`, or `sota-openai`.
- For direct concrete requests, this is the concrete model string (and may equal
  `session_history.model`).

`session_history.model` remains the routed/selected concrete provider model and
must not be repurposed for inbound alias grouping.

Existing metadata fields `requested_model_alias` and `model_alias_label` remain
compatibility and trace metadata. Use `inbound_model_alias` as the canonical field
for reporting and grouping by requested alias.

Historical rows written before this field existed may be `NULL` unless they were
explicitly backfilled from prior metadata.


## Trace And Session Header Semantics

`x-litellm-trace-id` and `x-litellm-session-id` are distinct request headers and
must not be treated as interchangeable on the primary proxy request path.

- `x-litellm-session-id` is the stable session/conversation lineage id. It
  populates `litellm_session_id` / `metadata.session_id` and is what
  `session_history` grouping and Langfuse `sessionId` correlation use.
- `x-litellm-trace-id` is the per-request or per-turn trace id. It populates
  `litellm_trace_id` / `metadata.trace_id` when the caller supplies it.
- When only `x-litellm-session-id` is present, LiteLLM does **not** copy that
  value into `litellm_trace_id`. Logging generates a distinct request-scoped
  trace id so one session can contain multiple traces.
- When only `x-litellm-trace-id` is present, LiteLLM does **not** copy that
  value into `litellm_session_id`. Session-history rows that require a session
  id still need an explicit session header (or equivalent metadata).
- When both headers are present with different values, both values are
  preserved exactly; the proxy never collapses them.

This separation is intentional (commit `08cd1ea667` and the local acceptance
harness `require_trace_ids_distinct_from_session_ids`). First-party AAWM callers
such as `aawm-tap` send both headers when they have both identities. Operator
smoke scripts that send only `x-litellm-session-id` still get session grouping;
they receive an internally generated trace id rather than reusing the session
id as the Langfuse/standard-logging trace id.

When both logging hooks process the same identified response, LiteLLM keeps
the first timestamp for equivalent usage and provider-cache spans. A new call,
a different response or a change in diagnostic metadata gets a separate span.
Other timing spans retain their individual events.

LiteLLM measures a shared unmasked input once for the initial Langfuse size
check. The trace and generation still fit their own event limits and retain
their own input fields for API reads and history recovery.

Live in-flight transfer state is a separate contract from durable
`session_history` rows. Query
[`GET /internal/aawm/session-transfer-status`](aawm-session-transfer-status.md)
for content-free stream phases, chunk/byte counters, and current-window token
counts. That endpoint does not replace `session_history` and does not prove
local agent work has finished.

Related helpers:

- `get_trace_id_from_headers()` / `get_session_id_from_headers()` extract each
  header independently.
- `get_chain_id_from_headers()` remains as a narrow backwards-compatible OR for
  call sites that still want a single generic chain id; new paths should not
  use it to reintroduce interchangeable trace/session semantics.

Consumer docs (`LOCAL_LLM_CONSUMER.md`, `LOCAL_EMBED_RERANK_CONSUMER.md`,
`OPENROUTER_EMBED_RERANK_CONSUMER.md`) already document both headers as
distinct fields.

## Route Host Attribution and X-Forwarded-For Trust Boundary

`aawm_route_logging` derives `client_ip` from `IPAddressUtils.get_mcp_client_ip`.
Forwarded identity is opt-in only for AAWM route attribution through these
`general_settings` keys:

- `aawm_route_use_x_forwarded_for: true`
- `aawm_route_trusted_proxy_ranges: ["172.18.0.1/32"]`

`_extract_aawm_route_request_client_ip` copies the active settings, maps the
route-specific values to the existing `IPAddressUtils` XFF/trusted-proxy keys,
and passes that effective copy to `get_mcp_client_ip`. It does not mutate global
settings or enable XFF for authentication, MCP access control, or other IP-based
paths. Do not enable global `use_x_forwarded_for` for this tunnel.

This config is intentionally narrow:
- Only connections from `172.18.0.1/32` (the Thoth Docker gateway for the SSH
  local-forward tunnel path) can provide a usable `x-forwarded-for`.
- All other direct IPs (including untrusted public/private peers) are rejected as
  forwarding sources, and attribution falls back to the direct socket IP.
- Untrusted forwarded headers cannot make a request look like a tailscale/WSL
  client.

For the SSH tunnel flow, request origin drops from WSL source address to the
Docker gateway IP (`172.18.0.1`) at the transport layer. The only remaining way
to preserve originating WSL identity is to send `x-forwarded-for: 100.100.7.5`
through that trusted gateway and let `100.100.7.5` resolve via MagicDNS to
`desktop-qjhrj1m-wsl`.

Local Thoth-originating requests still rely on direct loopback and Tailscale
self-snapshot behavior (`tailscale_self`), so this trust-boundary change should
not replace the existing direct local attribution path.

## Anthropic / Claude Context Window Selection

LiteLLM records **requested** Claude/Anthropic context-window mode in
`session_history.metadata`. This is evidence from request headers, retained
beta metadata, or model suffix labels—not an inference from observed input
token volume.

Persisted keys (allowlisted in `metadata`):

- `anthropic_context_window_mode`: `extended_1m`, `default_200k`, or `unknown`
- `anthropic_context_window_requested_tokens`: `1000000`, `200000`, or `null`
  when unavailable
- `anthropic_context_window_source`: how the mode was determined, for example
  `anthropic_beta_header`, `model_suffix_1m`, `no_extended_context_evidence`,
  or `unavailable`
- `anthropic_context_window_beta`: safe retained beta token when present (for
  example `context-1m-2025-08-07`); omitted when not captured
- `anthropic_context_window_classification`: `classified` or `unavailable`

Header evidence is read from direct `anthropic-beta` / `x-pass-anthropic-beta`
values and retained shapes such as `llm_provider-anthropic-beta` on forwarded
metadata. Model suffix evidence uses retained labels such as `claude-opus-4-7[1m]`
on `inbound_model_alias`, `requested_model_alias`, or related metadata before
normalization.

Live session-history writes may stamp `default_200k` when traffic is clearly
Anthropic but no extended-context evidence exists. Historical backfill only
classifies rows when retained header or suffix evidence exists; otherwise it
sets `unknown` / `unavailable` markers.

## Responses terminal stream semantics

OpenAI/Codex Responses passthrough streams now treat
`response.completed`, `response.failed`, and `response.incomplete` as the
shared terminal event set for both logging reconstruction and
`_collect_responses_response_from_stream`.

- Recognized failed/incomplete terminals are logged with standard logging
  `status=failure` and carry stable terminal diagnostics in `_hidden_params`:
  bounded/redacted `responses_terminal_error` and bounded/redacted
  `responses_terminal_incomplete_details` reason. The collector keeps the full
  terminal `response` payload (including status and incomplete details) for
  adapter behavior while only persisting bounded/redacted fields for
  diagnostics.
- Post-first-byte proxy terminal chunks that emit `response.failed` + `[DONE]`
  are consumed as first-class terminal events by both the logging handler and
  the Responses collector.
- The only synthesized success fallback is the explicit clean
  `response.output_text.done` + `[DONE]` shape with no formal terminal event;
  that path is marked in hidden params as estimated/synthesized.
- Streams with no recognized terminal event and no clean done-only fallback
  produce no reconstructed logging success; the collector closes the source
  iterator and raises HTTP 502.

### Repairing existing rows (`--repair-session-history`)

To stamp or refresh Anthropic context-window metadata on rows already stored in
`public.session_history`, use the backfill script in repair mode. Repairs call
`_enrich_backfill_anthropic_context_window_metadata`, which classifies from
retained beta headers and model suffix labels only—not from input token volume.

```bash
./.venv/bin/python scripts/backfill_session_history.py \
  --repair-session-history \
  --repair-anthropic-context-window \
  [--provider anthropic] [--model claude-opus-4-7] \
  [--request-id <litellm_call_id>] [--trace-id <id>] [--session-id <id>] \
  [--from-start-time <iso>] [--to-start-time <iso>] \
  [--limit N] [--batch-size N]
```

Omit `--apply` for a dry run. JSON output includes `scanned_rows`,
`rows_with_updates`, and `anthropic_context_window_updates`. With `--apply`, only
`metadata` JSONB is updated for context-window changes when
`--repair-anthropic-context-window` is used without `--repair-costs` or
`--repair-tenant-ids`. Combine flags to run multiple repair passes in one scan.

The multi-purpose repair command above paginates by
`(start_time ASC NULLS LAST, litellm_call_id ASC)` rather than `LIMIT/OFFSET`.
Its apply paths reuse one pool connection per page and batch matched updates
with `executemany` (Gemini control-plane repair reuses the same page connection
inside one transaction). The provider-cache repair below has its own
`session_history.id` keyset cursor.

`unknown` / `unavailable` on repaired historical rows means retained evidence in
stored metadata (and `inbound_model_alias` when present) was insufficient to
classify extended context; it does not mean LiteLLM inferred a window from
observed token counts.

### Repairing provider-cache / reasoning / git rollups

When the original proxy spend-log source is unavailable locally, use
`scripts/repair_session_history_provider_cache.py` to re-derive observability
fields from stored `session_history` rows plus
`session_history_tool_activity`:

- normalized `provider`
- reasoning token source/fields
- provider-cache status / miss token / miss cost columns and matching
  `metadata.usage_provider_cache_*` plus `{provider_family}_provider_cache_*`
  keys (generated from one field catalog)
- git commit/push rollups

Operator safety (RR-087):

- Default is dry-run (scan + summary only; no writes and no DDL).
- `--apply` persists repaired column/metadata values.
- `--ensure-schema` is an **opt-in emergency bootstrap** that applies the shared
  SQL constants from `aawm_agent_identity` (CREATE/ALTER/INDEX). Schema is
  migration-owned; do not pass this flag against a live production database
  unless you intentionally accept the brief ACCESS EXCLUSIVE lock windows.
- Both `--apply` and `--ensure-schema` refuse to run unless
  `current_database()` equals `--target-db-name` (default `aawm_tristore`).
  Pure dry-run may still report a mismatched database name without aborting.
- Pagination is keyset by `session_history.id` with `--batch-size` (default 500)
  and optional `--limit` on rows updated after scanning.
- Git counts are reconciled only when the tool-activity join is complete
  (`has_tool_activity`). Incomplete joins leave stored counts untouched so an
  empty join cannot zero real history; complete joins can lower previously
  over-counted values.
- Prefer one repair/backfill script at a time against `session_history`; this
  path still replaces the full `metadata` JSONB document for rows it updates.

```bash
# Dry-run summary against whatever DSN AAWM_DIRECT_DATABASE_URL / AAWM env resolves
./.venv/bin/python scripts/repair_session_history_provider_cache.py \
  --limit 100

# Apply against the exact tristore database only
./.venv/bin/python scripts/repair_session_history_provider_cache.py \
  --target-db-name aawm_tristore \
  --apply \
  --batch-size 500
```

JSON output includes `mode`, `database`, `target_db_name`, `ensure_schema`,
`schema_bootstrapped`, `scanned_rows`, `repaired_rows`, and
`provider_status_counts`.

## Codex Prompt-Cache Drop Query (D1-802)

`scripts/query_codex_prompt_cache_drops.py` lists recent Codex prompt-cache
drops from `aawm_tristore.public.session_history` without writing. It expands
validated `metadata.codex_prompt_cache_v1` attempts by their exact
`{litellm_call_id, ordinal}` locator and applies one conjunctive predicate:

- the attempt is a native Codex OAuth follow-up (`is_follow_up` true);
- current reported input tokens are strictly greater than 100,000;
- the gap is `followup_started_at_utc - predecessor
  .native_terminal_observed_at_utc`, within `[0, 10]` seconds inclusive;
- predecessor reported input tokens are positive;
- predecessor cached share is strictly above 75%
  (`4 * cached > 3 * input`, exact integer arithmetic);
- current cached share is strictly below 10% (`10 * cached < input`).

Usage is presence-bearing: `absent` and `invalid` usage never qualify, while a
`reported` zero stays distinct from absence. The predecessor is the reference
recorded at logical ingress and joined on that exact locator; it is never
inferred from `LAG`, ordinal adjacency, or chronology.

The `[since, until)` window filters on the sealed
`native_terminal_observed_at_utc` observation time, not ingestion time, so a
delayed replay of an older event is still found in the window where the drop
was observed. Optional filters are `--account-hash`, `--model` (actual sent
model), and `--session-id` (canonical session). Results are ordered newest
first, then by call ID and ordinal.

```bash
./.venv/bin/python scripts/query_codex_prompt_cache_drops.py \
  --since 2026-12-06T12:00:00Z --until 2026-12-06T13:00:00Z \
  --environment litellm-alpha --format table
```

`--format json` (default) prints `database`, `environment`, `since`, `until`,
`limit`, `timeout_ms`, `truncated`, `matches`, and `exclusions`. Each match
carries the attempt identity, token counts and cached shares, `gap_seconds`,
the recorded `comparison`, and a `classification`:

- `changed` — the comparison found a changed or truncated prefix or a
  cache-affecting settings change, or the provider reported a diagnostic.
  Differences limited to `prepared_body` or `residual_envelope` do not
  trigger this classification.
- `unavailable` — no available comparison was recorded.
- `unchanged_unexplained` — the prior items matched positionally and no
  cache-affecting setting changed or provider diagnostic was supplied.

`append_only` describes ordered input reuse independently of settings.
Appends and truncations report the first differing index and use
`end_of_input` for the side that ended there.

Alpha reads producer settings from the optional
`.analysis/codex-prompt-cache-alpha.env` file. Keep it
owner-readable only and use a dedicated namespace and a stable, managed
32-byte Base64 key. Recreate only the alpha container to load changes to this
file. Redis expires active baselines after 30 minutes. Its existing AOF can
retain older fingerprint records until rewrite.

A caller on a proxy without authentication can produce attempt telemetry.
Its comparison reports `auth_scope_unavailable` and creates no Redis
baseline.

Before querying a large `aawm_tristore` history, apply
`scripts/apply_codex_prompt_cache_drops_index_2026_12_06.sql` as the table
owner outside a transaction. The concurrent partial index lets PostgreSQL
locate D1-802 rows without scanning unrelated history.

`exclusions` names conflicted current/predecessor attempts and rows that fail
the predicate on re-validation, each with a reason; they are never silently
dropped. `truncated` true means `--limit` was reached and older drops may
exist: narrow the window or raise the limit (maximum 500) before treating the
result as complete. An empty result is not proof of diagnostic coverage; it
only means no persisted v1 attempt matched in that window.

The run is `SET TRANSACTION READ ONLY` with a transaction-local
`statement_timeout` (`--timeout-ms`, default 5000), refuses any database other
than `aawm_tristore`, and issues no DDL. Raw bodies, fingerprints, credentials,
turn-state values, promotion tickets, and arbitrary metadata never appear in
the output.

## Prompt-Cache Report (D1-826)

`scripts/prompt_cache_report.sql` is the only classification and rate
implementation. It is one read-only `SELECT` over
`aawm_tristore.public.session_history`: `$1::jsonb` in, and one `jsonb`
column named `report`. The statement does not rewrite rows.
`scripts/query_prompt_cache.py` validates bounds, binds that JSON, and prints
`report`. It is not a second rate implementation. It imports no writer,
spool, or adapter, and it puts no credentials in arguments, output, or
artifacts.

Required `$1` fields are `since`, `until`, and `environment`. The scan window is
`(since, until]` on row `start_time`, plus a lookbehind bounded by
`lookbehind_seconds`. An attempt is inside the report window when its own
dispatch time is in `(since, until]`. A row that starts before `since` is
still read when that session already has a row in the window, or when one of
its attempts has a dispatch time inside the window. An omitted or null
optional filter applies no filter: `provider`, `model`, `endpoint`, `alias`,
`account_scope`,
`revision`, `workload`, `phase`, `session_id`, and `attempt_id`. Also
optional are `details` (default false), `limit` (default 50, maximum 200),
`group_limit` (default 1000, maximum 2000), `lookbehind_seconds` (default
1800), and `comparison_gap_seconds` (default 600).
`comparison_gap_seconds` is not a provider TTL. `limit` bounds details.
`group_limit` bounds the `groups` array. `summary` still counts every group.

CLI flags are `--since`, `--until`, `--environment`, `--format json`,
`--provider`, `--model`, `--endpoint`, `--alias`, `--account-scope`,
`--revision`, `--workload`, `--phase`, `--session-id`, `--attempt-id`,
`--details`, `--limit`, `--group-limit`, `--preset` (`1h`, `24h`, `48h`,
or `7d`),
`--via-docker`, and `--fixture-database`. A preset is relative to `--until`,
or to UTC now when `--until` is omitted, and is rejected together with
`--since`. The script rejects naive times, a `since` greater than or equal
to `until`, and a window longer than 31 days. The statement timeout defaults
to 15 seconds. A window of at least 48 hours, including an exact 48 hour
window and presets `48h` and `7d`, uses 45 seconds only when
`--statement-timeout-seconds` is omitted. A shorter window, including presets
`1h` and `24h`, stays at 15 seconds. An explicit value, including 15, 14, or
16, is kept. The maximum is 60 seconds. The timeout is set on a `READ ONLY`
transaction. That transaction also sets `jit` off for this statement only.
It does not change the server setting. The 15 and 45 second defaults stay
in place. This report does not set the Dashboard Shell timeout, and it
does not change database-wide settings or add an index. Workload and phase
filters, including `--workload ordinary --phase warm --environment
litellm-alpha --limit 200`, are applied after the `start_time` and
environment scan. They do not widen that scan. The SQL also rejects a window
longer than 31 days, a lookbehind outside 0 to 31 days, and a blank explicit
filter such as `session_id`. Those requests match no rows and set
`coverage.completeness` to `gapped`. Missing required bounds do the same.

The verified interactive command carries no credentials. With no
`--statement-timeout-seconds`, the interactive 15-second default applies
to the 1-hour window and the 24-hour window.

```bash
./.venv/bin/python scripts/query_prompt_cache.py --since <UTC> --until <UTC> --environment litellm-alpha --format json --via-docker aawm-dev-postgresql
```

The scheduled Thoth observer does not use that default.
`prompt_cache_query_window` from THOTH-142 `9bb36bdc` passes
`--statement-timeout-seconds 45`, `--workload ordinary`, `--phase warm`,
`--limit 200`, and no `--details` on each query it runs.
The scheduled current window is the 1-hour window. The live observer
omits the preceding 24-hour baseline when a successful, valid current
report has complete coverage and a literal empty groups array. No
baseline comparison or recovery is inferred. Nonempty groups and
incomplete coverage still require the prior 24-hour window.

`--via-docker` runs that container as the current user and refuses every
database except `aawm_tristore`. In-cluster hostnames do not resolve on this
host; `--via-docker` is the supported path. Tests may pass
`--fixture-database` only when the name matches
`pc16_report_fixture_[a-z0-9_]+`. Dashboard Shell may mount only
`scripts/prompt_cache_report.sql` read-only from the persistent checkout.
There is no worktree bind and no arbitrary SQL endpoint.

`schema_version` 1 carries `since`, `until`, `environment`, `groups`,
`details`, and `coverage`. The producer object is
`metadata.pc16_cache_evidence_v1`. An absent object is a historical row.
Column defaults are not native evidence. `coverage.completeness` is
`complete`, `truncated`, or `gapped`. `truncated` wins when a limit binds.
Otherwise the report is `gapped` when bounds are missing or a `start_time`
is null, and `complete` otherwise. `comparison_gap_is_provider_ttl` is
false. `ordinary_baseline_workloads` is `["ordinary"]` only. Missing
producer tags are not ordinary activity. A historical row without the
producer object gets `workload` `unknown`, `workload_source` null,
`history_confidence` `low`, and `history_reason`
`missing_producer_evidence`. A group has `baseline` true only when
`workload` is `ordinary`, `attempt_class` is `sent`, and `workload_source`
is `trusted_launch` or `ingress`. Validation, synthetic, unknown, inferred,
retries, failures, proxy, timing-only, non-generation, and unsent rows are
not baselines.

An explicit zero is a miss: presence `present` and count `0` is a confirmed
miss. A native cached-read count on the attempt wins over the shared row
column, including when that column is a larger positive `GREATEST` merge. A
positive `cache_read_input_tokens` column is a hit only when it is
attributable to this send: a historical row, or one xAI or Grok attempt
whose native cached read is missing or absent. That attempt matches
`provider_cache_status` `partial_cache_hit`, or status `hit` with
`provider_cache_miss` true and `provider_cache_miss_reason`
`partial_cache_hit`. A partial read stays a hit. Input and cached totals
for a row use that same source. Cache creation and a proxy response cache
are not provider reads. `unsupported` or
`ineligible` is ineligible and ignores the shared column. A default `0`
without native evidence is `unknown`, not a miss. So is `missing`, `invalid`,
`unknown`, `error`, or a historical `0` without a miss reason. On a row with
several attempts, a missing native count stays unknown. A historical miss
also requires `provider_cache_status` `miss`, `provider_cache_miss` true, a
non-empty miss reason, and `cache_read_input_tokens` `0`.

`hit_rate` and `token_reuse` are fractions in `0..1`, or null. Both are
taken from totals over the measured population, where measured is hits plus
misses. They are never averages of per-row rates. `hit_rate` is hits divided
by measured. `token_reuse` is the sum of cached-read tokens divided by the
sum of input tokens over that same population. Either ratio is null when its
denominator is `0` or any measured row lacks a present count.

`history_kind` is separate from phase. It is `new`, `idle`, `continuing`, or
`unknown`. The report uses `comparison.predecessor_attempt_id` only when
availability is `available` and the reason is not `scope_mismatch`,
`identity_unavailable`, `retry`, `fallback`, or `parallel_branch`. The
predecessor itself must be a counted send. A non-send link does not supply
ids, counts, or phase. Otherwise it does not invent a cross-session link. A
historical row may estimate phase from the prior deduplicated send in the
same `session_id`. That estimate stays weaker: it does not copy predecessor
ids, times, or counters unless provider, model, endpoint, and a non-null
account all match and the link is the producer predecessor or the trusted
`metadata.codex_prompt_cache_v1` predecessor. The codex predecessor must be
in that same session. `predecessor.ordinal` must match an attributable
predecessor ordinal. A missing ordinal is not a match. A codex account hash
comes from the attempts entry whose key matches this attempt's ordinal, or
from the only attempt when this attempt has no ordinal and the map has one
entry. A shared `litellm_call_id` does not select a sibling. A sibling hash
or count is not borrowed. A null account is not a match and is not by itself
a scope break. Projection of predecessor ids, gap, end time, and counters
requires that match to be true. A known predecessor that does not match is
`unknown`, not `new`, and is not replaced by session order. `history_kind`
`new` and phase `cold` apply when `comparison.reason` is `first_request`,
when trusted `classification.session_relation` is `new_session`, or when
this dispatch is the earliest non-null dispatch for that session and
environment. `history_kind` `idle` applies for trusted `idle_gap`,
including when an explicit predecessor is outside the lookbehind, or when
the gap is greater than `comparison_gap_seconds`. Phase stays `cold` for
that idle relation
except when the producer phase is `compaction` or `post_compaction`, or
`comparison.reason` is `compaction_boundary`. Those stay
`compaction` or `post_compaction` while history stays `idle`.
`compaction_boundary` has no predecessor id, and this report does not
invent one. `new_session` and `idle_gap` are kept before an unresolved link
is called `unknown`.
A missing lookbehind predecessor is otherwise `unknown`, not `new`. Phase
`warm` and `history_kind` `continuing` apply when the gap is in
`[0, comparison_gap_seconds]`, the route did not switch, and either there
is no explicit predecessor link or that link is a trusted same-scope
projection. A historical estimate with no explicit predecessor id may stay
on that weaker path and still does not copy predecessor fields. A found
predecessor with no trusted account does not become warm or
`first_followup`. A provider, model, endpoint, or two differing non-null
accounts make phase `unknown`, `history_kind` `unknown`, and `scope_break`
true. `identity_unavailable` forces phase and history `unknown` and
`scope_break` false. An explicit link that is missing or not trusted is
rejected before a producer `warm` phase is trusted. Producer `compaction`
and `post_compaction` stay in effect when history is `idle`. Otherwise a
producer `phase` still wins over the computed phase. `first_followup` is
true only for the first warm send after a cold or compaction send. The
boundary and the session lag use one order: dispatch time, attempt
ordinal, row id, then attempt id. A non-send does not move that boundary.
`post_compaction` is false.

Dedup keeps each dispatched attempt. The key includes the resolved
provider, model, and endpoint, the account scope, and the session, then
`attempt_id` when present. Otherwise it is `logical_call_id`,
`attempt_ordinal`, and `dispatch_kind` when the logical call and ordinal
are both present. It falls back to `litellm_call_id`, then the row id. The
same attempt id does not collapse across a different provider, model,
endpoint, account, or session. A null session does not match another null
session; the row id keeps those copies apart, while the window and
lookbehind copies of one row still collapse. A null account is handled the
same way. Rows are not collapsed on `logical_call_id` alone.
`mirrored_observation` true is dropped. `retry` and `fallback` stay their
own `attempt_class` and stay outside the ordinary baseline. `--attempt-id`
matches `attempt_id`. It matches `litellm_call_id` or the row id only when
the attempt has no `attempt_id`.

`prefix_change_measured` counts measured rows whose comparison availability
is `available`, including unchanged prefixes. `unexplained_prefix_changes`
counts changes inside that population whose `provider_reported_cause` is
absent or not one of the closed cause tokens. The same token is
`attributed_cause` on the detail. Any other text stays `unknown` and does
not explain the change. When that population is empty, both fields are
null. Zero unexplained changes with a positive measured count means the
known comparisons were observed and none were unexplained. A historical row
with no comparison is unobserved, not zero changes. A shared history-row
latency or cost is not added to a group when that row holds more than one
attempt.

`summary` is the full population: `attempts`, `measured`, `hits`, `misses`,
`unknown`, `ineligible`, `groups_total`, `groups_returned`, `details_total`,
`details_returned`, `conflict_attempts`, and the same prefix fields.
`conflict_attempts` counts attempts whose stored `conflicts` entry is true.
It is not an extra send. `groups` and `details` are still limited. A null
`start_time` inside the `created_at` window is a gap
count only: `{"kind":"null_start_time","count":N}`. An explicit null or
invalid `started_at` on a scanned row is
`{"kind":"unobservable_dispatch","count":N}`. A sealed `unsent` or
`reservation` row whose clocks are null stays `unsent` when its row
`start_time` is inside the window, and that null clock is not a gap. A
missing clock key on a historical row still uses the row time. Gap objects
do not carry call or session identifiers. The count respects `environment`
and `session_id`. Other filters do not attach identifiers from rows outside
the filter.

Details appear only when requested, include misses only, and stay within
`limit`. They are privacy-safe and omit raw content. A detail may carry
`group_ref`, `call_id`, `attempt_id`, `predecessor_call_id`, `session_id`,
`gap_seconds`, `outcome`, `miss_reason`, `token_source`, current and
predecessor token counts, `first_divergence_index`, `settings_changed` key
names, route, timing, and `evidence_limits`. Predecessor ids, timing, and
counters are present only for a trusted link. Each detail also carries
`comparison_reason`, `observed_difference`, and `attributed_cause`. Those
three are closed tokens or the literal `unknown`. `comparison_reason` keeps
`final_wire_unavailable` and every closed reason already recognized.
Unrecognized reasons remain `unknown`.
`removed` is an observed difference. Free text is not copied. A detail never
includes raw messages, tool schemas, cache keys, or credentials.

Every group and every detail carries the same `group_ref` when they share a
group. `coverage.group_reference` names the algorithm
`md5-postgresql-jsonb-text-v1` and the field list. The value is the MD5 hex
digest of that object's PostgreSQL `jsonb` text. Nullable alias, account
scope, and revision are inside the digest, so a detail joins its group by
`group_ref` when those values are null and when the arrays are paged
separately. The digest has no session id, prompt, or credential. Match the
emitted value. Another JSON encoder is not the same digest.

`incomplete` is `terminal_outcome` `incomplete`, including when `end_time`
is set, or a known dispatch whose own completion time is null. An explicit
null `completed_at` stays null and does not borrow the row `end_time`, so
that attempt is not a measured send. `unconfirmed` is a null completion
without a call type, attempt id, dispatch kind, terminal outcome, cache
status, or producer object. Neither is a counted send or a predecessor.
`failed` is `terminal_outcome` `failed`, `cancelled`, or `error`, or
`empty_completion_failure`. A missing `end_time` alone is not a failure.
`proxy`, `timing_only`, and `non_generation` are classified before
`retry` and `fallback`. Non-generation includes `embedding`, `aembedding`,
`arerank`, and the other async non-generation call types. Counted sends are
`sent`, `retry`, `fallback`, and `failed` with a verifiable dispatch time.
An attempt uses `started_at` and `completed_at` as UTC epoch seconds when
those numbers are present. An explicit null or invalid clock stays null. A
flat legacy row with those keys absent uses the row times. A row of several
attempts does not borrow another attempt's clock, a sibling account hash, or
shared row latency and cost. A positive xAI or Grok partial read may use
the row's cached-read count only for one attempt whose native counter is
missing or absent. The row matches status `partial_cache_hit`, or status
`hit` with miss true and reason `partial_cache_hit`. Invalid, error,
unknown, unsupported, and a genuine miss do not. `proxy`,
`timing_only`, `non_generation`, `unsent`, `incomplete`, and `unconfirmed`
stay visible in their own groups and stay out of `counted_sends` and
predecessor chains. A normal 24h or 48h group
page is intended to fit in the default `group_limit`. A 7d page may
truncate; `summary` and `groups_total` remain the coverage figures.
`completeness` is `truncated` when either the group page or the detail page
is short of its total.

The following object is a synthetic example. It is not live data. Its
`group_ref` is a 32-hex shape placeholder, not the MD5 of that object.

```json
{"schema_version":1,"since":"2026-12-15T00:00:00Z","until":"2026-12-16T00:00:00Z","environment":"litellm-alpha","groups":[{"group_ref":"00000000000000000000000000000000","provider":"openai","model":"gpt-5.4","endpoint":"responses","workload":"ordinary","workload_source":"trusted_launch","phase":"warm","first_followup":true,"history_kind":"continuing","history_confidence":"high","history_reason":null,"attempt_class":"sent","baseline":true,"scope_break":false,"route":{"paid":null,"free":false,"direct":true,"aliased":false,"codex_via_grok":false},"alias":null,"account_scope":"digest_example","revision":"05cb8c45d7561ad1b4ce1490b371310b55bed0f8","estimate_quality":"producer","attempts":4,"measured":3,"hits":2,"misses":1,"unknown":1,"ineligible":0,"input_tokens":3000,"cached_tokens":1800,"write_tokens":0,"uncached_input_tokens":1200,"hit_rate":0.666667,"hit_rate_numerator":2,"hit_rate_denominator":3,"token_reuse":0.6,"token_reuse_numerator":1800,"token_reuse_denominator":3000,"prefix_change_measured":2,"unexplained_prefix_changes":1,"latency_ms":null,"latency_samples":null,"estimated_cost_usd":null,"observed_cost_usd":null,"price_basis":null}],"summary":{"attempts":4,"measured":3,"hits":2,"misses":1,"unknown":1,"ineligible":0,"groups_total":1,"groups_returned":1,"details_total":1,"details_returned":1,"prefix_change_measured":2,"unexplained_prefix_changes":1,"conflict_attempts":0},"details":[{"group_ref":"00000000000000000000000000000000","call_id":"attempt-2","attempt_id":"attempt-2","predecessor_call_id":"attempt-1","session_id":"sess-1","gap_seconds":4.2,"outcome":"miss","miss_reason":"explicit_zero","current":{"input_tokens":1000,"cached_tokens":0,"write_tokens":0},"predecessor":{"input_tokens":900,"cached_tokens":800,"write_tokens":0},"first_divergence_index":12,"settings_changed":["tools"],"route":{"paid":null,"free":false,"direct":true,"aliased":false,"codex_via_grok":false},"timing":{"start_time":"2026-12-15T12:00:04Z","predecessor_end_time":"2026-12-15T12:00:00Z"},"token_source":"native","comparison_reason":"unknown","observed_difference":"removed","attributed_cause":"unknown","evidence_limits":["no_raw_content","no_credentials","no_arbitrary_sql"]}],"coverage":{"completeness":"complete","truncation":{"groups":false,"details":false},"gaps":[],"comparison_gap_seconds":600,"comparison_gap_is_provider_ttl":false,"lookbehind_seconds":1800,"estimate_quality":"producer","producer_field_source":"metadata.pc16_cache_evidence_v1","group_reference":{"algorithm":"md5-postgresql-jsonb-text-v1","join":"group_ref","fields":["account_scope","alias","aliased","attempt_class","baseline","codex_via_grok","direct","endpoint","estimate_quality","first_followup","free","history_confidence","history_kind","history_reason","model","paid","phase","provider","revision","scope_break","workload","workload_source"]},"scanned_in_window":4,"counted_sends":4,"predecessor_context_rows":1,"ordinary_baseline_workloads":["ordinary"],"excluded_from_ordinary_baseline":["validation","synthetic","unknown","inferred","retry","fallback","failed","incomplete","unconfirmed","proxy","timing_only","non_generation","unsent"]}}
```

## Runtime / Client Identity Backfill

`scripts/backfill_session_history_runtime_identity.py` fills missing
`session_history` runtime and client identity columns from Langfuse ClickHouse
GENERATION observations (the same fields live traffic derives via
`_build_session_runtime_identity`).

Operator contract:

- Default mode is dry-run. Pass `--apply` only after reviewing the JSON summary.
- The script aborts unless `current_database()` equals `--target-db-name`
  (default `aawm_tristore`).
- ClickHouse auth is resolved **once** in `main()` from CLI flags / env
  (`CLICKHOUSE_*` or `LANGFUSE_CLICKHOUSE_*`) and threaded into preflight and
  fetch helpers (no per-layer re-derivation).
- Observation fetch is keyset-paginated on `observations.id` with
  `--clickhouse-page-size` (default 1000). Optional
  `--clickhouse-max-pages` caps one run; resume a partial/timeout run with
  `--clickhouse-resume-after-id <last_observation_id>` (exclusive).
- PostgreSQL temp-table loads batch with `--insert-batch-size` (default 1000).
- JSON summary includes `clickhouse_page_size`, `clickhouse_pages_fetched`,
  `clickhouse_last_cursor_id`, and `insert_batch_size` so operators can resume
  without re-scanning from the start of history.

```bash
# Dry-run (default)
./.venv/bin/python scripts/backfill_session_history_runtime_identity.py

# Resume a large history after a partial fetch
./.venv/bin/python scripts/backfill_session_history_runtime_identity.py \
  --clickhouse-page-size 500 \
  --clickhouse-resume-after-id <last_cursor_id> \
  --insert-batch-size 500

# Apply against the exact tristore database
./.venv/bin/python scripts/backfill_session_history_runtime_identity.py \
  --target-db-name aawm_tristore \
  --apply
```

Optional port-derived environment correction remains opt-in via
`--derive-environment-from-port` and
`--correct-default-environment-from-port`.

## Host Attribution

`public.session_history` includes nullable `client_ip` and `host_name` text
columns. They capture the incoming LiteLLM client address and the resolved
display host used by AAWM route logging.

- `client_ip` stores the canonical requester IP literal when one is available.
- `host_name` stores the resolved host label shown in route rollup headers, for
  example `thoth` from Tailscale/MagicDNS reverse lookup, the local machine's
  Tailscale MagicDNS short hostname when loopback or Docker gateway-adjacent
  traffic is attributed via lookup (`magicdns_local`), `localhost` when that
  local lookup fails, or the IP literal when DNS has no better label.
- Metadata may also retain `client_ip_source` and `host_name_source` for debugging
  (`request_client`, `x_forwarded_for`, `loopback`, `docker_bridge_gateway`,
  `tailscale_self`, `tailscale_self_cache`, `reverse_dns`, `magicdns_reverse`,
  `magicdns_local`, `magicdns_local_cache`, `reverse_dns_cache`,
  `magicdns_reverse_cache`, `ip_literal`, `ip_literal_cache`).
- A private LAN address ending in `.1` is insufficient to identify a Docker
  bridge gateway. LiteLLM checks the local IPv4 routing table. Other LAN
  peers use reverse DNS and keep their own IP when no name is available.
- Alpha sets `AAWM_ROUTE_HOST_LOCAL_SERVICE_VIP` to the shared Tailscale VIP.
  A request from Thoth to that VIP can use the VIP itself as its source.
  LiteLLM keeps the source IP and displays the local host name. This setting
  grants no trust to forwarded headers.
- For local display sources (loopback, unspecified, link-local, Docker bridge
  gateway or the configured service VIP), LiteLLM resolves the host label in
  this order:
  1. A sanitized Tailscale self identity snapshot (for example
     `Self.DNSName`, `Self.TailscaleIPs`, and `MagicDNSSuffix` only) from a
     read-only directory mounted at `/host/aawm` in `litellm-dev`, with the
     snapshot file at `/host/aawm/tailscale-self.json`.
  2. The existing hostname/MagicDNS discovery path: process-visible
     `100.64.0.0/10` addresses, hostnames/FQDNs from the process and optional
     read-only host hostname files such as `/host/etc/hostname`, tailnet search
     domains from resolver config, direct MagicDNS A lookups, and MagicDNS PTR
     for the final short hostname.
  3. `localhost` when neither path yields a label.
  The snapshot path is configurable with
  `AAWM_ROUTE_HOST_TAILSCALE_SELF_SNAPSHOT_PATH`; host operators can refresh it
  with `scripts/write_tailscale_self_snapshot.py` without mounting the Tailscale
  socket into the container. The dev compose mount uses
  `AAWM_ROUTE_HOST_TAILSCALE_SELF_SNAPSHOT_HOST_DIR` for the host-side snapshot
  directory. Results are cached under dedicated local-host cache keys so
  repeated local requests do not rescan discovery surfaces.
- For Tailscale CGNAT client IPs in `100.64.0.0/10`, LiteLLM tries normal reverse
  DNS first. If that misses, it queries the MagicDNS resolver at `100.100.100.100`
  directly for PTR and uses the returned short hostname when available.
- Successful hostname resolutions (including MagicDNS) use a longer cache TTL;
  IP-literal fallbacks use a shorter TTL so a later MagicDNS success can replace
  them without waiting for the full hostname cache window.

Route rollup headers use the exact display form
`repo#Client[version]@host`, for example
`aawm-infrastructure#Codex[0.142.5]@thoth /openai_passthrough/responses`.

## Repository And Tenant Attribution

`session_history.repository` identifies the workspace or project label used for
route grouping and drill-down. `session_history.tenant_id` is stricter: LiteLLM
only falls back from repository to tenant when metadata records a trusted
`repository_source`.

When request-time metadata includes a bounded route-rollup group header such as
`metadata.aawm_route_rollup_context.group_header_label='aegis@Claude[2.1.199]'`,
LiteLLM may recover the normalized repository prefix (`aegis`) for
`session_history.repository` and, when no stronger explicit tenant signal is
present, for `session_history.tenant_id`, but only when the prefix is a known
AAWM workspace repository. This fallback runs only after explicit tenant headers
and explicit repository metadata keys; it does not promote
`langfuse_trace_user_id`, `trace_user_id`, owner labels such as `zepfu`, or
other stale Codex trace-user values. Historical rows that never stored rollup
context in
`session_history.metadata` may require Langfuse observation metadata during
backfill or `repair_session_history_repository_identity.py` repair passes.

Trusted workspace absolute roots used for path→repository mapping are
configurable for non-developer hosts:

- `AAWM_WORKSPACE_ROOT` (default `~/projects`) — trusted projects
  prefix for absolute path extraction from cwd/workspace text and instruction
  files.
- `AAWM_CODEX_MEMORY_ROOT` (default `~/.codex/memories`) — Codex
  memory root that maps to the synthetic `codex-memories` repository label.

Trusted repository sources include explicit repository headers, explicit
metadata or `litellm_metadata` keys, and current workspace context such as
`<environment_context><cwd>...</cwd></environment_context>`,
`AGENTS.md instructions for ...`, or workspace-directory blocks. Codex traffic
uses a narrower tenant fallback rule: generic `metadata.repository` remains a
diagnostic repository label unless it names a known AAWM workspace repository.
Known workspace labels such as `aawm-tap`, `litellm`, or `dashboard-shell` may
be promoted to `tenant_id`; arbitrary labels, placeholder worktree names, owner
names, and file-like values are not promoted. Other trusted Codex sources remain
explicit headers, current `x-codex-turn-metadata` `project_path`, or current
workspace/cwd text. Recursive text scans
intentionally ignore assistant history and tool-output items such as
`function_call_output`, `custom_tool_call_output`, `tool_search_output`, and
reasoning blocks, because those can contain stale worktree paths or fixture
strings from earlier turns.

Ohmypi Responses rollups and alias audit context share the same payload
workspace extractor. Current instructions and user workspace context take
precedence over static Ohmypi provider repository headers and stale assistant
or tool-output paths. This includes `AGENTS.md instructions for`, `<cwd>`,
`environment_context`, `repoRoot`, and `working_directory`. Without a conflicting
current workspace, explicit repository headers remain usable; non-Ohmypi header
precedence is unchanged. The HV2 synthetic `omp-alpha-workspace` repository
retains its explicit `litellm` overlay label.

Rows where repository was inferred from untrusted text may keep a diagnostic
repository label, but file-like or cited-artifact candidates can remain
`repository=NULL` rather than being promoted to a misleading workspace. These
records include `metadata.repository_tenant_fallback_skipped=true` and
`metadata.tenant_id_source=repository_untrusted` so downstream reporting can
distinguish "untrusted/unresolved repository" from an omitted attribution field.
Claude CLI rows that arrive without a trusted `aawm_claude_project`, repository
header, or current workspace signal are also stamped as unresolved, with
`metadata.session_history_repository_unresolved_reason=no_trusted_claude_project_signal`,
rather than promoted from client name alone. `aawm_claude_project` must normalize
to a known AAWM workspace repository such as `dashboard-shell`; owner names such
as `zepfu`, placeholders, and file-like labels are retained only as diagnostic
metadata and are not used as `repository` or `tenant_id`.
The current missing-repository reason codes are:

- `no_trusted_repository_signal`: no trusted repository, tenant, workspace, or
  header signal was available for the row.
- `no_trusted_claude_project_signal`: Claude/Anthropic traffic had no trusted
  `aawm_claude_project` or equivalent current workspace signal.
- `no_trusted_grok_project_signal`: Grok/XAI traffic had no trusted project or
  current workspace signal.

Large groups of non-excluded null repositories are surfaced by the provider
status sidecar as `large_null_repository_cluster` anomalies until they are
repaired or stamped with an explicit durable unresolved classification such as
`metadata.session_history_repository_status=unresolved`.


Codex memory-writing workloads still record `metadata.source_repository`,
`metadata.workload_type`, and `metadata.workload_subtype` (and optional
`metadata.memory_workload_label` such as `litellm (memory)`) for diagnostics,
but `session_history.repository` and `session_history.tenant_id` group on the
base workspace repository (for example `litellm`) so dashboards do not split
memory traffic into a separate pseudo-repo.

Truncated or placeholder repository labels containing `...` are never accepted
as repository identities; repair jobs classify or resolve them instead of
preserving them on `repository` or `tenant_id`.

When a row already has a known workspace `repository` but
`metadata.tenant_id_source` is `repository_untrusted` or `trace_user_untrusted`
from an earlier stale `trace_user_id` or untrusted metadata pass, normalization
and `repair_session_history_repository_identity.py` may repair the row to
`repository=tenant_id=<known repo>` with `metadata.session_history_repository_status=repaired`
and `metadata.tenant_id_source=repository_repair`. Stale `trace_user_id` rejection
does not block that promotion when a valid current repository label is present.

Stale Codex `metadata.trace_user_id` values from compact/resume history are
diagnostic only. They may remain in `metadata.trace_user_id` for Langfuse and
session-history inspection, but LiteLLM does not promote them to
`session_history.tenant_id` unless the tenant came from an explicitly trusted
current source such as tenant headers, current `x-codex-turn-metadata`
`project_path`, or current workspace/cwd text. Rejected promotions are marked with
`metadata.tenant_id_source=trace_user_untrusted` and
`metadata.trace_user_tenant_fallback_skipped=true`.

Paths that appear only because prompt text, handoff notes, or completion output
referenced an artifact file, such as
`/home/zepfu/projects/<repo>/.analysis/suggestion.md`, proposal files, or other
`.analysis/` paths, do not establish `session_history.repository` or
`session_history.tenant_id` unless a trusted current-workspace source (headers,
current cwd/workspace blocks, or explicit metadata keys above) proves that repo is
the active workspace for the turn. Maintainers should treat those strings as
cited artifact locations, not as ownership signals.

Backfill or repair jobs may record the referenced artifact owner separately in
metadata (for example which repo owned the cited file) while keeping
`repository` and `tenant_id` null or setting them only from trusted
tenant/header/trace signals. That split keeps historical drill-down honest:
diagnostic artifact context without promoting stale prompt references into route
grouping.

### Repairing repository / tenant identity

Repository candidate resolution in `repair_session_history_repository_identity.py`
and project identity in `backfill_claude_auto_review_session_history.py` both use
`aawm_session_history.identity_selection.select_first_identity` for ordered
first-match selection. Each script still owns its source list and normalization
policy; only the selection contract is shared.


Use `scripts/repair_session_history_repository_identity.py` to repair malformed
or missing `session_history.repository` / `tenant_id` values and the owned
identity metadata keys that accompany them.

Operator safety (RR-088):

- Default is dry-run (scan + preview only; no writes).
- `--apply` persists repairs and optional unresolved classifications.
- `--apply` refuses to write unless `current_database()` equals
  `--target-db-name` (default `aawm_tristore`). Dry-run may still report a
  mismatched database name without aborting.
- Defaults for discovery directories are portable `Path.home()` paths
  (`~/projects`, `~/.codex/memories`). Missing or empty `--projects-dir` falls
  back to the local checkout name only and emits a `UserWarning` so reduced
  coverage is not silent.
- Same-session identity evidence is bounded with
  `--session-evidence-limit-per-session` (default 50, most recent by `id`) so a
  long-running session cannot load an unbounded evidence set.
- Metadata writes merge only the identity keys this script owns via Postgres
  JSONB concat (`metadata - clear_keys || owned_patch`). Unrelated keys written
  by concurrent sibling repair/backfill jobs are preserved. Prefer one
  repair/backfill script at a time against `session_history` when possible;
  repository and tenant columns are still replaced for updated rows.
- Candidate pagination is keyset by `session_history.id` with `--batch-size`
  (default 1000), optional `--cursor-id`, and optional `--max-id`.

```bash
# Dry-run against whatever DSN AAWM_DIRECT_DATABASE_URL / AAWM env resolves
./.venv/bin/python scripts/repair_session_history_repository_identity.py \
  --preview-limit 20

# Apply only against the exact tristore database
./.venv/bin/python scripts/repair_session_history_repository_identity.py \
  --target-db-name aawm_tristore \
  --apply \
  --batch-size 1000
```

Console summary includes `database`, `target_db_name`, `projects_dir`,
`memories_dir`, `session_evidence_limit_per_session`, `candidate_rows`,
`repairable_rows`, `classified_unresolved_rows`, and `applied`.

## Codex Review Decision Persistence

`public.session_history_codex_review_decisions` stores completed, successfully
parsed Codex review outcomes as normalized records beside
`public.session_history` in the same database and `public` schema. It is a
decision record, not a transcript or a replacement for route-rollup
diagnostics.

Stable identities and correlation are explicit:

- `decision_key` is the unique decision identity. It is derived from the
  reviewer call, an explicit decision/attempt identity
  (`review_attempt_key` and/or `review_attempt_number`), and explicit parent
  identity. It must never be derived from `outcome`, `rationale`, timestamps,
  row order, model order, or text similarity.
- `session_id` is the canonical session identity used for grouping.
  `correlation_status` is `attributed` only when that canonical session is
  present together with a parent actor (`parent_agent_name` and/or
  `parent_agent_id`) and/or `parent_thread_id`. `parent_litellm_call_id`
  narrows an already explicit parent relationship; a call ID alone never
  establishes attribution. Without those required identities, the row remains
  `unattributed`.
- Replays of the same reviewer call, explicit decision/attempt, and explicit
  parent reuse `decision_key` and are idempotent. A new retry/attempt has a
  distinct key and must not overwrite the earlier decision or outcome.

`outcome` is constrained to `allow` or `deny`. `rationale` is nullable:
`NULL` means the valid decision had no rationale, including a rationale-less
approval; it is not permission to invent text or treat the event as malformed.
A denial remains a durable decision even when no tool-activity row exists.

Rationales are sanitized, data-minimized, and bounded to at most 512
characters; retain the truncation indicator when applicable. Do not persist
prompts, transcript deltas, credentials, authorization payloads, raw request
or response bodies, or duplicated tool arguments/results. Decision rows and
any future association rows must follow the owning session-history retention
and deletion policy; they are not an indefinite transcript archive.

On an exact replay, stored identity and decision fields remain immutable.
Existing stored replay-enrichment values win; a replay may fill a previously
empty safe enrichment field but must not replace a value already stored.
Existing metadata keys also win during replay enrichment; new metadata keys
may be added without replacing an existing stored key.

`governed_tool_call_id` and `governed_tool_activity_key` are reserved nullable
slots for exact producer-supplied governed tool/action identities. They remain
nullable and no relationship may be inferred when they are absent. Any bounded
stable-ID representation must be derived from the full producer value, never
from a truncated prefix, so values that share a prefix cannot collide. No
relationship may be inferred from timestamps, row order, model order, session
proximity, rationale, tool name, or command text. Current cardinality is
intentionally unresolved: one canonical session may have zero-to-many
decisions, a decision may have no governed activity (for example, a denial or
abandoned action), and retries may produce multiple decisions for one logical
action. Do not assume one-to-one; use a normalized association table if exact
producer IDs establish a zero-to-many or many-to-many relationship.

### Schema Apply And Pre-Traffic Verification

Apply the canonical migration only to the active session-history database. On
Thoth, the development database is `litellm_dev` and the production database
is `litellm_prod`; `aawm_tristore` is dynamically injected by some runtime
configurations and is not the callback/session-history database target. The
migration requires the matching `expected_database` psql variable and aborts
before DDL when it is missing, empty, or does not match `current_database()`.
It also requires a nonempty `app_role` psql variable that resolves to an
existing PostgreSQL role.

```bash
# Development apply (`litellm_dev`).
psql --set=ON_ERROR_STOP=1 \
  --set=expected_database=litellm_dev \
  --set=app_role=litellm_dev \
  --dbname=litellm_dev \
  --file=scripts/apply_session_history_codex_review_decisions_2026_08_12.sql

# Production command shape only (`litellm_prod`).
# Production apply requires separate operator authorization and is not
# authorized or performed by this D1-616 correction.
psql --set=ON_ERROR_STOP=1 \
  --set=expected_database=litellm_prod \
  --set=app_role=litellm_prod \
  --dbname=litellm_prod \
  --file=scripts/apply_session_history_codex_review_decisions_2026_08_12.sql
```

The migration is safe to rerun and aborts unless `current_database()` is
exactly the supplied `expected_database` and `app_role` names an existing
PostgreSQL role. The runtime role owns the table and generated BIGSERIAL
sequence and has explicit table `SELECT`, `INSERT`, `UPDATE` and sequence
`USAGE` privileges. No `DELETE` or broad privileges are granted. Before sending
traffic that can emit review decisions, run these read-only checks against the
same database:

```sql
SELECT current_database();

SELECT to_regclass('public.session_history_codex_review_decisions')
    AS table_name;

SELECT conname,
       contype,
       pg_get_constraintdef(oid) AS constraint_definition
FROM pg_constraint
WHERE conrelid = 'public.session_history_codex_review_decisions'::regclass
ORDER BY conname;

SELECT indexname,
       indexdef
FROM pg_indexes
WHERE schemaname = 'public'
  AND tablename = 'session_history_codex_review_decisions'
ORDER BY indexname;
```

The first query must return the selected target (`litellm_dev` for
development or `litellm_prod` for production); the table query must return
`public.session_history_codex_review_decisions`; the constraint query must show
the primary key, unique `decision_key`, and the `allow`/`deny` plus
`attributed`/`unattributed` checks; and the index query must show every
canonical index created by the migration.

The following bounded query lists decisions for a canonical session without
reading rationale, metadata, arguments, or response bodies:

```sql
SELECT h.litellm_call_id,
       h.session_id,
       d.decision_key,
       d.outcome,
       d.correlation_status,
       d.review_attempt_number,
       d.review_attempt_key,
       d.governed_tool_call_id,
       d.governed_tool_activity_key
FROM public.session_history AS h
JOIN public.session_history_codex_review_decisions AS d
  ON d.reviewer_litellm_call_id = h.litellm_call_id
 AND d.reviewer_session_id = h.session_id
 AND d.session_id = h.session_id
WHERE h.session_id = $1
ORDER BY h.created_at DESC, d.created_at DESC
LIMIT LEAST($2, 100);
```

Only after the producer supplies an exact stable tool-call ID may a consumer
continue to governed activity. Never substitute time, index, name, or
session-only matching:

```sql
SELECT d.decision_key,
       d.outcome,
       a.litellm_call_id,
       a.session_id,
       a.tool_call_id,
       a.tool_index,
       a.tool_name
FROM public.session_history_codex_review_decisions AS d
JOIN public.session_history_tool_activity AS a
  ON a.tool_call_id = d.governed_tool_call_id
 AND a.session_id = d.session_id
WHERE d.session_id = $1
  AND d.governed_tool_call_id IS NOT NULL
ORDER BY d.created_at DESC, a.created_at DESC
LIMIT LEAST($2, 100);
```

Remaining dependencies are D1-615 event production of the validated completed
decision and canonical/immediate-parent identities, producer-owned stable
action/tool IDs (including proposed actions that never execute), and live
development proof: confirm `current_database()` is `litellm_dev`, apply and
verify the canonical migration there, and run the bounded queries against that
database. Production remains a separately authorized operation. There is no
historical backfill and no inferred relationship under this contract.

## Claude Auto-Review Permission-Check Backfill

Historical Claude Code Bash/tool permission-classifier rows may have been
stored under raw Anthropic model ids (`claude-opus-4-7`, `claude-opus-4-7[1m]`)
instead of the logical reporting alias `claude-auto-review`.

Use:

```bash
# Dry-run preview (default; no writes)
./.venv/bin/python scripts/backfill_claude_auto_review_session_history.py \
  [--since <iso>] [--session-limit N]

# Apply updates in UPDATE batches
./.venv/bin/python scripts/backfill_claude_auto_review_session_history.py \
  --apply [--since <iso>] [--session-limit N] [--apply-batch-size N]
```

Operator contract:

- `--session-limit` (legacy alias `--limit`) caps distinct affected
  `session_id` values, not returned row count. For each selected session the
  script loads every `session_history` row in a widened window
  (`created_at >= since - 30 minutes`) so non-permission rows can supply
  project identity.
- Permission-check rows inherit `repository` / `tenant_id` from the
  **nearest-in-time** non-permission row in the same `session_id` (not a single
  last-write-wins identity for the whole session). Equidistant before/after
  candidates prefer the earlier (at-or-before) row.
- Project identity for non-permission source rows uses one ordered cascade
  local to this script: `row.repository` → `claude-project:` tag →
  `metadata.aawm_claude_project` → `metadata.repository` → `row.tenant_id` →
  `metadata.tenant_id`. First-match selection is delegated to
  `litellm.integrations.aawm_session_history.identity_selection.select_first_identity`
  so sibling repair/backfill scripts share the same ordered-selection contract
  without forcing a single field-policy cascade.
- `--apply` issues chunked `UPDATE` batches (`--apply-batch-size`, default
  200) so large session windows do not rely on one unbatched `executemany`
  under the 30s command timeout.
- Omit `--apply` for dry-run JSON stats (`selected_rows`, `repaired_rows`,
  `session_limit`, `apply_batch_size`, identity counts). Prefer dry-run proof
  before any live apply.

## Local CLI Transcript Backfill

`scripts/backfill_local_cli_session_history.py` imports historical Claude,
Codex, Gemini, and Grok CLI transcripts into `public.session_history` and
`session_history_tool_activity`.

Operator contract:

- Default mode is dry-run (scan + summary only). Pass `--apply` only after
  reviewing the candidate summary.
- Day-skip is scoped to `(client_name, metadata.source_import)` for this
  importer (`local_cli_history_2026_05_19`), not to global calendar days across
  all providers. Live proxy rows for another client therefore do not block a
  local CLI client for the same day.
- Apply flushes are bounded by `--batch-size` (default 1000) and also commit at
  `(client_name, day)` boundaries so a crash mid-run does not leave many days
  half-written in one uncommitted multi-day batch.
- A partial-day crash still leaves that day present in the skip set. Re-run with
  `--rescan-existing-days` (optionally plus `--from-date` / `--to-date`) after a
  mid-day interruption or parser fix. Apply uses `ON CONFLICT (litellm_call_id)
  DO UPDATE` merge semantics so rescan repairs incomplete rows instead of
  freezing first-insert values.
- Persisted metadata stores `source_path_hash` / `source_path_basename` only
  (not absolute home paths). Tool arguments are redacted/truncated.
- Grok `chat_history.jsonl` lines usually lack per-message wall-clock times;
  rows use a session-summary anchor plus line offset and set
  `metadata.timestamp_precision=approximate_session_day`. Dry-run output reports
  `approximate_timestamp_records` and redacted samples include
  `timestamp_precision` / `timestamp_source` so operators do not treat those day
  buckets as exact wall-clock times.
- `--apply` and the existing-day probe refuse to connect without explicit DB
  config (`AAWM_DIRECT_DATABASE_URL` or `--pg-dsn` / `AAWM_DB_*` / `--pg-*`) and
  refuse to continue unless `current_database()` equals `--target-db-name`
  (default `aawm_tristore`).

```bash
# Dry-run against local CLI state under $HOME
./.venv/bin/python scripts/backfill_local_cli_session_history.py \
  --clients claude,codex,gemini,grok

# Apply for one client after reviewing dry-run output
./.venv/bin/python scripts/backfill_local_cli_session_history.py \
  --clients codex \
  --target-db-name aawm_tristore \
  --batch-size 1000 \
  --apply

# Complete a partial day / re-merge after a parser fix
./.venv/bin/python scripts/backfill_local_cli_session_history.py \
  --clients codex \
  --from-date 2026-03-01 \
  --to-date 2026-03-01 \
  --rescan-existing-days \
  --target-db-name aawm_tristore \
  --apply
```

## Reference Pricing Cost Semantics

AAWM reference pricing is a metadata-only estimate, never an invoice. The
generic resolver performs an exact provider-route catalog lookup under
`provider_specific_entry.<provider>.aawm_reference_pricing`; it does not
search another provider's key or infer an alias relationship. A
`rates_from_model` pointer is accepted only when
`equivalence_status=exact`.

The contract records `schema_version=1`, `status`, `kind`, `billing_mode`,
`actual_invoice_cost_known=false`, `currency=USD`, the actual route key in
`reference_cost_model`, basis provider/model, cache mode, rate schedule,
equivalence evidence, source kind/label/URLs/version/verification date, and an
explicit unpriced reason when applicable. Priced entries also persist
uncached-input, cached-input, output, and total reference components.

Reference totals never populate LiteLLM `response_cost` or session-history
`response_cost_usd`. A provider-reported cost wins; otherwise the actual route
tariff remains the only standard cost input, including an explicit zero tariff.
Unknown cache token counts and unsupported or non-exact equivalence fail closed
to `status=unpriced`.

For a recognized OpenAI Responses model whose exact catalog entry marks
reference pricing `unpriced`, streaming usage and tool logging still complete.
The logging call omits a computed `response_cost` and retains the unpriced
reason and provenance. An unavailable tariff is not a published zero price.

Z.AI Coding Plan GLM 5.3 uses standard Model API references of
`$1.40/$0.26/$4.40` per million input, cache-read and output tokens. GLM 5.3
Flash uses `$0.15/$0.03/$0.50` in the same order. Coding Plan charges
subscription credits, so session history leaves `response_cost_usd` empty.
Its off-peak credit multiplier and the Model API's
temporary cached-input storage offer are separate from token reference cost.

### Direct Cohere provenance

The AAWM direct Codex Cohere alias route is separate from OpenRouter traffic,
even when an OpenRouter model label contains `cohere`. Proven selection/attempt
metadata retains the exact selected model and alias together with
`provider=cohere`, `lane=cohere_native`, and the
`codex_cohere_chat_completions_adapter` route. The route-rollup endpoint label
may identify the default endpoint `https://api.cohere.com/v2/chat`; the effective
endpoint may be validated as native Chat V2 on `api.cohere.com` or
`api.cohere.ai`. The OpenRouter fallback is
`openrouter/cohere/north-mini-code:free` and remains distinct from the direct
route.

The Cohere Responses adapter gives namespaced functions distinct,
provider-valid wire names. Definitions and continuation calls use the same
wire identity and retain call IDs. Restoration recovers the original basename
and namespace for schema lookup, preserving separately declared bare functions.
Direct Chat namespace children retain bare wire names and reject collisions.
Legacy bare-name calls regain a namespace only when no bare function is
declared and the namespace is unambiguous. Duplicate wire identities and
namespace-specific named tool choices that Cohere cannot represent are
rejected before egress.

The direct route uses the canonical runtime credential `COHERE_API_KEY`; the
Compose-only development compatibility source is `COHERE_KEY`. Credential
values, tokens, and key material must never be persisted in session history,
metadata, traces, logs, or documentation.

Accepted direct Cohere terminal HTTP 200 `/v2/chat` calls are counted exactly
once by stable `litellm_call_id`. The immutable event ledger is
`public.locally_counted_accepted_calls`; snapshots still go to
`public.rate_limit_observations` as `source=locally_counted`, not
provider-reported values. Monthly usage is shared per credential with limit
`1000`, and numeric `quota_used` is counted from `accepted_at` in that ledger.
RPM usage is exact-model and compared with model metadata; unknown or missing
RPM metadata or numeric usage remains unknown and does not block. Stale or
reset observations are ignored.

This applies only to `provider=cohere`, `lane=cohere_native`,
`credential_scope=cohere_trial_default`, and the direct Codex Cohere route.
OpenRouter free daily remains on the `session_history` meter until a later
cutover; do not dual-write those calls into the ledger yet. OpenCode Zen and
NVIDIA NIM have no local numeric policy in this commit. Anthropic adapter
integration and Anthropic testing or acceptance are outside Cohere work.
Migration, deployment, and authenticated acceptance have not been performed
and remain separately authorized.

The 2026-11-04 catalog includes undiscounted Alibaba Cloud Model Studio direct
list rates as references. Qwen 3.8 Max uses
`$2/$0.25/$0.17/$2.50/$6` per million input, implicit-cache-read,
explicit-cache-read, explicit-cache-write, and output tokens. Qwen 3.7 Max
uses `$2.50/$0.25/$0.25/$3.125/$7.50`, and Qwen 3.8 Flash uses
`$0.15/$0.016/$0.016/$0.20/$0.47`. The retained Qwen 3.6 Flash schedule uses
`$0.25/$0.025/$0.025/$0.3125/$1.50` through 256K whole-request input tokens
and `$1/$0.10/$0.10/$1.25/$4` through 1M; output tokens do not select its tier.
DeepSeek V4.1 Flash and `deepseek-v4.1-flash-1214` use
`$0.30/$0.006/$1.20`. The 2026-12-16 context-cache page sets that fixed
standard cached-input price for both IDs in all regions. GLM 5.2 and 5.3 use
`$1.40/$0.28/$4.40`, and DeepSeek V4 Pro uses `$2.40/$0.20/$4.80`, each in
input, implicit-cache-read, and output order. The dated
`deepseek-v4-pro-0813` tariff is not assigned to the current alias. These
direct list rates are distinct from Token Plan subscription economics and do
not claim subscription invoice cost. Off-peak PAYG and promotional discounts
are excluded; missing cache-kind attribution remains unpriced when implicit and
explicit cache rates differ. OpenRouter North uses the NanoGPT and Routeway
hosted-model catalog consensus for
`openrouter/cohere/north-mini-code:free`, not direct Cohere pricing. Owl Alpha,
Big Pickle, and OpenCode's free DeepSeek route remain explicitly unpriced
because their required equivalence evidence is absent. Alibaba subscription
routes retain unknown invoice cost even when a direct list-rate reference is
available.

Qwen 4 Max uses its Singapore production PAYG baseline of
`$1.50/$0.075/$1.875/$3/$4.50` per million input, cache-hit, 5-minute
cache-creation, 1-hour cache-creation, and output tokens for Qwen4-Max-Preview
reference pricing. It does not establish model or provider-host equivalence and
does not claim Token Plan invoice cost. The 1-hour creation rate is retained as
reference metadata; the shared reference-cost contract prices only the 5-minute
creation rate.

The stable Alibaba Flash route is `deepseek-v4.1-flash`.
`deepseek-v4.1-flash-1214` is a separate direct model with the same standard
reference tariff. `deepseek-v4.1-flash-1017` is not qualified or configured.
It remains absent from the provider metadata and catalog.

Managed Kimi Code uses the same non-invoice semantics. Callback observers may
persist its provenance metadata, but they do not turn its reference total into
a standard response cost or callback generation cost.

Authenticated managed discovery and stock alpha streaming, tool and
continuation acceptance qualify `kimi_code/k3.1-pro`. The `provider-kimi_code`
and `sota-moonshot` aliases select it with max reasoning effort. Native API
rates supply a non-exact comparison reference; subscription invoice cost stays
unknown. Missing cache-token counts remain explicitly unpriced.

## Rate Limit And Billing Observations

`public.rate_limit_observations` stores provider quota, rate-limit, and billing
snapshots discovered during normal request logging and quota probes. The
snapshot attribution fields include `provider`, `client`, `account_hash`, `model`,
`quota_key`, `quota_period`, `quota_type`, and `source`. The latest-observation
identity used for predecessor lookup and deduplication is
`(quota_key, provider, client, account_hash, source)`; `model` does not split
that quota stream. The migration's index represents nullable identity values as
`n:` for NULL and `v:<value>` for non-NULL values.

Locally counted accepted calls are an event ledger, not a snapshot table.
`public.locally_counted_accepted_calls` stores one immutable row per
`(provider, credential_scope, litellm_call_id)` with `accepted_at`; window
counts are derived from that timestamp (UTC calendar month, UTC calendar day,
or a rolling second window). Display snapshots still land in
`rate_limit_observations` with `source=locally_counted`. OpenRouter free daily
shared-pool usage continues to be reconstructed by counting `session_history`
until a later cutover. OpenCode Zen and NVIDIA NIM helpers exist for a later
commit, but this commit does not invent numeric limits or success-path inserts
for those providers.

The normalized progress fields are:

- `expected_reset_at`: the provider reset or billing-period boundary when one
  is known.
- `remaining_pct`: bounded 0-100 remaining percentage used by dashboards and
  interval materializations.
- `quota_limit`, `quota_used`, and `quota_remaining`: provider-reported absolute
  amounts when the unit is known from `quota_type` or the provider payload.
- `billing_period_start_at` and `billing_period_end_at`: explicit billing-period
  boundaries when a provider reports them separately from short-window reset
  headers.

Provider-specific fields that do not fit a stable column live in
`raw_provider_fields` as sanitized JSONB. `evidence` records the bounded
signals, source fields, and interpretation notes that explain how the snapshot
was classified. These JSONB fields must not contain credentials, account ids,
authorization headers, prompt bodies, response text, or raw tool arguments.

### Latest-observation identity index

D1-678 requires an operator-applied migration because request-time schema DDL
is disabled. Apply it only to exact database `aawm_tristore`:

```bash
psql --set=ON_ERROR_STOP=1 \
  --set=expected_database=aawm_tristore \
  --dbname=aawm_tristore \
  --file=scripts/apply_rate_limit_observation_identity_index_2026_09_02.sql
```

The command is an operator-only apply step and is not run by request-time
schema readiness or by this source-validation patch. Live catalog and
`EXPLAIN` evidence remain separate post-apply acceptance gates.

The script takes a session advisory lock, keeps the existing canonical index
available while it builds a separately named replacement with `CREATE INDEX
CONCURRENTLY`, verifies the replacement is valid and has the exact nullable-safe
identity/order, then drops the old index concurrently and renames the
replacement. It performs no row update, delete, backfill, or table rewrite.

An interrupted concurrent build can leave an invalid replacement index; rerun
the same command to drop that invalid replacement concurrently and rebuild it.
An interruption after the replacement validates or after the old index is
dropped leaves the valid replacement usable; rerun reuses it and completes the
rename. A completed prior run is a no-op.

Verify the exact database, validity flags, and definition:

```sql
SELECT current_database();

SELECT index_rel.relname AS index_name,
       ix.indisvalid,
       ix.indisready,
       ix.indislive,
       pg_get_indexdef(index_rel.oid) AS index_definition
FROM pg_catalog.pg_index AS ix
JOIN pg_catalog.pg_class AS index_rel
    ON index_rel.oid = ix.indexrelid
JOIN pg_catalog.pg_class AS table_rel
    ON table_rel.oid = ix.indrelid
JOIN pg_catalog.pg_namespace AS table_ns
    ON table_ns.oid = table_rel.relnamespace
WHERE table_ns.nspname = 'public'
  AND table_rel.relname = 'rate_limit_observations'
  AND index_rel.relname = 'rate_limit_observations_identity_latest_idx';
```

Rollback uses the same coexistence order: build the previous definition under
a temporary name, verify it, then remove the D1-678 index and promote the
rollback index. Run only after confirming `current_database()` is
`aawm_tristore` and `to_regclass('public.rate_limit_observations')` resolves
the expected table:

```sql
CREATE INDEX CONCURRENTLY rate_limit_observations_identity_latest_rollback_idx
    ON public.rate_limit_observations (
        provider,
        client,
        account_hash,
        quota_key,
        source,
        model,
        observed_at DESC
    );

SELECT ix.indisvalid,
       ix.indisready,
       ix.indislive,
       pg_get_indexdef(index_rel.oid) AS index_definition
FROM pg_catalog.pg_index AS ix
JOIN pg_catalog.pg_class AS index_rel
    ON index_rel.oid = ix.indexrelid
WHERE index_rel.oid =
    'public.rate_limit_observations_identity_latest_rollback_idx'::regclass;

DROP INDEX CONCURRENTLY
    IF EXISTS public.rate_limit_observations_identity_latest_idx;

ALTER INDEX public.rate_limit_observations_identity_latest_rollback_idx
    RENAME TO rate_limit_observations_identity_latest_idx;
```

### Rate-limit observation retention (D1-679)

`public.rate_limit_observation_older` is the migration-owned archive for
rate-limit observations that are no longer needed by the operational hot table.
It preserves every column from `public.rate_limit_observations`, including the
original source `id`; the archive does not allocate replacement observation
identities. The archive has only an identity/latest index and an
`observed_at`/`id` age index.

The prepared daily PostgreSQL function selects at most 1,000 source rows whose
age is strictly older than `NOW() - INTERVAL '45 days'`, ordered by
`observed_at` and `id`. The migration adds
`public.rate_limit_observations(observed_at ASC, id ASC)` as
`rate_limit_observations_retention_observed_at_id_idx` so that predicate and
ordering have a bounded hot-table index path. It takes the shared transaction
advisory lock `aawm.rate_limit_observation_retention`, inserts each exact source
row into the archive idempotently, and deletes a source row only when the
archive insert or an exact existing archive row is confirmed by the same
transaction. A failed insert or an archive identity/content mismatch leaves
the source row in place for retry.

The separate weekly PostgreSQL function selects at most 5,000 archive rows whose
`observed_at` is strictly older than `NOW() - INTERVAL '6 months'` under the
same advisory lock. It deletes only from
`public.rate_limit_observation_older`; it never deletes from
`public.rate_limit_observations`. The bounded functions may require multiple
successful runs to drain a backlog. The hot table remains the operational
latest-state surface, and D1-678 remains the owner of its latest lookup,
index, and duplicate-write semantics. This change does not modify current
previous-observation readers or add a combined reader. A report that requires
more than 45 days must deliberately query the archive or an explicitly
supported combined surface.

The job definitions use low-traffic UTC schedules and explicit database/role
targeting:

- Daily archive: `17 3 * * *` UTC,
  `SELECT public.aawm_archive_rate_limit_observations_daily(1000);`
- Weekly archive expiry: `29 4 * * 0` UTC,
  `SELECT public.aawm_expire_rate_limit_observation_archive_weekly(5000);`

The migration owns the archive table and both `SECURITY DEFINER` functions
through the supplied `owner_role`. The supplied `job_role` receives only
`EXECUTE` on those functions. `owner_role` must already have the source-table
`SELECT` and `DELETE` authority needed by the `SECURITY DEFINER` function; the
migration makes it archive-table owner. The job installer must run from the
configured pg_cron control database and uses `cron.schedule_in_database` with
`target_database=aawm_tristore` and the same `job_role`. The pg_cron extension
must already be installed through the authorized database path, and
`cron.timezone` must already be `UTC` or `GMT`; these SQL files do not install the
extension or alter server configuration.

The definitions are prepared but unapplied. The separate migration and job
installation commands are:

```bash
psql --set=ON_ERROR_STOP=1 \
  --set=expected_database=aawm_tristore \
  --set=owner_role=<retention-owner-role> \
  --set=job_role=<retention-job-role> \
  --dbname=aawm_tristore \
  --file=scripts/apply_rate_limit_observation_retention_2026_09_02.sql

psql --set=ON_ERROR_STOP=1 \
  --set=cron_database=<configured-cron-database> \
  --set=target_database=aawm_tristore \
  --set=job_role=<retention-job-role> \
  --dbname=<configured-cron-database> \
  --file=scripts/install_rate_limit_observation_retention_jobs_2026_09_02.sql
```

In the migration, `CREATE INDEX CONCURRENTLY` runs outside the migration
transaction after the database, role, and source-table guards. The index build
is idempotent, but it may remain if the later transactional DDL fails. A failed
concurrent build can leave an invalid index, so inspect its `pg_index.indisvalid`
state before retrying the migration.

Apply requires separate authorization and job installation must be ordered
after the archive schema/function migration. Before installation, record the
read-only `aawm_tristore` row counts and estimated bytes for both age cutoffs.
Afterward, monitor `cron.job` and `cron.job_run_details`, and reconcile source,
archive, moved, and expired counts with duplicate `id` checks. Rollback first
unschedules the two named jobs, then may revoke or drop the functions after both
jobs stop. The hot-table index rollback also runs outside a transaction:
`DROP INDEX CONCURRENTLY IF EXISTS public.rate_limit_observations_retention_observed_at_id_idx`.
Archive data is retained. Dropping the archive table is destructive and is
never an automatic rollback step.

Grok no-format `/v1/billing` monthly counter payloads (`monthlyLimit`,
`used`) populate `quota_limit`, `quota_used`, `quota_remaining`, billing-period
columns, and quota key `xai_grok_build_monthly_requests:requests` with
`quota_period=monthly`. They are separate from weekly credit telemetry.

Grok `/v1/billing?format=credits` weekly payloads use quota key
`xai_grok_build_weekly_credits:credits` with `quota_period=weekly` when
`currentPeriod.type` is `USAGE_PERIOD_TYPE_WEEKLY`. `creditUsagePercent` is used
percent; `remaining_pct` stores remaining percent. Fresh weekly periods without
`creditUsagePercent` persist `remaining_pct=100` and `used_percentage=0` with
explicit fresh-period evidence, not null/unknown. xAI OAuth rate-limit headers populate absolute request/token
amounts and carry billing period ends when the provider config or managed
subscription context exposes one.

### Historical rate-limit backfill

`scripts/backfill_rate_limit_observations.py` replays structured Langfuse
ClickHouse (or MinIO event-blob) generation metadata through the same runtime
quota extractors used by the AAWM callback and writes into
`public.rate_limit_observations`. Free-form prose keyword matches are candidates
only; they do not become rows unless a known provider payload parses.

Operator contract:

```bash
# Dry-run (default; no writes)
./.venv/bin/python scripts/backfill_rate_limit_observations.py \
  --source-mode clickhouse \
  --from-start-time 2026-05-05T00:00:00Z \
  --to-start-time 2026-05-14T00:00:00Z

# Apply after dry-run proof (refuses non-aawm_tristore unless overridden)
./.venv/bin/python scripts/backfill_rate_limit_observations.py \
  --source-mode clickhouse \
  --from-start-time 2026-05-05T00:00:00Z \
  --to-start-time 2026-05-14T00:00:00Z \
  --require-target-database aawm_tristore \
  --apply
```

- Default is dry-run. Prefer dry-run counts before any `--apply` run.
- `--skip-existing` is on by default (`--no-skip-existing` disables it). Skip
  identity is a shared 13-field signature used by both in-batch dedup and the
  DB pre-filter: `source`, `provider`, `model`, `quota_key`, `observed_at`,
  `provider_resets_at`/`expected_reset_at`, `remaining_pct`, `quota_limit`,
  `quota_used`, `quota_remaining`, `billing_period_start_at`,
  `billing_period_end_at`, and `trace_id`. Timestamps are compared at
  millisecond UTC precision (naive DB stamps treated as UTC); numeric fields
  are float-normalized so int/Decimal/float compare equal.
- Apply paths open one target asyncpg connection, run the schema readiness
  check once, and reuse that connection for every skip-existing batch instead
  of reconnecting per `--batch-size` page.
- `--require-target-database` defaults to `aawm_tristore` and refuses apply when
  `current_database()` does not match.
- CLI and ClickHouse cursor timestamps accept space-separated or `T`-separated
  ISO values (and `Z`); unparseable cursor stamps become `None` rather than
  crashing the batch loop.

## Provider Credit Observations


Anthropic Fable weekly overage-included headers (`anthropic-ratelimit-unified-7d_oi-*`)
persist as quota key `anthropic_unified_7d_oi:7d_oi` with `quota_period=seven_day`
and `window_minutes=10080`. This is distinct from the baseline `anthropic_unified_7d:7d`
bucket and from the retired `anthropic_unified_7d_sonnet:7d_sonnet` series. Prompt-side
token cache breakdowns remain sub-buckets of input tokens, not additional quota keys.

`public.provider_credit_observations` stores provider banked reset-credit
snapshots from scheduled sidecar polls (for example Codex usage-limit reset
credits polled from `/backend-api/wham/rate-limit-reset-credits`). Canonical
grouping fields are `environment`, `provider`, `account_hash`, `credit_family`,
`credit_identity`, `credit_type`, and `source`. There are no `client` or
`client_version` columns.

Normalized fields:

- `credit_identity`: stable per-credit key (provider id or derived hash).
- `available_count`: per-row availability (`1` or `0` for detail rows; aggregate
  semantics only when legacy aggregate payloads are parsed).
- `granted_at` / `expires_at`: credit grant and expiry from the detail payload;
  not the same as `/wham/usage` rate-limit window resets.
- `status`: `available`, `used`, or `expired` (including lifecycle inference when
  credits disappear or pass expiry).
- `redeem_started_at` / `redeemed_at`: provider redemption timestamps when present.
- `operator_annotation` / `source_url`: operator context for known promotions or
  backfill rows (no secrets or raw account ids).
- `raw_provider_fields` and `evidence`: sanitized JSONB interpretation notes.

`public.provider_credit_current` exposes the latest row per
`(environment, provider, account_hash, credit_family, credit_identity, source)`
for dashboards and investigations. These observations are distinct from
`public.rate_limit_observations`, which capture quota windows and billing
snapshots from request traffic.


## Provider Error Observations From Docker Logs

`public.provider_error_observations` is normally written by the live session-history
callback. For restart windows where that path cannot yet persist normalized provider
failures, `scripts/backfill_provider_error_observations_from_docker_logs.py` reads
Docker's current json-file log stream (`docker logs --timestamps`, or a retained
`--raw-log-file`) and inserts the same observation shape.

Operator contract:

```bash
# Dry-run preview (default; no writes)
./.venv/bin/python scripts/backfill_provider_error_observations_from_docker_logs.py \
  --container litellm-dev --environment dev \
  [--since <docker-since>] [--until <docker-until>] [--limit N]

# Apply inserts after dry-run proof
./.venv/bin/python scripts/backfill_provider_error_observations_from_docker_logs.py \
  --container litellm-dev --environment dev --apply \
  [--since <docker-since>] [--until <docker-until>] [--limit N] [--dsn <dsn>]
```

- Dedup key `metadata.log_signature` is `sha256(container, docker_timestamp, content)`
  only. Stream-relative line indexes are stored as `docker_line_index` for
  diagnostics but are **not** part of the signature, so reruns with different
  `--since`/`--until` windows do not create duplicates for the same log line.
- Exception matching requires a LiteLLM/proxy logger-style prefix
  (`pass_through_endpoint():`, `litellm...():`, `router.Router::...():`, or
  `LiteLLM.Exception`) and a 4xx/5xx status. Bare substrings such as model/tool
  stdout that happen to contain `Exception occured - 500:` are ignored.
- Access-log matching is line-anchored (`^\s*INFO: ...`) so mid-line echoed
  request/response bodies that merely look like uvicorn access lines are not
  treated as real proxy HTTP status observations.
- Parsing retains only exception lines, 4xx/5xx access lines, and nearby-context
  marker lines. Correlation uses per-second time buckets rather than rescanning
  the full retained stream for every error.
- `--limit` bounds sample runs during parse and correlation (stop after N trusted
  exception events / candidate observations), not only at insert/print time.
  Prefer a tight `--since`/`--until` window for full incident recovery; use
  `--limit` for previews.
- Omit `--apply` for dry-run counts and samples. Prefer dry-run proof before any
  live insert. Rows are source-tagged `metadata.source=docker_log_backfill`.

## Session History Outage Spool

`session_history` rows are normally written directly to
`aawm_tristore.public.session_history`. If a batch flush keeps failing after the
configured retry budget, LiteLLM writes the exact batch payload to a local JSONL
spool for later replay instead of logging full tracebacks indefinitely.

The default spool directory is `/mnt/e/litellm/session_history`; override it with
`AAWM_SESSION_HISTORY_SPOOL_DIR` when a deployment needs a different local
volume. In dev compose, mount the host durable fallback path and set
`AAWM_SESSION_HISTORY_SPOOL_DIR=/mnt/e/litellm/session_history` explicitly so
outage replay survives container restarts. Production deployments must make the
same path host-backed in their owning compose/infrastructure repo; otherwise the
fallback file is only container-local and can be lost on recreate. Failed
flushes retry every `AAWM_SESSION_HISTORY_FAILED_FLUSH_RETRY_SECONDS` seconds,
and `AAWM_SESSION_HISTORY_FAILED_FLUSH_MAX_RETRIES` controls how many retry
attempts happen before the batch is atomically written to the spool.
Retryable asyncpg connection interruptions, such as `ConnectionDoesNotExistError`
or "connection was closed in the middle of operation" during pool acquire/init,
are treated as degraded persistence telemetry while the retry budget is still
active. LiteLLM drops the cached session-history pool before retrying those
failures, writes a temporary retry write-ahead spool file before the inline
retry, and marks the writer as `db_degraded_spooling` for a short bounded
window. While that degraded window is active, newly accepted records bypass the
normal in-memory-only enqueue path and are durably spooled for replay; the
enqueue path also drains a small batch of already queued records into the same
spool artifact when possible. This reduces the restart-loss window and avoids
creating one tiny overflow file per record during bursts. The degraded window
clears after a successful retry. If retries are exhausted, the write-ahead spool
file remains in place for replay. Recovered retryable disconnects should produce
warning/recovery telemetry with `retry_count`, `db_pool_reset`, `spooled`,
`spool_pending`, `spool_bytes`, `flush_recovered`, and a bounded failure
fingerprint rather than an active `*-error.jsonl` intake record.
`AAWM_SESSION_HISTORY_DEGRADED_SPOOL_SECONDS` controls the degraded enqueue
spooling window and defaults to 30 seconds.

### Flush retry telemetry semantics

Operators should treat session-history persistence logs as a small state machine,
not as implicit data-loss signals.

- **Transient retry (in budget):** Retryable failures such as asyncpg
  `TimeoutError`, connection drops, or pool acquire timeouts emit **WARNING**
  (not ERROR) with `degraded_telemetry=true`, `at_risk_of_loss=false`, and
  `retry_count` / `retry_budget_remaining` when the outer retry loop is active.
  Records are not considered lost while retries continue or a retry write-ahead
  spool exists.
- **Write-ahead protection:** Before an inline retry, LiteLLM may create a
  temporary retry write-ahead spool file. Logs include
  `retry_write_ahead_spooled=true` and `retry_write_ahead_spool_path_present=true`
  when that artifact exists. While protected, exhaustion logs state that the
  batch remains on disk for replay (`spooled=true`, `at_risk_of_loss=false`).
- **Recovery:** Successful flush after retry logs `flush_recovered=true` with
  `degraded_telemetry=false`, `spooled=false`, and optional
  `retry_spool_removed=true` when the write-ahead file is deleted.
- **Durable spool replay:** After retry budget exhaustion, batches move to the
  durable JSONL spool directory for the in-process drainer (`spool_replay_*`
  telemetry). That is replay protection, not loss. If a spool artifact
  disappears between listing and load because another recovery path already
  removed it, the drainer skips that stale path instead of quarantining it as a
  bad record.
- **True at-risk / error cases:** ERROR or `exception` logs with
  `at_risk_of_loss=true` indicate spool creation failed, deferred flush from a
  running loop could not spool, or retry exhaustion could not write any
  protection artifact. Non-retryable flush failures still use `exception` on
  the first failure in a window.

If the synchronous flush helper is invoked from an already running event loop,
LiteLLM does not attempt to nest `run_until_complete`. It durably spools the
batch for replay, emits degraded telemetry with `spooled=true`, and leaves the
in-process drainer to recover the rows. Legacy or partially queued records may
also lack `provider_response_id`; payload construction keeps that column null
rather than failing the whole batch, while preserving any explicit provider
response id already present on the record or metadata.

Each `.jsonl` artifact contains one JSON object per line. The first line is a
metadata/header record with `type=metadata`, `format_version`, `spooled_at`,
`reason`, `retry_count`, and `record_count`. Each following line is a
`type=record` object containing one sanitized `session_history` record. Legacy
`.json` spool files from earlier releases are still loaded and drained when
present. Spool filenames include a UTC timestamp and a trace/session/call
identifier so operators can find the affected dataset without printing prompt,
tool, or metadata payloads into logs. Writes use a same-directory temporary file
followed by replacement, so completed `.jsonl` files are replayable and partial
writes do not look like ready datasets.

The in-process drainer checks for existing spool files when the callback starts
and after successful writes, so records left behind by a prior outage can replay
without waiting for a new failed batch. If the spool directory exists but
cannot be listed temporarily, startup and replay summaries report
`spool_pending=unknown` instead of `spool_pending=0`; future drainer triggers
retry the listing rather than treating the backlog as empty. Missing directories
still report `spool_pending=0`. Spool-write warnings include
`spool_write_succeeded=true`, the artifact path, record count, byte count, queue
depth, pending-file count, and oldest pending age when available. Queue-full
warnings include a terminal `queue_disposition` such as `queued_after_wait`,
`overflow_flush_started`, `spool_write_started`, `db_degraded_spooling`, or
`spool_write_failed`. Replay logs include `spool_replay_started`,
`spool_replay_recovered`, `spool_replay_failed`, attempted-file count,
removed-file count, replay duration, and the remaining spool summary so
operators do not need to infer whether `/mnt/e/litellm/session_history` was
actually used. If replay fails, the drainer stays active and retries the spool
batch with bounded backoff before leaving the files in place for a future
trigger. `AAWM_SESSION_HISTORY_SPOOL_REPLAY_BACKOFF_SECONDS` accepts a
comma-separated retry schedule and defaults to `5,15,30,60,120`. Replay is
at-least-once. The database insert path remains idempotent, so recovery tools
and the in-process drainer should assume duplicates are possible after a crash
or partial outage. The spool contains local sensitive session metadata and must
stay out of git, shared logs, and external artifacts unless it has been reviewed
and sanitized.

## Durable Alias Routing State (D1-323)

AAWM auto-agent alias selectors keep two kinds of process-local routing state:

- session affinity: pins a calling session to a selected provider/model/route family
- candidate cooldown: blocks retryable exhausted candidates for a bounded TTL

LiteLLM now mirrors that state into the proxy Redis-backed `DualCache` so
affinity and cooldown survive process restarts and can be shared across LiteLLM
workers that use the same routing namespace. When Redis is not configured or is
unavailable, selectors keep the existing process-local fallback and expose that
state source in metadata rather than labeling it durable.

Operational notes:

- Namespace env: `AAWM_ALIAS_ROUTING_STATE_NAMESPACE`.
  When it is omitted, `LITELLM_LANGFUSE_TRACE_ENVIRONMENT` (falling back to
  `LITELLM_AAWM_ERROR_LOG_ENV`) maps `dev` / `development` to
  `aawm-routing-dev-v1` and `prod` / `production` to
  `aawm-routing-prod-v1`. Any other or empty environment uses the manager
  namespace `default`. Use one explicit shared namespace only for intentionally
  shared routing planes.
- Redis timeout, reconnect, and write-retry behavior is controlled by the
  dedicated alias-routing Redis manager (`litellm/proxy/aawm_alias_routing_redis.py`):
  - `AAWM_ALIAS_ROUTING_REDIS_TIMEOUT_SECONDS` (`float`, default `10`, clamped
    to `1.0`–`60.0`): passed to the alias-routing Redis client
    `socket_timeout` and shared by both URL and host-based Redis
    configuration. Non-finite values (`nan`, `inf`, `-inf`) fall back to the
    default `10`.
  - `AAWM_ALIAS_ROUTING_REDIS_SELF_HEAL_INTERVAL_SECONDS` (`float`, default `30`,
    clamped to `5.0`–`300.0`): after a configured Redis target is unreachable at
    startup, a single background task reattempts connectivity on this interval
    without delaying proxy readiness. Success reattaches the durable DualCache
    and stops the task; `shutdown()` cancels it. Non-finite values fall back to
    `30`.
  - `AAWM_ALIAS_ROUTING_REDIS_DURABLE_WRITE_RETRY_BACKOFF_SECONDS` (`float`,
    default `0.25`, clamped to `0.05`–`2.0`): wait time before one bounded retry
    for durable `SET` write failures when the failure is retryable. Non-finite
    values (`nan`, `inf`, `-inf`) fall back to the default `0.25`. Retry attempt
    count and retryable-error classification also live in the Redis manager so
    connection and durable-write policy stay consolidated.
- URL mode vs host-style settings:
  - When `AAWM_ALIAS_ROUTING_REDIS_URL` is set, URL mode wins. Host-style env
    vars (`HOST`, `PORT`, `PASSWORD`, `USERNAME`, `SSL`, `DB`) are ignored and
    emit a single config warning listing the ignored names so partial migrations
    do not fail opaquely later.
- Durable key shape:
  `aawm:alias-routing:{namespace}:{family}:{kind}:{sha256_hex(state_key)}` where
  `family` is `codex` or `anthropic`, and `kind` is `affinity` or `cooldown`.
  The raw client/session state key is not stored in Redis. Snapshot-resolved
  cooldown state keys use a stable identity of owning alias, provider, model,
  and resolved route/lane semantics rather than the global `config_hash`, so
  unrelated alias changes and priority/weight/schedule changes preserve a live
  cooldown while a provider/model/route semantic change rotates only that
  candidate key. `config_hash` remains affinity and snapshot/round-robin
  metadata; request-local exclusions never write durable state, and managed
  Kimi account keys remain intentionally account-global and untagged.
- Durable payloads store absolute wall-clock expiry (`expires_at_epoch` via
  `time.time()`). Process-local maps still use monotonic expiry for the fast path.
- `AAWM_ALIAS_ROUTING_REDIS_*` settings only control alias-routing state
  persistence. They do not enable or alter LLM response caching.
- Durable writes are bounded:
  - The alias-routing writer opts into Redis `SET` exception propagation so it
    can retry accurately; unrelated `RedisCache.async_set_cache` callers retain
    the existing default write-error suppression behavior.
  - Alias-routing durability attempts one retry max when a write fails with
    connection/timeout-class exceptions.
  - Retriable write exceptions are limited to Redis `TimeoutError`,
    Redis `ConnectionError`, and Python timeout/connection-class failures.
  - Non-retryable errors fail fast and return `False` immediately.
  - If the retry attempt also fails, the final visible durable-write result is
    `False`; it must never be treated as success.
- Max-expiry and TTL semantics are owned by
  `pass_through_endpoints/aawm_alias_routing/durable.py`:
  - Each write calculates a new absolute expiry, reads the existing durable
    payload, and preserves whichever valid `expires_at_epoch` is later.
    Non-expiry fields from the new payload still update the stored record, so a
    short transient cooldown cannot truncate a longer capacity or usage-limit
    cooldown.
  - Redis TTL is derived from the winning expiry and floored to one second.
    The max-expiry merge happens once before the retry loop; every retry uses
    the same merged payload and positive TTL.
  - Upstream-origin evidence authorization is separate from provider-derived
    duration and monotonic TTL calculation. Only real provider-attributed
    evidence may advance provider evidence; client-origin, deterministic,
    safety-policy, and cancellation failures do not. D1-663 durable last-resort
    behavior is limited to `codex_failure_evidence_alias`; Anthropic and other
    non-Codex routes remain request-local.
  - Affinity writes additionally use
    `AAWM_ALIAS_ROUTING_DURABLE_AFFINITY_KEY_LIMIT` (default `4096`) as a
    process-local cardinality gate. An over-limit affinity write is skipped
    rather than creating another Redis key.
- Redis and DualCache ownership is split:
  - `litellm/proxy/aawm_alias_routing_redis.py` owns connection setup,
    `DualCache` attachment, self-heal, readiness, and write-retry policy.
  - Durable writes issue Redis `SET` first with error propagation enabled, then
    best-effort write the same payload and TTL through DualCache for in-process
    coherency. A memory write-through failure does not turn a successful Redis
    write into a durable failure.
  - Reads use DualCache and treat missing, non-dict, or expired payloads as
    misses.
- DualCache selection is fail-closed:
  - A live dedicated alias-routing manager cache is preferred.
  - If dedicated routing Redis is configured but unavailable, selectors use
    process-local state and do not fall back to the shared
    `internal_usage_cache.dual_cache`.
  - The legacy shared DualCache path is considered only when dedicated routing
    Redis is not configured.
- `llm_passthrough_endpoints.py` owns route registration, process-local
  cooldown/affinity call sites, and thin compatibility re-exports. Durable key,
  read, write, max-expiry, and DualCache-selection behavior belongs to
  `aawm_alias_routing/durable.py`.
- Standard LiteLLM Router `failed_calls` counters remain process-local
  telemetry and are not mirrored by the durable alias-routing Redis manager.
- Read order: memory first, then durable cache hydrate; if durable cache is absent
  or unavailable, selectors keep the existing in-memory fallback without failing
  the request.
- Managed OpenAI/Codex OAuth inventory lanes treat a fresh generic
  provider-returned HTTP `401` as account rotation: routing advances to the next
  eligible OAuth account without writing a process-local memory or Redis lane
  cooldown. A continuation or account-bound `401` remains pinned to its recorded
  account and fails closed instead of rotating.
- Session-history / alias metadata may include lightweight source fields such as
  `codex_auto_agent_affinity_state_source`, `codex_auto_agent_cooldown_state_source`,
  `anthropic_auto_agent_affinity_state_source`, and
  `anthropic_auto_agent_cooldown_state_source` with values `memory`,
  `durable_cache`, `durable_quota`, or `local_fallback`. These fields do not
  store prompts, tools, credentials, or raw session payloads. `durable_quota`
  means the selector skipped a candidate because a separate quota observation,
  rather than candidate-specific cooldown state, showed the provider account or
  lane was exhausted until a known reset time.
- Readiness reporting should reflect whether routing state is coming from durable
  cache (`durable_cache`) or local fallback (`local_fallback` / in-memory), so
  operators can distinguish persistent state from process-local behavior.
- Shared PostgreSQL durable quota (`durable_quota`) remains separate and is not
  merged across routing namespaces.
- Provider-attributed fresh replay-safe transient statuses (`408`, `500`,
  `502`, `503`, `504`, and `529`) that do not
  carry explicit capacity, quota, rate-limit, or usage-limit evidence are
  treated as finite alias containment. The transient semantic-ineligibility
  marker suppresses the same narrow candidate/lane for the current progression
  and may suppress it on later fresh eligible requests during its bounded TTL,
  but it is not a durable cooldown record. Direct routes retain their direct
  behavior, while stateful continuations preserve affinity and do not migrate
  provider state between candidates. Native Grok 4.5 candidates on
  `codex_grok_native_responses_adapter` and
  `anthropic_grok_native_responses_adapter` use cooldown scope `none` for these
  bare transient classes: fresh requests exclude the failed native candidate for
  that request only, while in-flight continuations retry the **same affinity
  candidate** with a dedicated **request-scoped** total-attempt budget (default
  **8**, independent of alias candidate-pool length and preserved across outer
  candidate-selection re-entry within the same request; override
  `AAWM_NATIVE_GROK_CONTINUATION_TRANSIENT_MAX_ATTEMPTS`, clamped 6–16) and short
  exponential backoff capped near 1s between retries. These retries never switch
  provider/model, never write local or Redis candidate cooldown, and do not
  signal `redispatch_required`. Generic `candidate_unavailable` is deliberately
  excluded from this budget. Attempt metadata may include
  `native_grok_continuation_retry` with `scheduled_same_candidate_retry` or
  `same_candidate_retry_exhausted` status. Explicit capacity/rate-limit/usage-limit
  failures still use candidate cooldowns; malformed-output redispatch and
  non-native candidates are unchanged.
- Generic xAI `candidate_unavailable` failures (missing, expired, or refreshing
  credentials; broad probe unavailability) never write durable candidate
  cooldowns. Native Grok 4.5 keeps cooldown scope `none` for that class; all
  other xAI alias candidates (`oa_xai/grok-4.5`, Composer, Grok Build, managed
  OAuth lanes) use request-local exclusion only so transient credential gaps
  cannot leave multi-hour Redis keys. Explicit rate-limit, capacity, usage, and
  quota classes on xAI candidates still use durable candidate cooldowns.
- `malformed_tool_call_text` remains a hard reject with in-flight redispatch /
  failover. For native Grok 4.5 only, that class is request-local (no durable
  30-minute candidate cooldown). Composer, Grok Build, Spark, and other
  candidates keep durable candidate cooldowns for malformed tool-call text.
- For the `gpt-5.3-codex-spark` candidate only, durable capacity, rate-limit,
  usage-limit, malformed_tool_call_text, upstream-overloaded, and upstream-timeout
  cooldowns are capped at five minutes. Other candidates keep the default durable
  behavior: 3-hour caps for capacity/rate-limit/usage-limit and 30-minute
  candidate-cached malformed tool-call cooldowns (except native Grok 4.5
  malformed tool-call text, which is request-local), with request-local
  transient cooldowns remaining separate.

## Alias Routing Audit Metadata

AAWM auto-agent aliases attach bounded routing metadata to selected requests so
operators can confirm ordered failover without replaying raw transcripts.

Common keys include:

- `requested_model_alias` / `model_alias_label`: the inbound config-driven
  alias, such as `basic`, `work`, or `sota-openai`.
- `canonical_thread_id`: the durable current/child thread key.
- `parent_thread_id`: the explicit parent-thread linkage, when present.
- `aawm_alias_routing_audit_events`: ordered events for skipped, failed, and
  selected candidates.
- `codex_auto_agent_attempts` or `anthropic_auto_agent_attempts`: candidate
  attempts made by the selected alias handler.
- `codex_auto_agent_skipped_candidates` or
  `anthropic_auto_agent_skipped_candidates`: candidates skipped because of
  cooldown or stateful session-affinity cooldown.

`canonical_thread_id` and `parent_thread_id` flow through audit-only metadata,
session history, and route rollups. The child `canonical_thread_id` takes
precedence for current-thread attribution; `parent_thread_id` is retained only
as the explicit linkage. Both are bounded identifiers/classifications and do
not contain transcript, prompt, credential, or provider-payload content.

Managed Kimi Code account/auth/quota/provider-capacity failures use the shared
`kimi_code_managed_account` lane, so they suppress K3 and managed K2.7
candidates that depend on the same CLI grant. Unsupported model, effort, or
capability failures remain candidate-scoped and may continue to another
authenticated managed candidate. Declaring `sota-moonshot` or inserting a
Kimi candidate in an alias does not enable it without a configured route, the
shared credential, and accepted authenticated `/models` capability evidence.

For confirmed managed-account quota exhaustion, the untagged shared cooldown
key is `kimi_code:__managed_account__:kimi_code_managed_account`; the effective
TTL uses the provider wait/reset signal when available and remains bounded by
`LITELLM_CODEX_OAUTH_USAGE_LIMIT_COOLDOWN_MAX_SECONDS` (default `10800`
seconds). The same account gate excludes every Kimi candidate, including a
`last_resort` candidate, so fallback cannot bypass confirmed exhaustion.
Attempt and audit metadata expose only bounded failure classification, managed
scope, reset reason, status/trace identifiers, cooldown key/scope/duration,
retry-after, and state source; credentials and raw provider payloads are
excluded. `kimi_managed_account_publication` records the bounded logical
cooldown key, requested/effective TTLs, state source, and either a sanitized
durable transaction receipt or publication failure. Durable publication is
atomic; uncertain writes are accepted only after receipt and postcondition
evidence, with failure reported as failure rather than inferred success.

For retryable provider errors, the handler records a
`candidate_retryable_failure` event, cools down that candidate, and selects the
next configured usable candidate. Declared OpenRouter free daily candidates are
additionally checked
from `rate_limit_observations` through a short-timeout, short-TTL cache. When
the latest `openrouter_free_daily_requests:requests` observation reports
`remaining_pct <= 0` and a future `expected_reset_at`, those free daily
candidates are skipped before upstream attempts with
`reason=durable_quota_exhausted` and `cooldown_state_source=durable_quota`; if
the lookup fails or expires, selection fails open and preserves the declared
alias order.

The literal OpenRouter error code
`free-models-per-day-high-balance` is OpenRouter-only
`usage_limit_reached`. It applies exact candidate-scoped cooldown and failover
for that OpenRouter candidate and remains separate from direct-provider quota
state.

Expected upstream provider `429` responses that are returned directly to the
requester are still durable provider-error observations. The
`provider_error_observations` row should preserve the requested `model_group`,
`provider`, `model`, `status_code`, and `error_class=rate_limited`. For
OpenRouter provider-capacity errors, metadata also records bounded
`upstream_provider_name`, `upstream_is_byok`, `upstream_error_raw`,
`litellm_retry_count`, `litellm_max_retries`, `litellm_retries_exhausted`,
`available_model_group_fallbacks`, `no_model_group_fallbacks`, and
`provider_error_fingerprint` fields. These fields are the maintainer-facing
record for expected provider errors that should not reopen traceback-style
runtime error intake.

Session-owner HTTP 409 responses with error code
`aawm_session_owner_redispatch_required` use
`error_class=session_owner_redispatch`. This structured classification takes
precedence over timeout or other incidental message text because these failures
require a fresh dispatch and do not establish a provider failure.

Status-less HTTPX `ConnectError` observations use `error_class=network_error`.
This classification does not change timeout or unrelated adapter-error
classification.

For Grok native alias probes, the specific upstream 403
`permission-denied` response that says access to the chat endpoint is denied is
recorded as a candidate-unavailable condition, allowing the alias to progress to
the next declared model instead of surfacing repeated pass-through tracebacks.
In-flight redispatch-required 429 responses include bounded audit metadata such
as `failure_class`, `cooldown_scope`, `error_status_code`, `retry_after_seconds`,
`aawm_alias_routing_audit_events`, and the attempt/skipped-candidate summaries
so operators can correlate client-visible redispatch failures with the durable
cooldown that triggered them.

Terminal Codex and Anthropic auto-agent outcomes that never complete a normal
provider write path (all-candidates-unavailable / no-candidate, and in-flight
`redispatch_required` 429s) also emit **audit-only** persistence:

- events are enqueued with `_skip_session_history=true` so they do **not** insert
  a `session_history` row and do **not** double-write through a later success or
  normal fallback path;
- durable rows still land in `aawm_alias_routing_audit` via the existing
  best-effort audit insert;
- direct event context IDs (`session_id`, `trace_id`, `litellm_call_id`,
  `agent_id`) are attached on the event itself; when no upstream
  `litellm_call_id` is available, one request-scoped fallback ID is generated
  and reused across every terminal attempt event;
- structured agent/dispatch fields (`agent_name`, `agent_role`, `agent_profile`,
  `thread_source`, `dispatch_id`, `redispatch_ordinal`) are preferred from
  request metadata; when those are absent, the exact role-profile sentence
  `You are a '<role>' agent.` is used as a fallback for `explorer` /
  `worker` / `default`, and inferred profiles set `thread_source=subagent`;
- `actual_prior_tool_activity_summary` records a conservative count of prior
  tool calls/results already present on the request (continuation markers alone
  do not count), with separate `has_prior_file_edit_activity`,
  `prior_file_edit_tool_call_count`, and `prior_file_edit_tool_names` fields
  for recognized edit/write/`apply_patch` tools;
- terminal audit-only persistence carries the accumulated candidate/fallback
  attempt events, not only the final failed candidate;
- terminal events set `terminal_activity_status` to
  `failed_after_partial_activity` or `failed_no_activity` so parents can
  distinguish partial-edit failures from no-op capacity failures;
- `cooldown_state_source` is propagated from the selected candidate/selection
  state onto the audit event when known.

Audit-only records carry the emitting proxy's runtime identity. The builder
stamps `litellm_environment`, `litellm_version`, `litellm_fork_version`, and
`litellm_wheel_versions` from the process environment and installed runtime
before spooling. The audit insert copies those fields into each event's
`metadata` JSONB and supplies `environment` from `litellm_environment` when
the event has none. A later replay retains the original emitter's identity.
Records spooled before this change retain their existing metadata during
replay. Ordinary session-history audit records are unchanged.

These fields are observability-only. They do not change candidate order,
affinity, cooldown duration, or redispatch thresholds. For tool-bearing or stateful
`work` requests, every declared candidate route is treated as a
Claude Code tool-contract route: if the alias declares OpenAI, xAI,
native Anthropic, or another provider/model target, that target must preserve
tool calls, tool-use ids, tool arguments, tool-result replay, and ordered
failover metadata for engineering-agent traffic. A declared candidate must not
be skipped as policy-incompatible for the same request class it is meant to
serve. If a declared candidate mishandles tools, that is an adapter translation
defect to fix or evidence for removing/reclassifying the candidate; it is not a
selector-side compatibility decision.

## Anthropic Upstream Egress Boundary

The Anthropic/Claude routing boundary is determined by the selected upstream
provider and model, not by the request's wire format. An Anthropic-shaped
Claude Code request may use a supported adapter to reach a non-Anthropic model.
That adapter flow does not authorize an Anthropic/Claude model to use the same
cross-provider egress.

Any selected Anthropic/Claude model must use an Anthropic-native route and
Anthropic-native provider credential. It must never be sent through
Codex/ChatGPT OAuth, `chatgpt.com/backend-api/codex/responses`, an OpenAI/Codex
adapter, or another provider's transport. This prohibition applies to alias
candidate selection, fallbacks, retries, cooldown recovery, probes, smoke
tests, acceptance harnesses, and manual diagnostics.

If the Anthropic-native route or credential is unavailable, routing must fail
closed and retain explicit failure/audit metadata. It must not silently select
a Codex path for the Anthropic model. Cross-provider egress for a selected
Anthropic/Claude model is treated as a potential terms-of-service violation.

## Anthropic Adapter Usage Visibility

Anthropic-compatible adapter streams can expose client-visible usage estimates
for Claude Code without changing provider-truth reporting. When a non-Anthropic
Responses adapter has enough request context, the streamed `message_start`
event may include an estimated Anthropic-shaped `usage.input_tokens` value so
Claude Code can show activity before the terminal provider usage arrives.

The terminal `message_delta.usage` remains provider-reported when upstream
usage is available, and fallback usage remains marked in
`litellm_metadata.anthropic_adapter_client_visible_usage_source`. Estimated
message-start usage is marked separately with
`anthropic_adapter_message_start_usage_source=estimated` and
`anthropic_adapter_message_start_usage_estimated=true`. These client-visible
fields must not be treated as canonical provider token or cost truth for
`session_history`; canonical token and cost columns continue to come from the
normal upstream usage and cost calculation path.

## AAWM Alias Candidate Orders (D1-363)

The config-driven `sota-openai` route uses this order:

1. `gpt-6.3-astra`

The config-driven `sota-xai` route uses this order:

1. `xai/grok-4.7` via native xAI OIDC
2. `oa_xai/grok-4.7` via managed xAI OAuth Responses adapter

Cursor Agent `cursor_agent/cursor-grok-4.7-high` stays on `sota-cursor`.
The two xAI candidate lanes remain distinct. `work` and its nested `work-other`
alias reference inherit this `sota-xai` order. The managed
`sota-xai` candidate has no candidate-level reasoning override. For caller
`reasoning.effort=xhigh`, the outbound `oa_xai/grok-4.7` request keeps `xhigh`
unchanged. Session/request metadata records the requested/native effort as
`xhigh`, together with the provider-native field/provider; the route rollup is
`grok-4.7(sota-xai):xhigh`.


`sota-xai` serves Grok 4.7 through the two lanes above; its managed OAuth
lane is last after native OIDC. Historical native Grok 4.5 behavior
remains distinct: generic `aawm_codex_auto_agent_candidate_unavailable` probe
failures do not apply a durable Grok 4.5 cooldown, native Grok 4.5 uses
cooldown scope `none`, and other xAI alias candidates use request-local
exclusion only. Explicit usage, quota, rate-limit, or capacity signals still
use the normal durable candidate cooldown/fallback path. Native Grok 4.5
`malformed_tool_call_text` remains rejected and can redispatch in-flight, but
is request-local rather than a durable candidate cooldown.

The logical `sota` alias selects the producer-family `sota-*` alias from TUI
origin and defaults to `sota-openai`. `sota-alibaba` uses
`alibaba_token_plan/qwen3.8-max`, then
`alibaba_token_plan/qwen3.7-max`. Public `sota-zai` prefers Z.AI Coding
Plan `zai_coding_plan/glm-5.3` first; Alibaba Token Plan `glm-5.3` is the
last-resort leaf on the same alias.
`sota-meta` uses native Muse Code `muse-wonder-1.0-contributor`.

`basic` first references `basic-other`, then falls back to low-effort
`gpt-6-luna`. The helper includes Alibaba DeepSeek V4.1 Flash, which is
eligible during `22:00-08:00 UTC+8`.

`work` first references `work-other`, then falls back to high-effort
`gpt-6-luna`. The helper orders `sota-zai` (priority 120, excluded
Monday–Friday `14:00-18:00 UTC+8`, with Alibaba limited to
`23:00-09:00 UTC+8` by a provider schedule), `sota-deepseek`
(`22:00-08:00 UTC+8`), `sota-moonshot`, and `sota-xai`. `expert` references `expert-other` before the final
OpenAI/Codex `gpt-6.1-terra` fallback. `expert-other` admits Alibaba Qwen Max
during the same window, then uses Cursor Grok and native xAI.

`auto-review` references `auto-review-other`, then falls back to low-effort
`gpt-6-luna`. The helper uses Z.AI GLM 5.3 Flash (excluded Monday–Friday
`14:00-18:00 UTC+8`) and Alibaba DeepSeek V4.1 Flash (`22:00-08:00 UTC+8`)
at low reasoning effort.

OpenAI GPT-6.1 Sol and Terra pricing in `model_prices_and_context_window.json`
follows the official API list: Sol is $2/$0.10/$2.50/$5/$10 and Terra is
$1/$0.05/$1.25/$2.50/$5 per million input/cache-read/cache-write-30m/
cache-write-12h/output, with the published long-context tiers. The retained
`gpt-5.6-terra` row is $2/$0.20/$2.50/$5/$12 at base and
$4/$0.40/$5/$10/$18 above 272K input tokens. These are reference rates;
Batch, Flex, and subscription consumption are separate. The GPT-5.6 entries
retain the documented `none`, `low`, `medium`, `high`, `xhigh`, and `max`
reasoning capabilities. Unverified context-window and unrelated capability
metadata remain omitted.

### Codex reasoning-effort reconciliation

Native OpenAI Codex Responses requests reconcile a recognized requested
reasoning effort after the concrete model is resolved and before provider
egress. The ordered vocabulary is `none`, `minimal`, `low`, `medium`, `high`,
`xhigh`, and `max`.

- The handler only maps downward when the requested tier is above the resolved
  model's catalog-advertised ceiling. It never raises a requested effort.
- `gpt-5.3-codex-spark` advertises reasoning through `xhigh`, so an inbound
  `reasoning.effort=max` is emitted as `xhigh`.
- GPT-5.6 Sol, Terra, and Luna advertise
  `supports_max_reasoning_effort=true`, so `max` remains `max`.
- Alias requests recalculate from the original inbound body for every candidate;
  a Spark attempt may emit `xhigh` while a later Terra attempt emits the
  original `max`.
- Direct concrete-model Codex passthrough requests use the same reconciliation
  after adapter and alias resolution. Provider routes without an explicit
  compatible capability contract are unchanged.
- Unknown effort strings and models without a known ceiling are not guessed or
  rewritten. Provider-native validation remains authoritative, and
  deterministic HTTP 400 invalid-effort responses are not classified as
  retryable alias failures.

Structured metadata records `reasoning_effort_requested`,
`reasoning_effort_native_value`, `reasoning_effort_supported_ceiling`,
`reasoning_effort_resolved_model`, `reasoning_effort_resolved_provider`,
`reasoning_effort_mapping_reason`, and, for aliases,
`reasoning_effort_candidate_attempt`. Downward mappings also record
`reasoning_effort_clamped_from` and `reasoning_effort_clamp_reason`. Tags include
the emitted effort, supported ceiling, mapping, and candidate attempt where
applicable.

The user-level Codex model catalog exposes `max` for Sol, Terra, and Luna and
`ultra` only for Sol. `ultra` is a Codex product intelligence mode that combines
maximum reasoning with proactive subagent delegation; it is not sent upstream
as an OpenAI API `reasoning.effort` value.

This is default alias behavior; no staging environment variable is required for
dev or production routing.

Alias-visible metadata (for example, route audit fields and session-history
model keys) must keep the provider-prefixed names (`openrouter/...`) so
operators can distinguish the declared OpenRouter candidates. The OpenRouter
completion adapter must continue to send the provider-stripped model slug
upstream (`cohere/north-mini-code:free`, `owl-alpha`) to match OpenRouter
ingress expectations.

Historical Codex coding-alias routes used `gpt-5.5` as the OpenAI last-resort
candidate after `gpt-5.3-codex-spark`, Grok adapter lanes, and `gpt-5.6-terra`,
not plain `gpt-5.3-codex`, because ChatGPT-account Codex passthrough rejected the
plain `gpt-5.3-codex` model. When that historical last-resort candidate was selected,
LiteLLM applies medium reasoning by default if the request did not already set a
reasoning effort. Stateful continuation requests keep the established candidate
through session affinity, including last-resort `gpt-5.5`, until that candidate
itself cools down or the session is redispatched.

## Grok Native OIDC Credentials

`xai/grok-composer-2.5-fast`, `xai/grok-build`, and
`xai/grok-build-0.1` use the Grok native OIDC credential path, not the managed
`oa_xai/*` OAuth credential file. `LITELLM_XAI_GROK_AUTH_FILE` should point
directly at the Grok CLI credential, normally `/home/zepfu/.grok/auth.json`.

LiteLLM is a read-only consumer of that file. It selects a valid access token
from the configured Grok OIDC credential and fails the Grok native candidate as
`candidate_unavailable` when the file is missing, lacks an access token, or is
expired/near expiry. LiteLLM must not copy, seed, refresh, atomically replace,
or otherwise mutate the Grok CLI credential during model requests.

The provider-status sidecar is the scheduled writer. It mounts
`/home/zepfu/.grok` writable, takes a file lock, refreshes the credential on the
configured cadence, and writes the updated JSON atomically with file mode
`0600`. Scheduled endpoint probes cover Anthropic, OpenAI, OpenRouter, xAI, and
NVIDIA NIM front doors only; Google/Gemini control-plane hosts are outside
provider-status monitoring. The atomic write preserves existing file ownership/private mode unless
`AAWM_GROK_OIDC_AUTH_FILE_UID`, `AAWM_GROK_OIDC_AUTH_FILE_GID`, or
`AAWM_GROK_OIDC_AUTH_FILE_MODE` are set; group/other-readable or writable modes
are clamped back to `0600`. Dev compose sets those ownership
defaults so a prior container-owned `nobody:nogroup` credential is corrected on
the next sidecar cycle without giving LiteLLM write access. This metadata-only
repair runs every provider-status sidecar cycle when Grok OIDC refresh is
enabled; token refresh still follows the configured refresh interval. In dev
compose the sidecar runs with
`AAWM_GROK_OIDC_REFRESH_ENABLED=1`,
`AAWM_GROK_OIDC_AUTH_FILE=/home/zepfu/.grok/auth.json`, and a one-hour refresh
interval. The dev LiteLLM container mounts the same host directory read-only.

Each Grok OIDC refresh attempt writes sanitized provider-auth telemetry when
the sidecar runs with DB writes enabled. `provider_auth_observations` is the
append-only event table, and `provider_auth_current` is the latest-state view
keyed by environment, provider, auth family, credential scope, and auth-file
identity hash. Rows include refresh status, attempted/refreshed/skipped flags,
credential expiry, last successful validation time, source sidecar task, and
redacted failure class/message. They must never include access tokens, refresh
tokens, raw auth-file contents, or the raw auth-file path. Dashboard Provider
Health should use `provider_auth_current` for current expiry and stale/failed
auth display, then drill into `provider_auth_observations` for history.

Keep the Grok CLI/OIDC credential separate from the managed `oa_xai/*`
`oauth-auth.json` file. The explicit Grok billing poll should run from the same
sidecar context so quota snapshots use the credential that the sidecar keeps
fresh, not a second LiteLLM-managed copy.

## Managed xAI OAuth Credentials

Managed `oa_xai/*` routes read `LITELLM_XAI_OAUTH_AUTH_FILE`, normally
`~/.litellm/xai/oauth-auth.json` (expanded with `Path.expanduser()`). AAWM
compose commonly binds the expanded host path for that home-relative default.
LiteLLM is a read-only consumer of that file. During request handling it selects
a valid scoped credential and fails with clear sidecar-refresh wording when the
credential is missing, lacks an access token, or is expired/near expiry. LiteLLM
must not refresh or write this managed credential during model requests.

The provider-status sidecar is the scheduled managed xAI OAuth writer. It mounts
the configured managed xAI credential directory writable, locks the configured
auth file, refreshes using the managed credential's refresh token and OIDC
client id, and writes updated access token, refresh token, ID token, token type,
and expiry fields atomically. `scripts/xai_oauth_refresh.py` and the sidecar
CLI help/defaults use the portable `~/.litellm/xai/oauth-auth.json` auth path
and matching lock file, reuse the shared `credential_file_lock` helper
(module-scoped `fcntl` with flock-failure warnings, never silent), and publish
through `credential_file_write.write_and_publish_private_text` with an
exclusive same-directory `0600` temp, metadata applied before atomic replace,
failed-temp cleanup, and symlink-target refusal. Ownership/mode snapshot,
resolve, and apply use
`litellm/secret_managers/credential_file_metadata.py`; group/other-readable or
writable modes are clamped back to `0600`, and optional
`AAWM_XAI_OAUTH_AUTH_FILE_UID` / `AAWM_XAI_OAUTH_AUTH_FILE_GID` /
`AAWM_XAI_OAUTH_AUTH_FILE_MODE` overrides are honored when set. Missing or
unparseable `expires_at` fails safe toward refresh rather than treating the
record as permanently fresh. Upstream refresh error bodies have secret *values*
redacted before they enter the returned summary or sidecar telemetry. The dev
LiteLLM container mounts the same host directory read-only. In dev compose the
sidecar runs with `AAWM_XAI_OAUTH_REFRESH_ENABLED=1`,
`AAWM_XAI_OAUTH_AUTH_FILE` set to the expanded host path for
`~/.litellm/xai/oauth-auth.json`, a five-minute eligibility and actual-attempt
interval, a 15-minute refresh buffer, and forced refresh disabled.

Each managed xAI OAuth refresh attempt writes sanitized provider-auth telemetry
into `provider_auth_observations` and `provider_auth_current`. Rows use provider
`xai`, auth family `xai_oauth`, source task `xai_oauth_refresh`, the credential
scope, the auth-file identity hash, attempted/refreshed/skipped flags, expiry,
last successful validation time, and redacted failure class/message. Rows must
never include access tokens, refresh tokens, raw auth-file contents, or the raw
auth-file path.

## Historical OAuth records

Historical session-history and provider-auth records may mention Antigravity
Code Assist tokens or bootstrap artifacts. They are retained only for old-data
interpretation and do not define a current route, package, credential, or
maintenance contract.

## Codex OAuth Credentials

Codex/OpenAI adapter routes that use ChatGPT-account OAuth read the Codex auth
JSON file, normally `~/.codex/auth.json` (expanded with `Path.expanduser()`),
through `LITELLM_CODEX_AUTH_FILE`. LiteLLM is a read-only consumer of that file.
During request handling it loads headers only when the access token is still
valid. If the token is expired or invalid, LiteLLM fails with a clear
sidecar-refresh message instead of attempting OAuth refresh or writing the auth
JSON.

The provider-status sidecar is the scheduled Codex OAuth writer. It mounts the
configured host Codex directory writable, locks the auth file, refreshes with
the Codex OAuth refresh token, and writes the updated access token, refresh
token, optional ID token, account ID, expiry, and top-level `last_refresh`
timestamp atomically. `scripts/codex_oauth_refresh.py` defaults to portable
`~`-relative auth and lock paths (`~/.codex/auth.json` and
`~/.codex/auth.json.lock`, expanded with `Path.expanduser()` at use sites—not a
hardcoded operator home). It reuses the shared
`credential_file_lock` helper (module-scoped `fcntl` with flock-failure
warnings, never silent) and publishes via
`litellm/secret_managers/credential_file_write.write_and_publish_private_text`:
exclusive same-dir private temp at mode `0600` (no umask window), metadata
apply on the temp, atomic `os.replace`, and best-effort failed-temp cleanup.
Symlink credential targets are refused at metadata snapshot/resolve/apply and
publish (`CredentialPathIsSymlinkError`; no-follow / `O_NOFOLLOW` when
available). Ownership/mode snapshot, resolve, and apply use
`litellm/secret_managers/credential_file_metadata.py`; group/other-readable or
writable modes are clamped back to `0600`, and optional
`AAWM_CODEX_AUTH_FILE_UID` / `AAWM_CODEX_AUTH_FILE_GID` /
`AAWM_CODEX_AUTH_FILE_MODE` overrides are honored when set. A present but
non-object `tokens` field is rejected as a schema error rather than silently
falling back to the top-level payload. Upstream refresh error bodies pass
through the shared bounded sanitizer
`litellm/secret_managers/credential_error_sanitizer.sanitize_credential_error_message`
(default 500-character cap) so secret *values* are redacted—not only field-name
labels—before they enter the returned summary or sidecar telemetry. The dev
LiteLLM container mounts the same host directory read-only. In dev compose the
sidecar runs with
`AAWM_CODEX_OAUTH_REFRESH_ENABLED=1`,
`AAWM_CODEX_AUTH_FILE=/home/zepfu/.codex/auth.json`, host-user ownership
defaults `AAWM_CODEX_AUTH_FILE_UID=1000` and
`AAWM_CODEX_AUTH_FILE_GID=1000`, private mode
`AAWM_CODEX_AUTH_FILE_MODE=0o600`, and a one-hour refresh interval. The
refresh path repairs both `auth.json` and `auth.json.lock` metadata while it
holds the lock, including skipped refresh cycles, so root-owned or container
UID-owned files do not prevent Codex from launching.

Each Codex OAuth refresh attempt writes sanitized provider-auth telemetry into
the same `provider_auth_observations` table and `provider_auth_current` view.
Rows use provider `openai`, auth family `codex_oauth`, source task
`codex_oauth_refresh`, credential scope set to the sanitized ChatGPT account ID
when known, the auth-file identity hash, attempted/refreshed/skipped flags,
expiry, last successful validation time, and redacted failure class/message.
Rows must never include access tokens, refresh tokens, raw auth-file contents,
or the raw auth-file path.

Direct Codex OAuth continuation affinity is server-owned. Only durable session
ownership or the private ``aawm_codex_affinity_token`` issuer can provide an
account pin; raw account label/hash/lane fields in request bodies and
``litellm_metadata`` are ignored. The short-lived token binds issuer,
audience, route family, model, session, expiry, and a server-keyed opaque
account reference. It is removed before provider serialization and is not
persisted in session-history metadata, diagnostics, or provider-auth telemetry.
Malformed, conflicting, tampered, expired, or cross-scope declared state fails
closed before provider egress rather than selecting a fresh account.

Direct Codex OAuth history uses the resolved execution thread as its session ID
when available. Routing audit and the first provider logging call share the
request wait tracker's call ID. Later provider attempts retain their own call
IDs for usage accounting.

Grok native and `oa_xai/*` Responses candidates remove request fields, hosted
tools, and unsupported `reasoning` input items that the selected Grok-family
model declares unsupported. This does not strip the supported
`reasoning.effort=xhigh` field on managed `sota-xai` Grok 4.7. This includes
`reasoning` items that carry `encrypted_content` from
another provider's compacted Responses state; forwarding those blobs to Grok can
trigger provider errors such as `Could not decode the compaction blob`. Ordinary
non-reasoning continuation items, including `function_call` and
`function_call_output`, remain in the outbound request. For Grok native
Responses passthrough, `function_call.arguments` is coerced to a JSON object
before forwarding: existing dicts are preserved, parseable JSON strings are
parsed, and missing/empty/invalid/non-object values default to `{}`. If a Grok-family
upstream still rejects a compacted request with `Could not decode the compaction
blob`, alias-probe mode classifies that 400 as candidate-unavailable so the
declared failover sequence can continue instead of stranding the worker on the
rejecting candidate.

## Access Log Display Semantics

AAWM route logs emit a compact route line to the LiteLLM proxy logger after the
incoming request has enough local context to identify the route and, when
available, the egress target. Pass-through requests and general proxy requests
such as embeddings use the same formatter and native access-log suppression
path.
Suppression keys use the unchanged native ASGI path plus its original query
string. Private adapted display metadata is used only for structured route and
rollup presentation. Duplicate identical registrations from distinct requests
are counted in a bounded pending queue, while repeated route emission for one
request is idempotent. Exact matching failed 4xx/5xx access records remain
visible while consuming their pending registration.
The display shape is:

```text
YYYYMMDD HH:MM:SS [ROUTE] [client-name/version] - [agent-name[#agent-id][@repository][.model(alias)]] METHOD ip:port incoming -> outgoing
```

The timestamp uses a 24-hour clock. Known TUI client products are normalized for
display, for example `claude-cli/*` and `claude-code/*` become `Claude/*`,
`codex-cli/*` and `codex-tui/*` become `Codex/*`, and `grok-*/*` becomes
`Grok/*`. Client name/version, agent, agent id, repository, model alias, and
client address segments are omitted when that metadata is unavailable. The
selected model is printed as `model(alias)` only when the inbound alias differs
from the selected model. When owner metadata is present, the route context is
composed as `agent#id@repository.model(alias)`; missing subfields are omitted
without inventing values.

These lines are for live container-log triage, not durable reporting. Durable
model and alias attribution still comes from `session_history.model` and
`session_history.inbound_model_alias`. Route-log identity fields are conservative
display tokens derived from normalized metadata or explicit headers such as
`x-aawm-client-name`, `x-aawm-client-version`, `user-agent`,
`x-aawm-agent-name`, and `x-aawm-repository`. Repository display can also come
from the same structured identity aliases used by `session_history`, including
`repo`, `workspace_root`, `project_root`, `working_directory`, `cwd_path`,
`cwd_uri`, and `aawm_claude_project`. For Claude CLI traffic,
`aawm_claude_project` is the preferred trusted project source; client product
strings such as `claude-cli` alone do not establish repository ownership.
LiteLLM omits prompt-like, sentence-like, or punctuation-heavy identity values
instead of printing raw request text. Route-log identity extraction does not
inspect prompt text or raw tool arguments. Memory-workload rollups reuse the
existing classifier's payload markers without logging payload content.

Route logs must not include API keys, authorization headers, full request or
response bodies, prompt content, tool arguments, or arbitrary query strings.
Incoming endpoints preserve only known-safe routing query markers, and outgoing
targets are logged as host plus path.

For requests that emit this enriched `[ROUTE]` line, LiteLLM suppresses the
matching native Uvicorn/Gunicorn access record for that request. Unrelated
routes should continue to use the normal server access log. Successful
health-check access records for `/health`, `/health/readiness`,
`/health/liveliness`, and `/health/services` are also suppressed because they do
not carry model-routing context; failed health checks remain visible through the
native access log. Repeated enriched route lines with the same route type,
client product, owner/model context, method, incoming endpoint, and outgoing
target are coalesced for a short window so tight loops do not dominate Docker
logs. The matching native access record is still suppressed for each coalesced
request. Set `AAWM_ROUTE_LOG_DEDUP_WINDOW_SECONDS=0` to disable coalescing, or
increase the value for targeted noisy-window capture reduction.

When `AAWM_ROUTE_ROLLUP_INTERVAL_SECONDS` is greater than zero (default `60`),
healthy per-request enriched `[ROUTE]` lines are not emitted immediately.
Instead, completed requests are grouped into periodic rollup blocks in the
process-local proxy logger. Set `AAWM_ROUTE_ROLLUP_INTERVAL_SECONDS=0` to
restore immediate per-request `[ROUTE]` lines for debug windows. Rollup headers
use:

```text
YYYYMMDD HH:MM:SS [EARLY] repo@Client[version] /incoming
```

Codex rollup headers prefer the current `x-codex-turn-metadata.project_path`
repository when available. Known placeholder or fixture-like repository labels
such as `x`, `wt`, and `wt-ops-xyz` are suppressed instead of being printed as
the route owner.

`[EARLY]` appears only when a bounded in-memory cap forces a flush before the
interval elapses. Each rollup subline uses
` - model(alias):effort-or-none - Turns: N` with a mandatory
`:<effort-or-none>` segment and an optional trailing status tag (`[Degraded]`,
`[Cooling Down]`, `[Failed]`, or `[Exhausted]`). Existing aliases remain inside
the model label, producing shapes such as `gpt-6-luna(work):max`.
Requests classified as `workload_type=agent_memory` and
`workload_subtype=codex_memory_writer` use `AUTO-MEMORY` in the alias position
and aggregate separately from ordinary requests for the same model. This
display label does not change routing or session-history identity; model,
masked account, effort, turn count, and destination formatting remain unchanged.
Managed OpenAI provider egress uses ` - model(alias) (masked-account):effort`
only for the attempted account; configured or pre-egress-skipped accounts do not
render. Same-account retries aggregate, and distinct accounts with visible
rollup activity remain separate sublines in attempt order. Missing or invalid
account display metadata renders as `OpenAI-account(redacted)`.
`Cooling Down` is reserved for actual candidate-scoped cooldown or
skipped-cooldown state; `retryable_no_cooldown`, scope `none`, and request-local
terminal redispatch/failover failures render as `Failed` instead of `Cooling Down`.
Pending same-request Codex OAuth account failover remains diagnostic rather
than terminal and does not emit failed-attempt status rows in normal rollups.
Exhausted and Degraded labels are unchanged. The subline appends ` -> outgoing`
only when the model's destination differs from the incoming endpoint's default
upstream target for the group. For example, native Anthropic traffic under `/anthropic/v1/messages`
omits `api.anthropic.com/v1/messages`, and Codex passthrough traffic under
`/openai_passthrough/responses` omits
`chatgpt.com/backend-api/codex/responses`; mixed-provider routes such as Grok
or OpenRouter adapters remain explicit on their own sublines. If LiteLLM cannot
infer an endpoint default, it suppresses the destination only when every subline
in the bucket shares the same outgoing target.

On `litellm-alpha`, OpenAI Responses rollups show `:pro` when Codex selects
`ultra` in `x-codex-turn-metadata.reasoning_effort` or sends `ultra` as the
effective effort. A plain `xhigh` request stays `:xhigh`. Astra Persistent
continues to display as `:persistent`.

When the outgoing request specifies `access_programs.cyber` as
`daybreak_blue` or `daybreak_red`, the line includes `[Daybreak]` immediately
after the level, as in `gpt-6.1-sol:pro [Daybreak] - Turns: 2`. Standard
requests and requests without a program omit the marker. Each combination of
level and Daybreak state has its own turn count. The marker describes the
request and does not certify that the provider granted access.

For these routes, `session_history.metadata.codex_reasoning_level` stores
the display level. `codex_daybreak_enabled` stores a boolean when the outgoing
body is available. `codex_reasoning_effort` retains the original Codex effort,
which can be `xhigh` for both Pro and Extra High.

The underlying effort reflects dynamic overrides, route resolution, clamping,
and provider translation. Read the final provider-bound request body first
in this precedence order.

1. nested `reasoning.effort`
2. top-level `reasoning_effort`
3. translated `output_config.effort`

Use same-request `reasoning_effort_native_value` only as a fallback when that
final body lacks an effort field (or as a same-request cross-check). Absent
effort and explicit `none` both render as `:none`. Outside the display
rules above, populated effort tokens receive only log-safe sanitization.
Muse TUI `max` is `ultra` on the wire and
renders `:ultra`. Never infer effort from static TOML/YAML alias values,
configured defaults, model capabilities, product modes, or model-name
heuristics. Accumulator keys include the request effort token, so the
same destination and model at different efforts (for example `low` and
`ultra`) create separate rollup sublines and turn counts within one
interval.
Completed turns, streaming failures, and zero-turn route-status rollups preserve
that request-specific effort when available and otherwise use `none`.

`Turns` counts completed
requests only. Alias-route candidate events that degrade, cool down, fail, or
exhaust before a successful completion emit an immediate compact status line:

```text
YYYYMMDD HH:MM:SS - <alias>: <model> Status: <status> - Message: <details>
```

Those events also contribute zero-turn rollup sublines so multiple failed
candidates remain visible in the same bucket. Rollups flush on the configured
interval and at process shutdown via a shutdown-safe flush helper.

Terminal rollup state is request-scoped when LiteLLM has a stable call ID: a
`Recovered` event reconciles only that request's prior terminal state, so an
unrelated direct or alias `Failed`/`Exhausted` event on the same
model/effort/target subline remains visible. A routine successful
`codex_oauth_account_failover` recovery with no error evidence, identified by
the event's selection reason or attempt reason, skips only its
standalone status line; its request audit record and zero-turn aggregate state
remain intact. Recoveries carrying a `409`, provider-error evidence, or
redispatch state, as well as non-routine recovery, failure, and exhaustion
events, continue to emit standalone status lines.
Pending quota-failover diagnostics remain in the audit trail, not in logical
request failure state, even when recovery crosses a rollup interval. Successful
completion contributes its normal turn count in the completion interval; a
zero-turn recovery status does not count as a completed turn.
For direct Codex requests whose pending account failures were all quota
exhaustion, successful recovery emits neither a zero-turn status row nor a
`Request: [Recovered]` summary. The normal completed-turn row uses the final
selected account; the attempt audit retains the exhausted account and recovery.
Separate requests, including automatic title generation, keep their own caller
groups. This quiet-recovery rule does not suppress terminal failures or
recoveries involving other error classes.

Successful streaming and non-streaming Codex auto-agent requests adapted to
OpenCode Zen chat completions or OpenRouter chat completions also register
native access-log replacement and completed-turn rollups. Their rollup sublines
use the real outbound endpoint (`opencode.ai/zen/v1/chat/completions` or
`openrouter.ai/api/v1/chat/completions`) rather than the internal adapter route
family, so operators can distinguish provider traffic without also seeing raw
`adapted_to=...` Uvicorn access records for successful requests.

### Codex auto-review decision rollups

Codex auto-review preserves guardian correlation without creating durable
per-review ownership. Its `RELEASE_ON_TERMINAL` lease releases only the
request-local effective reservation on success, failure, incomplete response,
timeout, cancellation, or disconnect; the logical parent owner is unchanged.
Deferred streaming keeps the reservation renewable until final wire disposition.
Release-only leases never promote; an already-promoted or already-owned review
lease is an invariant violation, not successful cleanup. Ordinary conversation
leases retain `PERSIST_ON_COMPLETED` behavior.

Self-contained full adapter reasoning items with local correlation IDs and no
unresolved provider state are replay-safe. Genuine provider-owned continuation
or reference state remains fail-closed before provider egress.

`codex-auto-review` responses are recognized only when the completed response
contains exactly one assistant `output_text` item whose entire text is one JSON
object with `outcome` (`allow` or `deny`) and optional `rationale`,
`risk_level`, and `user_authorization` fields. Duplicate fields, unsupported
fields, trailing text, malformed JSON, non-completed responses, and
non-assistant or multiple output-text items are not review decisions. The
rollup displays only the outcome count and sanitized rationale.

An accepted review is nested under the originating route subline. The
`codex-auto-review` request itself is not emitted as a separate subline when
correlation succeeds, and it does not increment the originating `Turns` count:

```text
 - gpt-5.5:none - Turns: 1
   - Approved: 2
     - Checks passed
   - Denied: 1
     - Unsafe mutation
```

Only non-zero sections are printed. Review counts include every accepted
decision; rationale text is optional, case-insensitively deduplicated, and
limited to eight distinct values per section. Producer metadata uses the
unprefixed keys `originating_litellm_call_id`, `parent_actor_id` (or
compatibility alias `parent_agent_id`), and `parent_thread_id`; Codex producers
may also send the immediate parent thread in `x-codex-parent-thread-id`.
Canonical session identity continues to use the existing
`canonical_session_identity` source.

Exact nesting always requires the same canonical session identity plus an
immediate parent actor and/or thread identity. `originating_litellm_call_id`
only narrows the candidate set; it does not replace immediate-parent identity.
A review carrying a call id alone remains a standalone `codex-auto-review`
subline.

The match must resolve to exactly one in-memory originating route subline.
Missing or malformed review output, missing correlation, ambiguous parent
identity, a parent already flushed, or a parent recorded by another proxy
worker cannot be attached retroactively. Those results remain standalone
`codex-auto-review` sublines so the review request and its `Turns` count are
still visible; no best-effort or cross-worker attachment is attempted.
Producer adoption of the required canonical-session and immediate-parent
metadata, plus an authorized live proof of nested output, remain outstanding.
Until both are complete, operators must expect reviewer results to use the
standalone fallback.

Review output is data-minimized before it reaches the rollup. Output structure
is bounded (32 output items, 32 content items, and 4,096 output-text
characters); rationale is limited to 512 characters, has ANSI/control
characters removed, whitespace collapsed, and bearer tokens, common token
prefixes, and named secret values redacted. Route identities are accepted only
after bounded normalization. Console output colors the complete
`   - Denied: N` section, including its rationale lines, yellow. JSON logging
emits the same rollup text without ANSI escape sequences.

AAWM alias routing audit events are still attached to request metadata for
session-history and diagnostic consumers. Container log emission is narrower:
failures, cooldowns, redispatches, no-candidate outcomes, and explicit warning
events remain logged, while healthy selected/session-affinity continuation
events are skipped unless `AAWM_ALIAS_ROUTE_LOG_HEALTHY=1` is set for a targeted
debug window. The same flag also gates healthy `AAWM_XAI_DEFERRED_STREAM`
validator-pass / iterator-progress snapshots and completed-valid
post-terminal ASGI cancel; renewal, validation, mid-stream cancel, and
iterator failure phases still emit. At a cancellation observer, a held lease
selects success instead of failure only when no finalization task exists, a
known renewal error is absent, and validation is complete and valid with
terminal status `completed`; an existing finalization task remains
authoritative. Mid-stream cancellation and non-cancellation, renewal,
validation, and finalizer errors still fail closed. Terminal delivery and
iterator EOF retain their own success decisions. Terminal no-candidate and
pre-attempt terminal warnings additionally emit one sanitized
`AAWM_ALIAS_ROUTE: terminal warning` line even when
`AAWM_ALIAS_ROUTE_VERBOSE_JSON` and `AAWM_ALIAS_ROUTE_LOG_HEALTHY` are both
off. The pre-attempt variants identify pinned-session cooldown and provider-lane
admission denial without changing the client response.

### Fresh-dispatch candidate admission telemetry

Deterministic candidate-semantic failures add a finite admission marker keyed by
the existing candidate identity. The marker is consulted only by genuinely
fresh dispatches and does not move `previous_response_id`, retained sessions,
account ownership, or opaque provider state between candidates. Candidate order
continues to come from the compiled YAML snapshot; a marked candidate is
skipped while the remaining declared order is preserved. The default marker TTL
is 300 seconds, configurable with
`AAWM_CODEX_AUTO_AGENT_CANDIDATE_INELIGIBILITY_TTL_SECONDS` and capped at 1,800
seconds. Audit attempts and candidate-skipped events expose the bounded reason,
state source (`memory` or `durable_cache`), and remaining TTL when available.

Validated redispatch exceptions, including generic exceptions carrying
`redispatch_required=true` and both existing in-flight provider cooldown codes,
are normalized into a terminal audit event before they are re-raised. The
request-scoped terminal marker prevents the pre-raise event from producing a
second sanitized terminal error line if the outer error path observes the same
failure.

## Langfuse OTLP delivery

Alpha and the shared dev and production configuration set
`AAWM_LANGFUSE_OTLP=1` on the existing `langfuse` callback for successes and
failures. When the same Langfuse logger handles both sync and
async pass-through success, only the async handler exports the request.
If the same failed attempt is reported twice before export, the queue keeps
the latest report for that trace, call ID and start time. This applies only
to generated IDs with identical diagnostics. Separate attempts, explicit
IDs and different diagnostics remain independent.
Each request sends its generation and diagnostic children together to
`/api/public/otel/v1/traces` with ingestion version 4. Continuations retain
the supplied session ID. Failed calls without an explicit session use the
session recorded in the route context when available. Nested mapping keys
in serialized attributes are exported as strings so a failed generation
cannot be dropped for a non-string key. A mapping or sequence that contains
itself is replaced at the repeated position with `[circular reference]`;
shared non-circular references are still exported in full. Non-finite
numbers remain rejected.
The generation is the root unless the request identifies a parent. Langfuse
uses the root observation input and output for classic reads when they match
the trace. Separate values survive independent fitting. Leave the second
`langfuse_otel` callback disabled to avoid duplicate exports.

For recovery, try the original identifier for historical records and use
`otlp_trace_id` and `otlp_span_id` from `litellm.integrations.langfuse.aawm_otel`
for OTLP records. The exporter removes UUID separators and normalizes valid
nonzero hex IDs to lowercase. Other trace IDs use the first 32 hex characters
of SHA-256 over `litellm-trace:<original>`. Other observation IDs use the first
16 over `litellm-span:<normalized trace ID>:<original>`. Use the returned
trace and observation IDs for score writes. Generation metadata retains
`aawm_original_trace_id`, `aawm_original_generation_id`, `litellm_call_id`
and, when present, `aawm_original_parent_id`. An attempt without a generation
ID uses its call ID and start time in nanoseconds.

The queue holds at most 1,024 requests or 32 MiB per exporter. After one
batch (4 MiB) accumulates, it compresses new requests in memory and still
sizes outgoing batches by uncompressed bytes. All three proxies allow 45
seconds for the upload response. With a 20-second timeout, a stalled
ingestion queue could still be processing an accepted upload when both
receipt checks finished, causing a replay. After an upload read timeout,
the exporter checks the project’s v2 observations for the exact span IDs.
It retries only after two complete reads show none of the batch. A partial
or unconfirmed receipt produces a terminal diagnostic for reconciliation.
Each accepted batch also emits a runtime INFO receipt on the existing
`litellm.proxy.aawm_route_rollup_observation` logger. Its JSON message carries
`event=langfuse_otlp_batch_receipt`, `langfuse_upload_outcome` and only the
normalized `langfuse_upload_trace_digests`. `http_accepted` means Langfuse
returned HTTP 200 without a rejection. `observation_confirmed_after_timeout`
means the POST timed out and the subsequent observation read matched every
span, so acceptance is proven by observation rather than by an HTTP response.
The receipt is below ERROR level and does not enter the AAWM error intake.
A stalled endpoint can still exhaust the bounded queue. During a web
restart, connection failures before transmission get up to 13 attempts with
about a minute of backoff. Shutdown drains the queue without extending the
usual three attempts. Failed batches log counts, status and digests only.
Partial rejection stops retries to avoid duplicating accepted spans. For
rollback while Langfuse is dual, mount the previous configuration on the
affected proxy with its previous image. Restore the prior callback list and
omit the OTLP switch. Keep the other proxy’s config mount unchanged even if
both usually read `litellm-dev-config.yaml`. Verify a new classic
generation and keep OTLP history readable. Restore dual writes on both
Langfuse services before reverting an exporter after cutover.

### Recovery, trace tags and scores

Set `LANGFUSE_V4_READS=true` in the recovery process and set
`LANGFUSE_PROJECT_ID` to the project that owns its API keys (Thoth defaults
to `aawm-thoth`). Use preview during dual writes. Unset the read switch for
classic or archived PostgreSQL history while the classic routes are available.
The switch is independent of the live proxy exporter.

- `backfill_session_history.py --source-mode langfuse` uses v2 observation
  cursors. Keep the same filters on resume. A 404 means that the endpoint
  is unavailable. An empty result can mean ingestion lag. Check the queues
  and repeat the same bounded lookup before classifying a trace as missing.
- Runtime identity recovery scopes each v4 span ID to its trace. Resume
  `backfill_session_history_runtime_identity.py` with the complete
  `clickhouse_last_cursor_id` as one quoted `--clickhouse-resume-after-id`
  argument. Keep the same project and read mode.
- ClickHouse recovery, runtime identity, rate limits and quality scoring use
  project-scoped generations in `default.events_full`. Garage recovery uses
  the path in `default.events_core` and matches both trace and span within
  the upload. Set `LANGFUSE_S3_EVENT_UPLOAD_BUCKET` if it differs from
  `langfuse`. A serialized xAI OAuth header cannot prove a request-bound
  managed account and does not produce an attributed quota.
- With `--apply --patch-langfuse-tags`, including `--tags-only`, Langfuse
  4.10 receives a zero-duration child event named `aawm.trace.tags` at the
  generation start. Its tags include the existing set. This preserves every
  original span and its I/O, session and cost. One additional event is visible
  per distinct addition. Langfuse uses the latest nonempty tags for the trace.
  Stop concurrent edits to that trace during repair. The script verifies the
  stored child, parent, session and tags. Repeating a confirmed addition
  does nothing. Check an unconfirmed result before rerunning.
  While dual writes are active, run the repair with classic reads first to
  carry over tags that exist only in the classic store. It uses the same OTLP
  writer whenever preview is available. Only a classic server with preview
  unavailable uses the old SDK. The script verifies that update as well.
- `score_agent_trace_quality.py --apply` resolves each call independently
  and checks stored v3 score subjects and values after posting. Resolve
  ambiguous or missing generations before scoring. A local transcript's
  synthetic ID alone cannot establish a Langfuse subject. Local analysis
  remains available without `--apply`.

## Langfuse Event Size Fitting

Before enqueueing a Langfuse generation, LiteLLM estimates the serialized event
size and tries to fit the whole event below the configured Langfuse event limit.
The fitter preserves the existing input truncation behavior for prompts, then
continues through oversized `output`, `metadata`, `model_parameters`,
`status_message`, `prompt`, and other non-core generation fields until the full
event fits or all safe fields have been reduced.

Structured metadata and model-parameter fields are replaced with compact
omission markers instead of partial raw values. Successful fitting that leaves
the event safely below the warning threshold is debug-only telemetry. Warnings
are reserved for raw near-limit events, events that remain near the warning
threshold after fitting, or events that still cannot fit after all safe fields
have been reduced. Any emitted size summary reports only identifiers, field
names, byte counts, omission counts, and whether fitting still failed; it must
not include prompt bodies, response text, tool arguments, credentials, or
oversized raw metadata values.

## Tool Definition Snapshots

Pass-through requests can advertise large tool definitions. LiteLLM records a
compact per-generation reference in `session_history.metadata` and stores the
full sanitized snapshot once per session/hash in
`aawm_tristore.public.session_history_tool_definition_snapshots`.

Compact metadata may include:

- `aawm_tool_definition_capture_version`: capture contract version, currently
  `v1`.
- `aawm_tool_definition_capture_source`: source of the captured definitions,
  currently `passthrough_request_body`.
- `aawm_tool_definition_count`: total advertised tool/function definitions
  seen on the request.
- `aawm_tool_definition_captured_count`: number of sanitized definitions
  captured in the bounded snapshot.
- `aawm_tool_definition_sources`: request fields that contributed definitions,
  such as `["tools"]` or `["functions"]`.
- `aawm_tool_definition_names`: bounded list of advertised tool/function names.
- `aawm_passthrough_provider_bound_function_tool_names`: bounded list of
  provider-bound function tool names observed at egress. This is egress proof
  and is distinct from the ingress `aawm_tool_definition_names` list.
- `aawm_tool_definition_types`: bounded list of advertised tool/function types.
- `aawm_tool_definition_snapshot_hash`: SHA-256 hash of the sanitized snapshot.
- `aawm_tool_definition_snapshot_truncated`: `true` when the captured snapshot
  was bounded or any captured definition was truncated/redacted.
- `aawm_tool_definition_snapshot_storage`: durable lookup table name,
  `session_history_tool_definition_snapshots`.
- `aawm_tool_definition_snapshot_storage_key`: currently
  `session_id,aawm_tool_definition_snapshot_hash`.

The full snapshot is intentionally not stored in every
`session_history.metadata` row and is stripped from Langfuse generation
metadata before SDK enqueue. Consumers that need the full sanitized definition
payload should join:

```sql
SELECT s.sanitized_snapshot
FROM public.session_history h
JOIN public.session_history_tool_definition_snapshots s
  ON s.session_id = h.session_id
 AND s.snapshot_hash = h.metadata->>'aawm_tool_definition_snapshot_hash'
WHERE h.session_id = $1
  AND h.metadata ? 'aawm_tool_definition_snapshot_hash';
```

The durable table stores sanitized/redacted definitions only. It should be used
for drill-down and attribution evidence, not as proof that any tool was called.

## OpenAI Responses Function-Name Sanitization

OpenAI Responses requests may contain the same function name in historical
`input` items, current `tools` declarations, and a function `tool_choice`.
Before direct Codex/OpenAI Responses egress, including
Anthropic-to-Responses adapter routes, LiteLLM builds one request-local mapping
for names longer than 64 characters and applies it consistently to:

- top-level `input` items with `type=function_call`;
- top-level `tools` entries with `type=function`;
- top-level function `tool_choice` values.

Existing names of 64 characters or fewer are reserved unchanged. Rewritten
names use a deterministic digest and collision fallback so distinct original
names cannot silently merge. The mapping exists only for the lifetime of the
request. Successful JSON and SSE Responses output restores the original
client-visible name on function-call items, function-argument completion
events, and terminal response payloads.

When rewriting occurs, bounded metadata may include:

- `responses_function_name_sanitization_algorithm`;
- `responses_function_name_sanitization_max_length`;
- `responses_function_name_sanitized_distinct_count`;
- `responses_function_name_sanitized_occurrence_count`;
- `responses_function_name_sanitized_surfaces`;
- `responses_function_name_sanitization_collision_fallback`.

These fields describe the adaptation only. They never contain the original
names, rewritten names, or the request-local mapping. Use them to explain why
the provider-bound shape differs from captured client input, not as evidence
that a function was selected or executed.

## Output Contract Metadata

Runtime session-history scoring records bounded output-contract classifications in
`session_history` columns and mirrored `usage_*` metadata fields. These checks are
metadata-only: they do not execute, rewrite, or convert assistant text into tool
calls.

When assistant output prints literal tool-invocation text instead of structured
`tool_use`, LiteLLM classifies the generation with
`output_contract_failure_class=literal_tool_call_text`,
`output_contract_compliance_score=0.0`, and
`agent_score_reasons.output_contract_compliance=["literal_tool_call_text"]`.
This includes serialized `composer_call` transcript text and Claude-style XML
literals such as line-start `<invoke name="Bash">` blocks with `<parameter>`
content. Benign prose that merely discusses those strings inline is not flagged.
Request-side `<tool_use_error>` content and normal structured `tool_use` blocks
remain distinct from this assistant-side literal-text failure class.

When spawned-agent output is reduced to a pseudo function wrapper such as
`<function=explorer>["/home/zepfu/projects/litellm"]</function>`, LiteLLM
classifies the generation with
`output_contract_failure_class=malformed_final_payload`,
`output_contract_compliance_score=0.0`, and
`agent_score_reasons.output_contract_compliance=["malformed_final_payload"]`.
This captures malformed final payloads that are not structured findings or a
normal final answer, while avoiding benign prose that quotes the wrapper while
explaining the incident.

Langfuse-only historical backfills cannot reconstruct a full snapshot once
generation metadata has been compacted. They preserve the compact hash/reference
fields when present, but the durable table is populated only by runtime
session-history ingestion or by older Langfuse rows that still carried the
inline `aawm_tool_definition_snapshot` value.

`scripts/backfill_session_history.py` in `--source-mode langfuse_clickhouse` reads
classic `observations` or v4 `default.events_full` in batches. By default it omits
`o.input` or `o.output` (the query uses `NULL AS observation_input` /
`observation_output`) to avoid scanning large payload blobs across broad time
windows. Reconstruction still uses trace fields, observation metadata, usage/cost
columns, and `tool_calls` / `tool_call_names`. Pass `--clickhouse-include-payloads`
when you explicitly need full input/output hydration from ClickHouse.

Operator controls shared by historical backfill source modes (`spendlogs`,
`langfuse`, `langfuse_db`, `langfuse_clickhouse`):

- Default is dry-run (no writes). Dry-run still resolves existing
  `litellm_call_id` values when a target DSN is available so
  `inserted_rows` / `updated_rows` / `existing_rows` preview real scale.
- New Langfuse generations retain the original proxy `litellm_call_id` in
  observation metadata, separately from their generation ID. Reconstruction
  prefers that identity. For legacy generations, the importer reconciles the
  observation ID against retained rows in the same session and trace, using
  provider response ID or start time at Langfuse's millisecond precision.
  Multiple matching call IDs stop the import for reconciliation. An unmatched
  legacy generation retains its observation ID; establish that it represents
  missing history before applying it alongside partial proxy rows.
- `--langfuse-host` is used as supplied, including Docker service hostnames.
  Choose a hostname reachable from the environment running the script. A
  selected `--trace-id` uses direct trace lookup and server-side observation
  filtering rather than scanning the global catalogue.
- JSON results include a `resume_cursor` object when the run advanced a source
  cursor. Pass it back with `--resume-cursor '<json>'` after an interruption
  instead of restarting from page 1 / skip 0 / empty keyset. Supported keys:
  `skip` (spendlogs), `observation_cursor` (v4 API), `page` / `trace_page`
  (classic Langfuse API, where trace-core prefetch
  only runs when `--session-id` is set without `--trace-id`), and
  `cursor_start_time` + `cursor_id` (`langfuse_db` / `langfuse_clickhouse`).
- ClickHouse SQL uses HTTP `{name:Type}` parameters (`param_*` query string)
  for operator filters and cursors rather than string-interpolated literals.

## Langfuse Metadata Compaction

Langfuse generation metadata is intentionally more compact than
`session_history.metadata`. Session history remains the operational drill-down
surface, while Langfuse keeps bounded summaries for high-cardinality fields that
otherwise recur on every generation event.

Before Langfuse SDK enqueue, LiteLLM strips
`aawm_tool_definition_snapshot` and compacts these metadata fields:

- `prompt_overhead_component_paths`: replaced with a stable hash, total count,
  bucket counts, original byte size, and bounded path samples by bucket.
- `prompt_overhead_excluded_component_paths`: replaced with a stable hash,
  total count, original byte size, and bounded path samples.
- `codex_response_headers`: replaced with a stable hash, source, header count,
  bounded header-name samples, rate-limit header names, and request-id
  presence. Header values are not kept inline in Langfuse metadata.
- `responses_stream_tool_state`: replaced with a stable hash, tool-call count,
  tool names, tool type counts, and bounded per-tool samples containing
  `type`, `name`, `call_id`, `arguments_hash`, and `arguments_size_bytes`.
  Raw tool arguments are not kept inline.
- `claude_tool_advertisement_compaction_events`: replaced with a stable hash,
  event count, tool names, statuses, Claude Code versions, and aggregate
  original/compacted/saved character counts. This does not re-expand or
  double-count the already-compacted Claude tool definitions.

These summaries reduce metadata size and avoid repeating raw headers, path
inventories, tool arguments, or compaction audit detail inside each Langfuse
event. They do not eliminate Langfuse size warnings where the request `input`
field itself is already close to the configured Langfuse event-size threshold.

The Langfuse payload-size regression tests include a post-D1-314 guardrail
fixture that classifies event pressure into `already_handled`,
`remaining_candidate`, and `no_op` buckets via
`_build_langfuse_compaction_savings_audit()`. That helper is bounded diagnostic
telemetry only: each entry reports `family`, `field`, `original_size_bytes`,
`final_size_bytes`, `saved_bytes`, `saved_ratio`, `mode`, `strategy`, and
`classification` without raw prompts, tool arguments, header values, or local
file content.

Read the audit as follows:

- `already_handled`: D1-238/D1-314 metadata compactors already reduced the field.
  These savings are expected and should not be reopened as new compaction TODOs.
- `remaining_candidate`: oversized generation fields still reduced by the
  event-size fitter, usually `input` after metadata compaction.
- `no_op`: unchanged or non-candidate fields with no measured savings.

When a Langfuse payload-size audit log is emitted, the JSON summary may include
`compaction_savings_audit` with `classification_counts`, `totals`, and bounded
`entries`. Use it to tell whether a warning is input-dominated or a metadata
regression, not to recover raw request content.

## Worker Context Exhaustion Metadata (D1-412)

Upstream orchestrators may attach bounded worker failure context on
`litellm_metadata` when a worker subagent hits context-window exhaustion or
stops with partial telemetry. LiteLLM copies only the allowlisted keys into
`session_history.metadata` without treating partial model output as success.

Allowlisted keys:

- `worker_context_exhaustion_failure_class`
- `worker_context_exhaustion_failure_reason`
- `worker_context_exhaustion_partial_output_summary`
- `worker_context_exhaustion_changed_paths_hint` (string or bounded path list)
- `worker_context_exhaustion_attempted_patch_scope`
- `worker_context_exhaustion_last_visible_message`
- `worker_context_exhaustion_success` (when supplied as `false`, persisted as `false`)
- `worker_context_exhaustion_completed` (when supplied as `false`, persisted as `false`)

Values are truncated to secret-safe string limits; raw transcripts, prompts,
tool arguments, and API secrets must not be placed in these fields. LiteLLM does
not infer `worker_context_exhaustion_success` or `worker_context_exhaustion_completed`
from a non-empty assistant completion when the orchestrator supplied `false`.

## Codex Prompt-Cache Attempt Diagnostics (D1-802)

Native Codex OAuth requests attach sealed per-attempt prompt-cache diagnostics
under `session_history.metadata.codex_prompt_cache_v1`. The namespace carries a
closed header (`version`, `logical_request_id`, `followup_started_at_utc`,
`canonical_session_id`, `environment`, `predecessor`) and `attempts`, keyed by
the positive integer ordinal. Each attempt is a closed object: ordinal,
`litellm_call_id`, retry parent, state, terminal outcome, dispatch and terminal
timestamps, account label/hash, model, follow-up flag, upstream request and
response identifiers, token usage, provider diagnostic, a prompt comparison, and
an opaque `promotion_ticket`.

The write-side gate in `codex_prompt_cache.py` validates the namespace before
the payload is built. Unknown keys, non-v1 versions, mismatched call IDs or
ordinals, malformed timestamps, out-of-enum values, and open comparison shapes
are rejected. A rejected namespace is removed from that record's metadata; every
other metadata key still persists. The gate accepts no prompt content,
fingerprints, `prompt_cache_key`, credentials, or `turn_state`.

Ordinary metadata merges shallowly (`stored || incoming`), so the insert carves
this namespace out and rebuilds it under the same `ON CONFLICT` row lock:

- Distinct ordinals from both sides are preserved.
- An identical replay of an existing ordinal changes nothing.
- A contradictory replay keeps the first sealed payload and sets a sticky
  `conflicts[ordinal] = true`; the contradicting payload is discarded.
- An incoming record without D1 data cannot erase stored attempts or conflicts.

Only `version = 1` participates. A stored non-v1 namespace is kept when the
incoming record has no v1 namespace and replaced when one arrives.

Postcommit promotion receipts are read inside the primary transaction after all
same-batch upserts, so a later same-batch contradiction suppresses the earlier
receipt before commit. A receipt exists only for an unconflicted, sealed,
`completed` attempt carrying a ticket, and is released only after the
transaction commits. The ticket is opaque: never parse, rewrite, log, or project
it through query or CLI output.

## Diagnostic Payload Capture Boundary

Opt-in pass-through diagnostic payload capture writes local JSON artifacts under
`/tmp/captures/diagnostic_payloads` by default. It is intentionally outside
`session_history`, provider-error observations, Langfuse metadata, and runtime
error JSONL intake.

The capture manifest records safe routing context, endpoint templates, byte
counts, hashes, and omitted-field descriptions for scoped investigations. Raw
headers, request bodies, response bodies, stream chunks, prompts, tool
arguments, OAuth tokens, API keys, cookies, concrete session ids, and local file
content must not be copied into `session_history.metadata`.

Historical Google Code Assist / Antigravity bootstrap preflight artifacts may
remain in session-history records. They are historical records only and do not
describe a current route or credential contract. Session-history artifacts are
exact-scope gated, local-only,
and shape/hash-only unless the separate full-payload capture opt-in is enabled.
They must not be treated as `session_history` rows or copied into
`session_history.metadata`.

Native `/rerank` diagnostic manifests use route family `rerank` and endpoint
template `/rerank`. They are local scoped artifacts only; rerank query text,
input documents, returned document text, raw headers, and raw bodies must not be
copied into `session_history.metadata`.

AssemblyAI transcript polling and Vertex AI Live websocket diagnostics require
route-specific manifests before they can be durable enough for investigation.
Do not copy polling transcript text, websocket messages, or raw websocket
lifecycle payloads into `session_history.metadata`; only store explicit
shape/hash summaries after those route-specific capture surfaces exist.

## Codex Tool-Description Patches

AAWM Codex and Claude Code adapter paths may patch advertised tool descriptions
before provider egress when the route needs guidance that survives provider
transforms which can drop top-level instructions or metadata. These patches are
request-shape guidance only: they do not prove that a model called a tool
correctly.

Rows and traces affected by this path include the request tag
`codex-tool-description-patch` plus one tag per applied patch, for example
`codex-tool-description-patch:spawn-agent-fanout-policy` or
`codex-tool-description-patch:core-tool-guidance-edit`. Metadata may include:

- `codex_tool_description_patch_count`: number of applied tool-description
  patch events.
- `codex_tool_description_patch_replacement_count`: number of text replacements
  made by replacement-style patches.
- `codex_tool_description_patch_ids`: stable patch identifiers applied to the
  request.
- `codex_tool_description_patch_events`: bounded per-tool patch records with
  tool name, path, and patch id.

Core-tool guidance patches currently target Claude Code/Codex tools such as
`Bash`, `Edit`, `Read`, and `Write`. The intent is to make declared fallback
models, including xAI/Grok routes, receive the same operational cautions about
structured edits, stale `old_string` retries, bounded reads, and reading before
overwriting existing files even when the provider adapter removes unsupported
top-level fields.

## Cursor Agent Responses history

For both new and retained Cursor turns, the adapter reports each completed
response once through the success callback before rendering JSON or SSE.
The callback uses the Codex session and request wait IDs. It records tool calls and any
usage Cursor supplied. A tool response can precede the final usage event.

## Managed xAI Grok 4.7 reference-cost metadata

The active `sota-xai` alias order is native xAI OIDC (`xai/grok-4.7`) ->
managed xAI OAuth (`oa_xai/grok-4.7`). Cursor Agent
(`cursor_agent/cursor-grok-4.7-high`) stays on `sota-cursor`. The managed
candidate's session-history record keeps the managed rate as reference
metadata rather than an invoice cost: `actual_invoice_cost_known` is `false`
and `response_cost_usd` remains `NULL`. The reference provenance is the xAI
Grok 4.7 source, created timestamp `1790035200` (`2026-09-22T00:00:00Z`),
owner `xai`, empty aliases, and verified date `2026-09-22`. Historical Grok
4.6 catalog rows remain for direct-model traffic.

The runtime model-cost loader removes each entry's `aliases` key and points
every alias at the canonical entry object. The managed builder reads an
explicit `aliases` list when present and otherwise recovers effective aliases
by object identity, so an absent key never hides a non-empty alias set. A
present but malformed value fails closed to no reference metadata.

The reference rates are input/cache/output `$2/$0.50/$6` per million tokens,
image input `$2` per million image tokens, and `$4/$1/$12` at or above
`200000` whole-request input tokens.
The higher tier applies to the complete request input token count,
including cached input, before cached and uncached amounts are split.

## xAI Responses Sanitization

LiteLLM sanitizes xAI Responses request bodies for Codex/OpenAI passthrough and
native Grok Composer passthrough before forwarding to xAI. The sanitizer removes
unsupported top-level Responses fields and unsupported tool fields while
preserving bounded metadata that explains the adaptation. Native Grok and
managed xAI Responses requests also drop `tool_choice` when the outgoing payload
has no usable `tools` definitions, since xAI rejects `tool_choice` without
tools.

If the request carries a LiteLLM-encoded Responses `previous_response_id`, the
xAI/Grok sanitizer decodes it back to the original upstream response id before
egress. The encoded id is only for LiteLLM deployment affinity; xAI and Grok
must receive the raw upstream id, otherwise compacted continuations can fail
with provider errors such as `Could not decode the compaction blob`.

For managed `oa_xai`/`sota-xai` flows only, Grok 4.7 adapts both the
`collaboration` and `multi_agent_v1` namespaces. Those children are flattened
into provider-bound function tools and sanitized before egress. The resulting
function calls and results are restored to stock Codex collaboration and
`multi_agent_v1` tool calls and results, preserving continuation IDs. Native
Grok flows remain separate and unchanged.

Shared namespace restoration consults the originally advertised tool schema
before the response reaches Codex. Finite integral floats are converted to
integers only when that property requires `integer`; non-integral floats,
bools, strings, unknown fields, and `number` schemas are left unchanged.
Incremental `function_call_arguments.delta` fragments are not rewritten.
Bounded repair metadata records only tool names, field names, and count.

Managed `oa_xai` Responses preparation applies the existing catalog/model-
metadata-driven `rewrite_input_item_types` continuation rewrite before
`_sanitize_xai_responses_request_body_in_place`. The rewrite consults model
metadata rather than hardcoded model-name checks, so prior `function_call` and
`function_call_output` items are rewritten only when that catalog field
requests it. This is a source-level managed `oa_xai` contract only; runtime
and container acceptance are not claimed.

For AAWM Codex aliases, hosted-tool support is evaluated again after the alias
has selected a concrete xAI/Grok candidate such as `grok-composer-2.5-fast` or
`oa_xai/grok-build`. This catches provider-invalid Codex tool variants, including
`custom`, that could not be classified while the inbound request model was still
the abstract alias `work`.

Selected Grok Responses models declare
`custom_tool_function_adapters=["apply_patch"]` in the model metadata. For AAWM
Codex alias candidates only, LiteLLM converts the grammar-backed Codex
`apply_patch` custom-tool definition into an xAI-compatible function definition
with one required string field named `input`. Matching custom `tool_choice`,
`custom_tool_call`, and `custom_tool_call_output` continuation items are converted
to their function equivalents before provider-specific filtering and input-item
rewriting. Other custom tools remain unsupported and are still removed.

When the selected Grok candidate returns a matching `function_call`, LiteLLM
requires its arguments to be exactly one JSON string field named `input`, then
restores the client-visible item to `custom_tool_call` with the raw patch text.
Streaming responses are rebuilt with the restored item in
`response.output_item.done`, which is sufficient for Codex to dispatch the
client-hosted tool. Invalid or ambiguous arguments fail closed as a retryable
malformed candidate response so the alias can continue rather than exposing an
unusable function call to Codex.

Native Grok and managed `oa_xai` Responses alias streams reuse the bounded
literal-tool marker detector used by direct Grok. If the initial peek contains
`Tool label:` text, LiteLLM drains only within the existing 5,000-chunk and
8-MiB bounds before repairing the completed payload or rejecting it as malformed
tool-call text. Marker-free pending streams remain lazy and preserve first-byte
behavior.

When an xAI alias output guard or validator rebuilds a stream, the new response
inherits the source response's existing cleanup, deferred-success, background,
and timeout-terminalizer state without creating a second terminalizer. Rebuilt
stream headers omit stale `Content-Length` values.
OpenRouter completion-adapter candidates classify provider-wrapped 400 responses
with `metadata.provider_name` and `metadata.raw=ERROR` as terminal candidate
failures. Alias probes cool down only that OpenRouter candidate, record
`OPENROUTER_PROVIDER_RAW_ERROR` in attempt metadata, and continue to the next
declared candidate rather than surfacing an ASGI traceback to the client.
OpenRouter alias-probe 404 responses whose provider message indicates no
endpoint is available for the requested model are classified as
candidate-unavailable during alias-probe dispatch. LiteLLM applies the normal
per-candidate cooldown, records the skipped attempt in alias metadata, and
continues to the next declared candidate instead of surfacing an ASGI traceback.
Non-alias OpenRouter 404s and unrelated not-found failures are not remapped and
still surface to the client normally.

Successful non-streaming OpenRouter completion-adapter requests also contribute
completed turns to the AAWM route rollup and suppress their matching native
`/openai_passthrough/responses?adapted_to=openrouter.ai/api/v1/chat/completions`
success access record.

Grok Composer and Grok Build candidates also drop unsupported reasoning-effort
fields before egress, including `reasoning`, `reasoning_effort`,
`reasoningEffort`, and nested `output_config.effort`. If xAI still rejects an
alias-probe request with an unsupported reasoning-parameter 400, LiteLLM treats
that target as candidate-unavailable so the declared alias sequence can continue
to the next candidate instead of terminating the agent dispatch on the provider
400.

Grok Composer and Grok Build candidates also remove unsupported Responses
`reasoning` input items before egress, including encrypted compaction items from
another provider. The sanitizer records only bounded metadata about the removal,
for example the input index and whether `encrypted_content` was present; it does
not record the encrypted blob value. Non-reasoning continuation items stay in the
outbound `input` array so function-call state can continue without sending
provider-invalid compaction state.

Rows affected by this path may include:

- `codex_unsupported_hosted_tool_removed_count`,
  `codex_unsupported_hosted_tool_types_removed`, and
  `codex_unsupported_hosted_tools_removed`: Codex hosted-tool definitions removed
  because the selected concrete model marks them unsupported. For xAI/Grok
  Responses routes this commonly includes `custom`, `image_generation`,
  `namespace`, or `tool_search`.
- `codex_unsupported_hosted_tool_choice_removed`: the removed `tool_choice` when
  it referenced a hosted tool removed by the selected model policy.
- `codex_custom_tool_function_adapter_count`,
  `codex_custom_tool_function_adapter_names`,
  `codex_custom_tool_function_adapter_tools`,
  `codex_custom_tool_function_adapter_input_item_count`,
  `codex_custom_tool_function_adapter_input_items`, and
  `codex_custom_tool_function_adapter_tool_choice`: bounded evidence that an
  approved custom tool was converted to the provider-compatible function shape.
  These fields record names, indexes, item types, and counts, but never the raw
  patch contents.
- `codex_unsupported_input_item_removed_count`,
  `codex_unsupported_input_item_types_removed`, and
  `codex_unsupported_input_items_removed`: unsupported Responses input items
  removed before egress. For Grok-family routes this includes `reasoning` input
  items and records `encrypted_content=true` when an encrypted compaction blob
  was removed without logging the blob.
- `grok_native_input_item_rewrite_count`,
  `grok_native_input_item_rewrite_types`, and
  `grok_native_input_item_rewrites`: Grok-native Responses input items rewritten
  before egress because the selected concrete model rejects those typed
  Responses variants. For `grok-composer-2.5-fast` and Grok 4.5 native/OIDC
  routes, `function_call` and `function_call_output` continuation items are
  preserved as ordinary message text instead of being sent as raw Responses
  tool items. This avoids the Grok CLI proxy `ModelInput` deserialization
  failure while retaining the prior tool action and outcome as context. The
  preserved message text uses neutral context-note wording, not `Previous tool
  call`, `Name`, `Call ID`, or `Arguments` transcript fields, so Grok Composer
  is not primed to re-emit a non-executing tool-call template as assistant
  output.
- If Grok Composer still emits explicit literal tool-call blocks in assistant
  output, LiteLLM repairs only the bounded pattern with `Tool label:`,
  optional `Correlation ref:`, and JSON `Input payload:` fields whose arguments
  validate against the advertised tool schema. Repaired blocks become executable
  `function_call` output items, natural-language preface text remains assistant
  text, and ambiguous or invalid payloads still fail closed as malformed output.
- `anthropic_grok_native_prior_function_call_replay_dropped_count` and
  `anthropic_grok_native_prior_function_call_replay_dropped_items`: Anthropic
  Grok-native adapter requests drop prior assistant `tool_use` replay before
  Grok-native input-item rewriting. Paired tool-result observations remain
  available as user-side context, but prior tool calls are not sent as
  assistant-authored text because Grok Composer can copy that context forward as
  malformed tool-call output.
- `xai_responses_request_sanitized`: `true` when the outgoing request body was
  changed before xAI egress.
- `xai_responses_previous_response_id_decoded`: `true` when a LiteLLM-encoded
  `previous_response_id` was decoded back to the upstream response id before
  egress.
- `xai_responses_sanitized_removed_params`: normalized top-level field names
  removed from the request, for example `["instructions", "metadata"]`.
- `xai_responses_sanitized_tool_count`: number of tool definitions whose
  outbound shape changed.
- `xai_responses_sanitized_tool_types`: normalized tool types whose outbound
  shape changed, for example `["code_interpreter", "web_search", "x_search"]`.
- `xai_responses_sanitized_tools`: bounded detail records keyed by tool index,
  type, and removed fields where available.
- `xai_tool_choice_without_tools_removed`: the removed `tool_choice` value when
  no typed tool definitions were present in the outgoing payload.
- `xai_tool_choice_without_tools_removed_reason`: currently `missing_tools`
  when `tool_choice` was removed because no usable tools survived.
- Managed `oa_xai` catalog-driven continuation rewrite evidence is
  low-cardinality and excludes argument payload values. Runtime and
  container acceptance are not claimed.

Related route metadata distinguishes Codex and native Grok traffic:

- Codex/OpenAI passthrough Responses traffic uses
  `openai_passthrough_route_family=openai_responses` and
  `passthrough_route_family=codex_responses`.
- Native Grok Composer passthrough traffic uses
  `openai_passthrough_route_family=openai_responses` and
  `passthrough_route_family=grok_cli_chat_proxy`.
- Anthropic Grok native Responses adapter traffic preserves the selected
  adapter route family, for example
  `passthrough_route_family=anthropic_grok_native_responses_adapter`, while
  retaining Grok transport/auth/quota metadata such as
  `grok_cli_chat_proxy=true`, `grok_cli_chat_proxy_used=true`, and
  `route:grok_cli_chat_proxy`.
- Managed `oa_xai/*` traffic should still be reported as provider `xai` while
  preserving the public `oa_xai/*` model/model_group label.

Native Grok passthrough session identity prefers an explicit
`x-grok-session-id` header. If that header is absent, LiteLLM uses the native
`x-grok-conv-id` header as the persisted `session_id` so usage-bearing Grok TUI
rows remain reportable under a stable conversation identifier.

For a native Grok request with a live server-owned session lease, LiteLLM
replaces the outbound `x-grok-session-id` with a domain-separated SHA-256
digest of that lease identity. This provider-safe value overrides every
caller-supplied session header or metadata value without exposing the raw
internal identity. Raw `/grok/*`, direct, and Anthropic-native requests without an
authoritative lease retain the legacy header and conversation-id resolution
above. Caller metadata alone
never establishes owner binding, and parent, child, and auto-review identity
selection remains owned by the shared session-affinity policy.

Native Grok passthrough model attribution prefers `x-grok-model-override`.
When that header is absent but the JSON request body contains a supported
native Grok model such as `grok-composer-2.5-fast`, LiteLLM promotes that body
model into passthrough metadata and forwards it as `x-grok-model-override`.
Zero-token Grok side-channel rows that do not carry a per-request model remain
excluded from usage reporting, but should still persist a non-`unknown`
`model`/`model_group`; if no stronger model evidence exists, they are attributed
to the generic Grok TUI client model `grok-build`.

Native Grok storage uploads are a local-only side channel. LiteLLM authenticates
`/grok/*/storage` requests with the normal LiteLLM key path, records no raw
storage body, does not forward those uploads to `cli-chat-proxy.grok.com`, and
returns a benign local success response. These storage artifacts can contain
session replay material, terminal output, tool calls/results, local config, and
compressed session state, so they must not enter pass-through logs, Langfuse,
session history, or upstream xAI storage.

Native Grok coding-data-retention probes are also local-only. LiteLLM
authenticates `/grok/*/privacy/coding-data-retention` requests with the normal
LiteLLM key path, clears any parsed request body before auth/logging hooks, does
not forward the probe to `cli-chat-proxy.grok.com`, and returns a benign local
success response. This avoids upstream 422 noise for empty probes while keeping
privacy preference payloads out of logs, Langfuse, session history, and upstream
storage unless a future route explicitly implements a validated translation.

Grok session mutation side channels such as `/grok/v1/sessions/register` and
`/grok/v1/sessions/{id}/replicas/update` attach redacted request-shape metadata
to passthrough logging/session metadata. The fields include
`grok_side_channel_endpoint_type`, `grok_side_channel_endpoint_path_template`,
content type, canonical/raw body byte length, body SHA-256, digest source, JSON
container type, top-level JSON key/type names, and array length when applicable.
They deliberately omit raw body values, auth headers, credential payloads, and
concrete session ids from path templates. Use these fields to capture real
native side-channel payload shape for refresh-continuity debugging without
persisting the payload itself.

Known stale `/grok/v1/sessions/{id}/replicas/update` responses with upstream
`404 {"error":"Session not found or not owned"}` are treated as degraded
side-channel telemetry. LiteLLM returns the upstream status to the client, but
does not emit traceback-style active error intake for that known stale-session
shape.

Sanitization metadata proves request adaptation only. It does not prove tool
execution, model tool-use quality, or upstream success by itself; combine it
with status, token, cost, and error fields when building reports.

## OpenCode Zen Codex Tool-Adjacency Sanitization

OpenCode Zen authentication is API-key based for this LiteLLM integration.
LiteLLM loads an explicit `LITELLM_OPENCODE_API_KEY` / `OPENCODE_API_KEY`, or a
provider-scoped `type: "api"` key from `LITELLM_OPENCODE_AUTH_FILE` /
`~/.local/share/opencode/auth.json`. Non-API auth types are rejected. Because
there is no refreshable OpenCode credential in this contract, provider-status
sidecar refresh, validation, and auth-expiry persistence do not apply to
OpenCode. Dev compose therefore mounts `/home/zepfu/.local/share/opencode`
read-only into LiteLLM and should not add an OpenCode sidecar writer unless a
new refreshable credential contract is introduced.

Codex/OpenAI Responses traffic that is adapted to OpenCode Zen chat completions
must satisfy OpenAI chat tool-call ordering before egress. If a Responses input
history contains an assistant `function_call` / chat `tool_calls` item without
the immediately following `tool` result messages required by DeepSeek-compatible
chat completion providers, LiteLLM removes the unmatched assistant tool-call
turn and any orphan tool-result messages before sending the OpenCode request.

Rows and traces affected by this path use
`passthrough_route_family=codex_opencode_zen_adapter` and should include the
request tag `opencode-zen-chat-tool-adjacency-sanitized`. Langfuse observations
also include an `opencode_zen.chat_tool_adjacency_sanitized` span with counts
for removed assistant, orphan tool, partial tool, and extra tool messages, plus
the before/after chat message counts. `session_history.metadata` may retain the
sanitizer tag even when the detailed count fields are only present on the
Langfuse observation.

Interpret this sanitizer as request-shape repair, not proof of model quality.
Successful closure still requires the final provider status, token usage, and
absence of provider error or rate-limit observation rows for the same
`trace_id`/`session_id`.

Codex/OpenCode and Codex/OpenRouter adapter probes call `litellm.acompletion`
directly instead of routing through the proxy's common `route_request` helper.
Those direct calls should still pass the proxy-owned shared aiohttp session when
one is available, including candidate-unavailable and rate-limited probe paths,
so failed candidate attempts do not create orphan per-request client sessions.

Proxy-routed embedding requests should also retain the proxy-owned shared
aiohttp session when they reach `BaseLLMHTTPHandler` providers such as local
hosted embeddings, OpenRouter embeddings, Cohere-compatible embeddings, and
similar OpenAI-compatible embedding endpoints. The shared session remains
externally owned by the proxy; provider handlers may reuse it for async request
transport, but cleanup still happens through proxy shutdown and
`close_litellm_async_clients()`, not cache eviction.

`LLMClientCache` must not close HTTP or SDK clients when TTL eviction removes a
cache key; in-flight requests can still hold those clients. Evicted client-like
values are retained on the cache until `close_litellm_async_clients()` runs, so
they do not fall out of scope and emit unclosed aiohttp session warnings before
the explicit shutdown cleanup path can close them.

## Target Runtime Verifier

`scripts/verify_target_runtime_release.py` is a narrow target-aware verifier
for release and session-history correlation checks. It does not run sidecar,
Langfuse callback, or dashboard lanes.

- Choose `--target {dev,prod}` before any probe helpers run. Dev profiles
  describe the local bind-mounted `litellm-dev` runtime; prod profiles describe
  the released `aawm-litellm` image.
- `--target prod` is fail-closed: without `--release-runbook`, `--image-tag`,
  `--callback-wheel`, `--db-name`, and `source_mode=released_image`, the script
  refuses with a nonzero exit before Docker, SQL, HTTP, Langfuse, or `psycopg`
  import. Prod mutation is never allowed.
- The `session-history` lane (`--lane session-history`) proves persistence in
  `aawm_tristore.public.session_history`, not HTTP success alone. It requires
  `--marker-id` and at least one of `--session-id`, `--trace-id`, or
  `--litellm-call-id`, then fails if no matching row is found. Evidence reports
  row ids and attribution fields with raw `metadata` omitted/redacted.
- `--workspace-root` sets the active repository for provenance. Repeatable
  `--referenced-artifact-path` values (for example paths under
  `/home/zepfu/projects/<repo>/...`) are recorded as referenced artifact owners
  and do not override the active workspace repository.
