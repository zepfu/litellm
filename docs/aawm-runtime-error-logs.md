# AAWM Runtime Error Logs

Managed AAWM LiteLLM environments can mirror `ERROR`-level LiteLLM log records
into the local repo analysis intake directory. This is an operator workflow aid:
the durable queue remains `.analysis/todo.md`, while `*-error.jsonl` files are
short-lived structured intake artifacts that should be converted into TODO items
and then cleaned up after resolution.

A client abort (`starlette.requests.ClientDisconnect`) while LiteLLM reads the
inbound request body is logged at DEBUG and is not an ERROR-intake event.

During the migration window, agents should also inspect legacy
`.analysis/*-error.log` files. Those plain-text files are retained for discovery
only until all writers and intake instructions have moved to JSONL.

The provider-status observations sidecar can also write structured anomaly
rows to the same `<environment>-error.jsonl` convention when
`AAWM_OBSERVABILITY_ANOMALY_SCAN_ENABLED=1`. Those rows come from the scheduled
session-history/rate-limit anomaly scan in
`scripts/run_provider_status_observations_loop.py`, not from LiteLLM `ERROR`
logging. Unlike the generic ERROR append sink, the sidecar performs a standing-anomaly
dedupe check before appending, preserves unrelated active intake by never
rewriting the shared file, and bounds growth with projected-size refusal against
`LITELLM_AAWM_ERROR_LOG_MAX_BYTES` (it does not rotate or delete the shared
JSONL). See `docs/aawm-provider-status-observations.md` for the sidecar env vars
and scan behavior.

## Enablement

Set `LITELLM_AAWM_ERROR_LOG_ENABLED=1` to enable the sink. The target directory
defaults to `.analysis` under the current working directory and can be overridden
with `LITELLM_AAWM_ERROR_LOG_DIR`. The environment name in the filename comes
from `LITELLM_AAWM_ERROR_LOG_ENV`, then `LITELLM_LANGFUSE_TRACE_ENVIRONMENT`,
then `LITELLM_ENV` or `ENVIRONMENT`; unsafe characters are normalized.

### Writer offload, rotation, and content-field policy

The generic LiteLLM ERROR sink (`AawmErrorLogFileHandler` in
`litellm/_logging.py`) is opt-in only. When enabled:

- **Offloaded writes**: caller threads build a redacted JSONL line and enqueue it
  on a bounded background writer so ERROR bursts do not block request handlers
  under a process-wide disk lock.
- **Queue capacity**: `LITELLM_AAWM_ERROR_LOG_QUEUE_MAXSIZE` (default `1024`).
  When the queue is full, additional records are **dropped** rather than
  blocking. Dropped totals are available via
  `AawmErrorLogFileHandler.dropped_record_count()` and
  `get_aawm_error_log_dropped_record_count()`. A throttled `LiteLLM` warning is
  emitted at most once per minute while drops continue.
- **Size rotation**: `LITELLM_AAWM_ERROR_LOG_MAX_BYTES` (default `10485760`,
  10 MiB) and `LITELLM_AAWM_ERROR_LOG_BACKUP_COUNT` (default `5`) control
  `RotatingFileHandler` behavior for `<environment>-error.jsonl`.
- **Default context is structural/metadata-only**. Body-preview and other
  content-bearing fields, currently
  `aawm_passthrough_request_shape_error_body_preview` and
  `grok_side_channel_request_body_digest_source`, are excluded by default.
  Set `LITELLM_AAWM_ERROR_LOG_INCLUDE_CONTENT_FIELDS=1` only when operators
  explicitly accept those fields on local intake disks. Regex secret redaction
  still applies, but it cannot guarantee removal of arbitrary prompt or PII
  content from previews.
- **Langfuse SDK support-string diagnostics** attach to the `langfuse` logger
  independent of callback registration order and whether JSON logging came from
  the `JSON_LOGS` environment variable or `litellm_settings.json_logs`.
  For Langfuse v2, search intake for `langfuse_upload_batch_id` to identify a
  failed ingestion attempt. The record contains a digest of the SDK event IDs,
  up to five event IDs, the batch size, outcome and observed status codes.
  `langfuse_upload_trace_digests` contains SHA-256 digests of the UTF-8 bytes of
  the batch's nonempty trace strings, sorted by trace ID, deduplicated and
  limited to 15 entries. It omits raw trace and observation IDs. Join directly
  to `public.session_history` with
  `encode(digest(trace_id, 'sha256'), 'hex') = ANY($1::text[])`, using the
  digest array as `$1`.
  An `accepted_after_failure` intake record with the same batch ID shows that
  a later SDK retry was accepted. The same receipt also reaches the
  `langfuse` logger as a WARNING for runtime logs. A `terminal_sdk_error`
  record identifies a batch that raised out of the consumer's upload method.
  It records the exception class and whether the SDK entered `batch_post`.
  Batch IDs are available for events with recognized identifiers. Correlate
  the batch with downstream evidence to determine remote delivery.
  For SDK v2 queue backlogs, a throttled `pending_backlog_sample` records queue
  depth, age of the oldest pending item, and process PID after that item has
  waited at least 60 seconds, at most once per minute per SDK instance. It
  contains no event IDs or content and does not establish batch membership or
  remote delivery. It does not change SDK enqueue, retry, acknowledgement, or
  flush behavior. Queue snapshot fields remain in context but are excluded from
  the error fingerprint so changing depth, age, or PID does not split the
  failure-class identity.

For example, the dev proxy writes `/app/.analysis/dev-error.jsonl` inside the
container, mounted to this repo's `.analysis/dev-error.jsonl`. The matching
legacy path is `/app/.analysis/dev-error.log`, mounted to
`.analysis/dev-error.log`.

Malformed tool-call detections use the same local intake directory and append
to `.analysis/malformed-error.jsonl`. This file is intentionally separate from
`<environment>-error.jsonl` so investigations can inspect the raw malformed
tool-call text or payload without scraping container logs. Enable it with
`LITELLM_AAWM_MALFORMED_ERROR_LOG_ENABLED=1`, or by enabling the generic AAWM
error sink or setting `LITELLM_AAWM_ERROR_LOG_DIR`. The malformed-specific
enable flag is enough to default the path to the current working directory's
`.analysis/malformed-error.jsonl`. Direct `/grok/v1/responses` uses the same
intake (`adapter=direct_grok_responses`) when Composer repair rejects unknown,
invalid, or schema-invalid `Tool label:` dumps, or when assistant text contains
a standalone `<tool_call>` line followed by a tool-like invocation such as
`grep(pattern)=...` or `read_file(ARG=...)`, or a named `<parameter name=...>`
tag. A match in prefetched stream data returns a typed 502; a later match drops
the malformed stream blocks and emits `response.failed`. Inline mentions remain
prose, and pending stream blocks stay within the existing chunk and byte limits.
This path is not alias routing and does not write Redis cooldowns.

Terminal agent-session errors use a dedicated structured writer that appends to
the normal `<environment>-error.jsonl` file under the same local intake
directory (`dev-error.jsonl` in dev and `prod-error.jsonl` in prod). Enable it
explicitly with `LITELLM_AAWM_AGENT_TERMINAL_ERROR_LOG_ENABLED=1` (or
`true`/`yes`/`on`). If that flag is unset, the writer defaults on when either
`LITELLM_AAWM_ERROR_LOG_DIR` is set or the generic sink is enabled via
`LITELLM_AAWM_ERROR_LOG_ENABLED=1`. Explicitly setting
`LITELLM_AAWM_AGENT_TERMINAL_ERROR_LOG_ENABLED=0` (or `false`/`no`/`off`)
disables terminal-agent intake even when the generic sink remains enabled.
Terminal agent rows honor the shared
`LITELLM_AAWM_ERROR_LOG_MAX_BYTES` ceiling (default `10485760` / 10 MiB when
unset or non-positive) and refuse an append when the projected encoded line
would cross that size. Malformed-tool rows use a separate ceiling via
`LITELLM_AAWM_MALFORMED_ERROR_LOG_MAX_BYTES` with the same 10 MiB default.
Neither writer truncates or rewrites existing intake to make room.

### Malformed and terminal intake disposition and health

Malformed and terminal append/persist operations return a
`RuntimeErrorIntakeDisposition` with one of these statuses: `written`,
`disabled`, `empty`, `saturated`, `serialization_failed`, or `write_failed`.
Existing truthiness checks remain compatible: only `written` is truthy.

- `records_attempted` counts submitted records even when intake is disabled or
  refused. `records_written` counts records fully appended and can be nonzero
  with `write_failed`, including after a partial batch or a
  metadata-normalization failure. `retryable` is classification metadata only;
  it does not mean the writer automatically retries.
- `get_runtime_error_intake_health()` returns a sanitized, in-process,
  process-lifetime snapshot with aggregate and per-sink attempted/written
  counts, per-sink status counts, and each sink's last disposition.
- `saturated`, `serialization_failed`, and `write_failed` emit sanitized
  warnings at most once per sink/status per 60 seconds. Warning text contains
  no paths, payloads, or exception text, and no intake failure escapes the
  request path.

When the proxy or provider-status sidecar runs as root inside a container, a
plain bind-mount append would create root-owned active intake files on the host.
After each successful append, the JSONL writers therefore make a best-effort
metadata repair:

- the file owner/group defaults to the owner/group of the mounted target
  directory;
- `LITELLM_AAWM_ERROR_LOG_FILE_UID` and
  `LITELLM_AAWM_ERROR_LOG_FILE_GID` can explicitly override that owner/group;
- file mode is left as created by the process umask unless
  `LITELLM_AAWM_ERROR_LOG_FILE_MODE` is set to an octal value such as `0640`.

Ownership or mode repair failures do not escape a client request or the sidecar
scan loop. For malformed and terminal writers, an already appended row remains
counted in `records_written`; the disposition is `write_failed`, and sanitized
process health and warning telemetry expose the failure.

### Repo-local `.analysis` mounts for non-root sidecars

Some non-root third-party containers (for example Langfuse `web` and `worker`)
append runtime JSONL through the AAWM container wrapper with
`AAWM_ERROR_JSONL_DIR=/aawm-analysis`, bind-mounting this repo's `.analysis`
directory at `/aawm-analysis`. The mount must be writable by the container's
effective user or one of its groups, not only by the host checkout owner.
Root-owned LiteLLM metadata repair does not apply to these wrapper paths.

On hosts where the container user has supplemental group id `1000` (common when
the process runs as a fixed non-root uid with gid `1000` in the image), the
host `.analysis` directory typically needs group-write permission (for example
mode `2775` or `775` with group matching that supplemental gid) so append and
create of `<container-name>-error.jsonl` succeed.

Verify with an in-container probe: a non-destructive write test under
`/aawm-analysis`, or confirming the wrapper can open the intended `*-error.jsonl`
without `permission denied` in container logs.

## JSONL intake shape

The sink writes append-safe newline-delimited JSON. Each line is one complete
JSON object, so repeated runtime failures can be appended without rewriting the
file.

`malformed-error.jsonl` follows the same append-only JSONL convention, with one
row per detected malformed tool call. Rows include route/session identity
fields such as `provider`, `model`, `model_alias`, `route_family`, `endpoint`,
`upstream_url`, `repository`, `agent_name`, `agent_id`, `session_id`,
`trace_id`, and `litellm_call_id`, plus the bounded
`malformed_tool_call_text` or `malformed_tool_call_payload` that triggered the
detection. The text detector treats literal tool-call transcript blocks, such
as `composer_call` markers or `Tool label:` / `Input payload:` output, as
malformed when they appear in an assistant final response instead of an
executable tool call. Individual text and payload fields are truncated to
bounded previews, including string-style `message.content` and list-style
`message.content[].text` Responses outputs.

Malformed-tool intake bounds:

- `LITELLM_AAWM_MALFORMED_ERROR_LOG_MAX_ITEMS` defaults to `8`.
  `persist_malformed_tool_call_detection()` always applies this per-response
  evidence bound, and configured or direct-call values are hard-clamped to `64`.
- Multi-evidence responses are encoded and appended under one lock/file open
  through `append_malformed_tool_call_detections()`, rather than one filesystem
  cycle per evidence item.
- `LITELLM_AAWM_MALFORMED_ERROR_LOG_MAX_BYTES` defaults to 10 MiB. The entire
  pending batch is refused when it would cross the ceiling, preserving existing
  unresolved rows.
- Async request paths use
  `schedule_persist_malformed_tool_call_detection()`, which schedules
  `asyncio.to_thread(...)`; synchronous callers persist inline.

When literal tool-call blocks match the explicit Grok repair pattern and their
arguments validate against the advertised tool schema, LiteLLM repairs them into
executable `function_call` items instead of immediately logging a malformed
tool-call failure. The repair also strips provider tool-end markers such as
`<|tool_call_end|>` and fullwidth Grok marker variants before emitting the tool
call, so repaired rows no longer emit
`aawm_auto_agent_malformed_tool_call_text`.

Each event should include at least:

- `schema_version`
- `environment`
- `observed_at`
- `logger`
- `level`
- `message`
- `traceback`, `traceback_text`, and `traceback_lines`
- `raw_text` with the original redacted error text
- `fingerprint` for grouping repeated failures
- `context` with route/provider metadata when available

Practical `context` fields to inspect are:

- `source`
- `container`
- `endpoint`
- `upstream_url`
- `provider`
- `model`
- `model_alias`
- `route_family`
- `status_code`
- `trace_id`
- `litellm_call_id`
- `callback_name`
- `callback_phase`
- `handler_branch`
- `langfuse_failure_class`
- `langfuse_sdk_emitter`, `langfuse_sdk_emitter_line`,
  `langfuse_sdk_exception_type`, `langfuse_sdk_exception_frame`, and
  `langfuse_sdk_exception_line`
- `langfuse_ingestion_state`, `langfuse_ingestion_queue_depth`,
  `langfuse_ingestion_oldest_age_seconds`, and `langfuse_process_pid`
- `event_type`
- `worker_timeout_seconds`
- `queue_depth`
- `queue_maxsize`
- `coroutine_name`
- `worker_delivery_state`
- `aawm_passthrough_inbound_content_type`
- `aawm_passthrough_stream_read_timeout_seconds`
- `aawm_passthrough_stream_read_timeout_source` (either `compatibility_default` or `AAWM_PASSTHROUGH_STREAM_READ_TIMEOUT_SECONDS`)
- `aawm_passthrough_connect_timeout_seconds`
- `aawm_passthrough_write_timeout_seconds`
- `aawm_passthrough_pool_timeout_seconds`
- `aawm_passthrough_json_egress_content_type_removed`
- `aawm_passthrough_json_egress_content_type_removed_value`
- `aawm_passthrough_body_container_type`
- `aawm_passthrough_body_top_level_keys`
- `aawm_passthrough_input_container_type`
- `aawm_passthrough_input_item_count`
- `aawm_passthrough_input_item_type_counts`
- `aawm_passthrough_tool_count`
- `aawm_passthrough_tool_type_counts`
- `aawm_passthrough_request_shape_error_class`
- `aawm_passthrough_request_shape_error_message_class`
- `aawm_passthrough_request_shape_error_body_preview`
- `aawm_passthrough_request_shape_summary`
- `aawm_passthrough_request_shape_fingerprint`
- `aawm_passthrough_request_shape_error_fingerprint`
- `grok_side_channel`
- `grok_side_channel_endpoint_type`
- `grok_side_channel_endpoint_path_template`
- `grok_side_channel_request_content_type`
- `grok_side_channel_request_body_byte_length`
- `grok_side_channel_request_body_digest_source`
- `grok_side_channel_request_json_container_type`
- `grok_side_channel_request_array_length`
- `aiohttp_owner_kind`
- `aiohttp_creation_site`
- `aiohttp_litellm_owns_session`
- `aiohttp_session_id`
- `aiohttp_connector_id`
- `aiohttp_event_loop_id`
- `aiohttp_pid`
- `aiohttp_container_hostname`
- `aiohttp_context_keys`
- `aiohttp_context_resource`

Sidecar anomaly intake lines share the `<environment>-error.jsonl` path and
JSONL line format but use a different event shape and write policy. Each
detected anomaly class is represented with `event=aawm_observability_anomaly`.
Standing identical classes are not re-appended every hour; material changes
append a fresh durable line rather than rewriting the shared file. Practical
fields to inspect are:

- `anomaly_class`
- `anomaly_source`
- `lookback_hours`
- `row_count`
- `expected`
- `examples`
- `recommended_todo`
- `cleanup_requirement`

## Asyncio aiohttp lifecycle attribution

When the asyncio loop emits a non-exception context that includes an aiohttp
`client_session` or connector, LiteLLM logs the row as an `ERROR` level runtime
intake row with safe lifecycle-attribution fields in `context`.

LiteLLM-owned aiohttp sessions are tagged when they are created or provided to
the custom aiohttp handler. If a warning arrives for an untagged resource, the
row still records `aiohttp_owner_kind=unattributed` plus the resource id, pid,
hostname, loop-context keys, and whether the loop context named a
`client_session` or `connector`. This makes future leak attribution possible
without guessing ownership for older or third-party sessions.

Observed session fields are:

- `aiohttp_owner_kind`
- `aiohttp_creation_site`
- `aiohttp_litellm_owns_session`
- `aiohttp_session_id`
- `aiohttp_connector_id`
- `aiohttp_event_loop_id`
- `aiohttp_pid`
- `aiohttp_container_hostname`
- `aiohttp_context_keys` (the names of keys present in the loop context)
- `aiohttp_context_resource` (`client_session` or `connector`)

These lifecycle rows intentionally omit prompt text, headers, credentials,
connector internals, and raw tracebacks when no exception object is present.



## Pass-through Responses request-shape 422 instrumentation

When `/openai_passthrough/responses` returns HTTP `422` because the upstream
could not deserialize the provider-bound JSON body (for example `ModelInput` or
unknown tool/input variant errors), LiteLLM classifies the failure as
`failure_kind=request_shape_deserialization_failed` and adds sanitized
request-shape fields to the runtime error JSONL `context`.

The instrumentation is detection-only for the request body: LiteLLM still
returns the upstream `422` to the caller and does not retry or rewrite the
request body on this path. When the failure is tied to an AAWM alias or carries
agent/dispatch identity, the same classification also emits a structured
terminal-agent JSONL row (see `Terminal agent error JSONL intake` below) with
bounded request-shape fields and agent/session correlation when available.
Unattributed direct Responses `422` requests keep normal failure-hook handling
but do not create terminal-agent intake.

Recorded fields include:

- `aawm_passthrough_request_shape_error_class`
- `aawm_passthrough_request_shape_error_message_class` such as
  `model_input_deserialization_failed`, `unsupported_variant_deserialization_failed`,
  or `generic_deserialization_failed`
- `aawm_passthrough_request_shape_error_body_preview` (bounded upstream error text)
- `aawm_passthrough_request_shape_summary` (container/top-level keys, input/tool counts)
- `aawm_passthrough_input_item_shape_samples` (bounded head/tail samples containing
  only item index, container type, item type, and sorted key names)
- `aawm_passthrough_request_shape_fingerprint` (stable grouping key for request shape)
- `aawm_passthrough_request_shape_error_fingerprint` (stable grouping key for error class)

These records intentionally omit raw request bodies, prompts, tool arguments,
authorization headers, and API keys. Use the fingerprints to group repeated
same-profile worker dispatch failures before starting a payload rewrite or route
fix.

These records summarize telemetry consistency findings from recent database rows.
They are not traceback-style LiteLLM runtime failures and may omit logger,
level, traceback, and `context` fields that proxy error mirroring normally
includes.

Pass-through upstream failures populate this context from safe route metadata.
For both main pass-through exceptions and streaming chunk-processor exceptions,
the error record should include endpoint, upstream URL without query secrets,
provider, selected/requested model label, model alias, route family, status
code when available, trace id, and LiteLLM call id. The pass-through sink
intentionally omits raw request bodies, response bodies, headers, prompts, and
credentials.

For JSON pass-through egress, LiteLLM removes any inbound `content-type` header
before calling `httpx` with `json=...`, allowing `httpx` to set the correct JSON
content type for the serialized provider-bound body. This normalization is
limited to JSON egress. Raw-body passthrough and multipart forwarding preserve
or rebuild their own content-type handling as appropriate. When JSON egress
removes an inbound content type, the runtime error JSONL context records only
safe shape metadata such as the removed content-type value, provider-bound
top-level keys, input container type/counts, and tool type counts. It must not
record raw prompts, tool arguments, request bodies, credentials, or concrete
session identifiers.

Pass-through `httpx.TimeoutException` failures during upstream setup are
reported as status code `504` so alias wrappers can classify them as upstream
timeouts. Pre-first-byte `httpx.ConnectError` failures, including DNS
resolution failures, are retried on the same schedule and reported as status
code `503` if the retry budget is exhausted. Midstream streaming timeouts are
logged with the same safe context but without exception traceback once response
bytes have already been emitted. They remain terminal because the response has
already started and the request cannot be safely replayed.

## Pass-through hidden upstream retry

AAWM pass-through routes use a fixed hidden retry schedule for retry-safe
upstream failures before the first response byte is returned to the client. The
schedule is `5s, 15s, 30s, 60s, 120s` and applies to upstream
`408`/`500`/`502`/`503`/`504`/`529` statuses plus pre-first-byte transport
connectivity failures such as DNS resolution errors and request timeouts.

For alpha OpenAI/Codex `/openai_passthrough/responses` actual capacity errors,
the specialized policy instead gives each request one request-wide two-hour
budget, with waits of `15s, 30s, 60s, 120s, 240s, 240s, ...`. This does not
change the general hidden-retry policy elsewhere. Before the response is
committed, an upstream `response.failed` is included in this capacity path;
there is no replay of substantive or committed output and no unsafe
continuation. Cancellation or client disconnect stops the retry. Quota,
authentication, and non-capacity failures are excluded. A successful
same-upstream request on another worker can wake waiting requests, and expiry
reports a truthful `Retry-After`.

Complete SSE frames containing only blank lines or colon-led comments do not
commit a Responses attempt. They retain the existing byte, event, and prefix
bounds and are forwarded with a successful stream. A later precommit capacity
failure can therefore use the existing retry policy. Empty `data:` payloads,
malformed frames, and unknown application events remain conservative; this does
not relax output, tool-execution, or account replay guards.

Terminal diagnostics retain the first commitment cause in
`replay_commitment_reason` and `replay_commitment_event_type`. The bounded
`replay_rejected_field` and `replay_rejection_reason` fields distinguish
malformed frames, missing event types, and unsupported application events from
rejected lifecycle fields. Known `response.metadata` events retain their name
for diagnosis and still commit the attempt. These fields contain fixed labels
and safe field paths, without raw payloads or unknown event names.

Generated Codex collaboration output rejections include
`policy_failure_reason` in terminal error intake. The field contains a bounded
label from local validation, such as `invalid_envelope`. The client continues
to receive the existing policy error code and shape.

`429` rate-limit responses are not hidden-retried. They should surface to the
client with available retry/reset metadata so alias selection and quota
observation can make the next decision without burning extra quota. Expected
provider `429` responses are logged at warning level and still run failure
callbacks with sanitized context, but they do not create active
`.analysis/*-error.jsonl` exception-intake rows unless a separate callback or
logging failure occurs.

### Direct OpenCode Zen capacity failures and access visibility

Direct OpenCode Zen capacity, free-usage, and rate-limit failures are translated
to client-visible HTTP `429` responses. D1-573-compatible access visibility
still applies: failed direct OpenCode requests, including translated `429`
responses, remain visible in the AAWM route access log. Only successful,
recognized probes are suppressible. A failed probe or direct request must not
be hidden because its status was translated.

The direct `429` presentation is bounded and sanitized. A valid bounded numeric
upstream `Retry-After` may be preserved as a sanitized `Retry-After` header; the
client-facing error must not include raw provider response bodies,
credentials, account identifiers, or tracebacks. After the first stream event,
the equivalent failure is a bounded terminal stream event, with the same
redaction requirements. Alias candidate routes retain their own fallback,
cooldown, and candidate-unavailable logging semantics rather than adopting the
direct-route presentation.

### Direct Alibaba and Z.AI provider failures

Direct Alibaba Token Plan and Z.AI Coding Plan adapter routes translate the
mapped `litellm` provider failures that `openai_proxy_route` does not catch.
Without this boundary, a provider 429 or transport failure escapes to Hypercorn
as `Error in ASGI Framework`, the client receives a statusless 500, and the
history row loses its status. The boundary preserves the upstream class.

A provider 429 stays a 429. Alibaba keeps the ALI-032 split: only the structured
upstream `error.code == "insufficient_quota"` reports quota exhaustion, and every
other 429 reports a generic rate limit. Z.AI reports a generic rate limit; its
business codes and reset-after metadata stay on the exception for alias
selection and quota observation. A mapped `litellm.Timeout` becomes 504. A
mapped `litellm.InternalServerError` or `litellm.APIConnectionError` becomes 502
with the neutral `upstream_error` class: the former means the provider replied
with a 5xx, which does not establish a connection failure. Each translated
error carries `attempted_provider_call` and `provider_returned` so downstream
route logging and failure classification see the same provider evidence as the
original exception.

`provider_returned` is stamped only by the adapter's `handle_exception` hook,
which walks the exception chain and accepts a 4xx/5xx response addressed to that
adapter's real upstream endpoint. LiteLLM's mapped exception carries its own
synthetic Vertex AI response on `.response`; the real provider response survives
only on `__cause__`/`__context__`, and a synthetic response never counts as a
provider return. The client-facing message is fixed and sanitized, and never
includes the raw provider body. Stream and nonstream requests take the same
boundary. Only these mapped classes are translated; other exceptions keep their
existing behavior.

The direct Grok billing passthrough endpoint has one additional degraded
telemetry class. When `/grok/v1/billing` receives the known upstream `400`
timeout/cancel body (`The operation was cancelled` / `Timeout expired`), the
proxy logs a warning with `failure_kind=degraded_grok_billing_timeout` and does
not create traceback-style active error intake. Unexpected Grok billing `400`
bodies, auth failures, and provider `429` responses remain visible through
their normal failure paths.

The retry wrapper intentionally stops at the pre-first-byte boundary. Once a
streaming response has been handed to the client, midstream failures remain
terminal for that stream and are recorded through the streaming error context
path instead of replaying the request.

Adapted Responses streams validate successful terminal payloads before sending
them. After HTTP headers are committed, a rejected terminal becomes a
`response.failed` event followed by `[DONE]`, not an HTTP exception or a retry.
The rejected success terminal is not forwarded or counted as a completed turn.
Tool-only chat completions with absent message text retain their tool calls
without inventing a message containing `output_text.text: null`.

Post-first-byte upstream read timeouts also emit an explicit terminal stream
event to the client after any bytes already forwarded. The proxy preserves the
partial stream, appends a route-family-specific terminal failure chunk, and does
not pass the partial byte stream through the normal success-callback pipeline.
It records `failure_kind=streaming_upstream_read_timeout`,
`stream_failure_stage=stream_interrupted_after_first_byte`,
`stream_hidden_retry_safe=false`, and stream progress counters in both runtime
error intake and `litellm_params.metadata`. AAWM route status/rollup surfaces
the interruption as `Status: Failed` instead of leaving the turn looking
successful.

Any runtime path that emits a traceback is active error intake, independent of
the logger level that produced it. Expected degraded states should avoid
`exc_info=True` and write structured degraded-provider metadata instead. If a
`WARNING` or ASGI path still emits a traceback, it should be captured in the
environment's `*-error.jsonl` intake or changed so the traceback is no longer
emitted for expected behavior.

Routes with their own retry, cooldown, or alias-candidate progression set
`caller_managed_hidden_retry=True` so the shared pass-through wrapper does not
double retry. This includes OpenRouter adapter calls, Codex/auto-agent candidate
probes, Cursor lifecycle calls, and Grok
session side-channel mutation routes.

Alias candidate probes also pass their caller-managed transient upstream status
set into the pass-through layer. For current AAWM Codex/Anthropic alias probes,
upstream `408`/`500`/`502`/`503`/`504`/`529` responses are owned by alias candidate
progression, not by generic pass-through exception intake. The pass-through
layer preserves the upstream status for the alias wrapper, skips generic
traceback-style `.analysis/*-error.jsonl` emission for those handled statuses,
and lets the alias layer record candidate failure, cooldown, skipped candidates,
and final redispatch/no-candidate metadata. Direct non-probe routes still use
their normal logging behavior for exhausted transient upstream failures.

Alias route failure logging uses one canonical warning by default: the route
status line written through the AAWM route access logger (for example
`Status: Cooling Down` / `Failed` / `Exhausted`). Rollup buckets still record
zero-turn status updates for the same failure. Terminal no-candidate and
pre-attempt terminal warnings additionally emit one sanitized
`AAWM_ALIAS_ROUTE: terminal warning` line by default even when both JSON flags
are off; it carries bounded alias/status fields only (no session identities,
candidate inventories, or upstream error text). Full structured
`AAWM_ALIAS_ROUTE` JSON audit lines are investigation-only and require
`AAWM_ALIAS_ROUTE_VERBOSE_JSON=1` (also accepts `true`, `yes`, `debug`, or
`verbose`). Healthy alias selection events remain suppressed unless
`AAWM_ALIAS_ROUTE_LOG_HEALTHY=1`.

The same flag controls healthy `AAWM_OPENAI_FINAL_SEND_BINDING` console logs
(`validated`, `reserved`, and `transport_returned`) and healthy
`AAWM_XAI_DEFERRED_STREAM` console logs (validator-pass / iterator-progress
phases such as `validator_decision` with `validation_ok=true`, and
completed-valid post-terminal ASGI cancel:
`iterator_cancelled` / `stream_response_cancelled` /
`finalize_enter` with `requested_success=false` after
`terminal_status=completed`). Rejection, transport failure, renewal
failure, validation failure, mid-stream cancel, and other deferred-stream
failure phases remain enabled; observation persistence is unchanged. The
deferred-lease wrapper resolves a held-lease cancellation as success only
before the first finalization task, without a known renewal error, after
completed valid validation with terminal status `completed`; terminal delivery
and iterator EOF retain their own success decisions. Cancellation before that
valid completed terminal remains an ownership failure.

Ownership renewal and finalization errors before ASGI headers retain their
structured HTTP rejection. After headers and before terminal delivery, the
proxy emits one `response.failed` terminal through the Responses wire
coordinator. After delivery, cleanup still runs once. The proxy records a
failed lease mutation separately in deferred-stream observations and wire
metadata. It preserves the delivered completion without replay or a second
terminal event.

`provider_terminal_error` and `candidate_unavailable` alias cooldowns are
durable per-candidate cooldowns because those outcomes are reusable across
requests. They prevent repeated retry/log spam for the same terminal or
unavailable candidate until the cooldown expires. Provider-attributed transient
upstream `408`/`500`/`502`/`503`/`504`/`529` failures use fresh replay-safe
failover as finite, request-local containment. They do not create a durable
provider-wide cooldown. Direct routes retain their direct behavior, while
stateful or continuation requests preserve affinity and do not migrate provider
state across candidates. Client-origin, deterministic, safety-policy, and
cancellation failures are not provider evidence and do not advance evidence or
this failover classification.

Native Grok 4.5 is the exception for generic candidate-availability probe
failures: `aawm_codex_auto_agent_candidate_unavailable` does not create a timed
cooldown for that live route. Explicit usage, quota, rate-limit, or capacity
signals still use the normal cooldown and fallback path.

The literal OpenRouter error code
`free-models-per-day-high-balance` is classified as OpenRouter-only
`usage_limit_reached`. It applies exact candidate-scoped cooldown and failover
for the OpenRouter candidate; it does not create or modify direct-provider
quota state.

`malformed_tool_call_text` is also a durable per-candidate cooldown path. For
non-spark candidates it resolves to a 30-minute cooldown; Spark candidates keep
their existing five-minute durable override for this failure class.

Successful or exhausted hidden retries add bounded metadata under
`litellm_params.metadata`, including
`aawm_passthrough_hidden_retry_attempts`,
`aawm_passthrough_hidden_retry_count`,
`aawm_passthrough_hidden_retry_final_outcome`, and, for transport failures,
`aawm_passthrough_hidden_retry_failure_classification`. These fields contain
attempt numbers, status/failure class, and wait seconds only; they must not
contain raw request bodies, response bodies, headers, prompts, tool arguments,
or credentials.

When a hidden retry budget is exhausted, the runtime error JSONL context uses
`failure_kind=transient_provider_connectivity` for DNS/connectivity failures
and `failure_kind=expected_upstream_capacity_or_internal` for retryable upstream
HTTP capacity/internal statuses. This keeps active error intake visible while
making the expected transient class machine-readable.

Intermediate hidden-retry attempts are progress events, not terminal runtime
failures, and are logged at `INFO`. When all attempts are exhausted for an
expected capacity, internal, timeout, or connectivity failure, the final
pass-through error remains visible at `ERROR` but is logged as a concise
terminal upstream failure instead of a repeated internal traceback. The JSONL
context includes `failure_kind`, `hidden_retry_final_outcome`,
`hidden_retry_failure_classification`, and `hidden_retry_count` so operators can
distinguish retry exhaustion from unexpected LiteLLM exceptions.

Grok session side-channel failures keep their 401/404 responses visible instead
of retrying or suppressing them. Their runtime error JSONL context copies only
safe scalar side-channel descriptors from passthrough metadata, such as
`grok_side_channel`, `grok_side_channel_endpoint_type`,
`grok_side_channel_endpoint_path_template`,
`grok_side_channel_request_content_type`,
`grok_side_channel_request_body_byte_length`,
`grok_side_channel_request_body_digest_source`,
`grok_side_channel_request_json_container_type`, and
`grok_side_channel_request_array_length`. It deliberately omits raw body values,
body digests, top-level key maps, auth headers, credential payloads, and concrete
session ids so stale-session and no-auth-context errors remain diagnosable
without leaking client state.

When `grok_side_channel_endpoint_path_template` is available, generic
`endpoint` and `upstream_url` values in JSONL context use the template path
instead of the concrete Grok session URL. For example, a failed
`/grok/v1/sessions/<id>/signals` request records
`/grok/v1/sessions/{session_id}/signals` and
`https://cli-chat-proxy.grok.com/v1/sessions/{session_id}/signals`.

Known Grok Build `/signals` auth-context `401` responses are a
separate degraded telemetry class. When the upstream body contains all of:
`Invalid or expired credentials`, `x_xai_token_auth=xai-grok-cli`, and
`no auth context`, LiteLLM still returns the upstream `401` to the client but
logs a warning with `failure_kind=degraded_grok_signals_auth_context` instead of
emitting traceback-style active error intake. This is intentional operational
policy: the side-channel call is often stale or missing native Grok CLI auth
context and should not keep reopening `.analysis/*-error.jsonl` for the same
fingerprint.

Known stale Grok Build `/sessions/{session_id}/replicas/update` `404` responses
with upstream body `{"error":"Session not found or not owned"}` are also treated
as degraded side-channel telemetry. LiteLLM still returns the upstream `404` to
the client, but logs a warning with
`failure_kind=degraded_grok_replicas_update_not_owned` instead of emitting
traceback-style active error intake.

Grok/xAI CLI passthrough `403` responses whose upstream body contains
`personal-team-blocked:spending-limit` are treated as upstream account quota
exhaustion, not generic permission failures. LiteLLM preserves the upstream `403`
response for callers, logs a warning with
`failure_kind=upstream_grok_account_quota_exhaustion`, and avoids repeated full
traceback logging for this known account-limit class. Unrelated Grok `403` bodies
still use the normal failure logging path.

Grok/xAI CLI passthrough `402` responses whose upstream body is exactly
`{"error":"Grok Build usage balance exhausted"}` (or equivalent JSON with that
error string) are treated the same way: upstream account/provider quota exhaustion
for xAI passthrough targets only. LiteLLM preserves the upstream `402` for callers,
logs a warning with `failure_kind=upstream_grok_account_quota_exhaustion` without a
traceback, and does not emit active `.analysis/*-error.jsonl` intake for this known
quota shape. Unrelated Grok `402` bodies still use the normal failure logging path.
For model-alias routes, both known Grok account-exhaustion responses are
classified as retryable provider/account quota exhaustion. Native Grok and
managed xAI OAuth use separate account-safe lane identities. The affected lane
gets a five-minute in-memory and Redis cooldown, remaining candidates on that
same lane are skipped, and a fresh request advances immediately to the next
independent candidate when one is available. Stateful continuations never
switch providers; they return `redispatch_required` with attempt metadata
including `error_status_code`, `failure_class`, `error_tokens`, and the lane
identity. LiteLLM does not hold the request or retry in the background until a
weekly limit resets.

Unexpected `/signals` `401` bodies, unexpected `/replicas/update` `404` bodies,
other Grok side-channel `401`/`404` failures, and any data-bearing side-channel
error that does not match a known degraded shape still use the normal failure
logging path and remain visible for triage.

When the Langfuse SDK background ingestion consumer emits its generic support
message (`Unexpected error occurred. Please check your request and contact
support: https://langfuse.com/support.`), LiteLLM keeps the original message and
adds structured context for triage:

- `source=langfuse_sdk`
- `callback_name=langfuse`
- `callback_phase=sdk_background_ingestion_upload`
- `langfuse_failure_class=langfuse_sdk_background_ingestion_upload_failure`
- `failure_kind=degraded_langfuse_sdk_background_ingestion`
- `langfuse_sdk_emitter` (`module.function`) and
  `langfuse_sdk_emitter_line` identify the SDK log call site without file paths
- when exception context is available, `langfuse_sdk_exception_type`,
  `langfuse_sdk_exception_frame` (`module.function`), and
  `langfuse_sdk_exception_line` identify the exception type and nearest SDK
  frame
- `langfuse_payload_size_state` when recent enqueue audit context is available
- compact payload-size fields such as `langfuse_total_size_bytes`,
  `langfuse_max_event_size_bytes`, `langfuse_generation_id`, and
  `langfuse_call_type`
- `recommended_operator_action` with an operator-facing diagnostic hint

These provenance fields are bounded code labels and line numbers. They do not
include exception text, file paths, raw traceback, locals, or payload. They are
excluded from error fingerprints and support-string coalescing identity.

Treat that class as telemetry-only degradation. Client requests should not fail
because of this callback error. Check Langfuse web/worker/blob-storage logs near
the same timestamp and use `langfuse_payload_size_state` to distinguish
near-limit, over-limit-before-enqueue, fit-failed-before-enqueue, and
enqueued-but-sdk-failed cases.

A `pending_backlog_sample` shows aggregate SDK queue state while timestamped
items remain pending. It does not identify queue members or show whether those
items later reached batch upload or remote storage.

Repeated Langfuse SDK support-string rows with the same active error fingerprint
and stable Langfuse context (trace/generation/payload-state fields) are
coalesced in `AawmErrorLogFileHandler` for a bounded TTL. The first row is
always written to `*-error.jsonl`; duplicates inside the TTL are suppressed.
Non-Langfuse `ERROR` rows are unaffected.

Configure the TTL with
`LITELLM_AAWM_ERROR_LOG_LANGFUSE_SUPPORT_STRING_COALESCE_TTL_SECONDS`. The
default is `300` seconds.


When the async logging worker times out or fails while delivering a queued
callback coroutine, the JSONL record uses `source=logging_worker`. The
`callback_name` and `callback_phase` fields identify the active callback or
phase when known, while `event_type`, `coroutine_name`,
`worker_timeout_seconds`, `queue_depth`, `queue_maxsize`, and
`worker_delivery_state` describe the worker state. These diagnostics are
bounded scalar fields only; the worker metadata path must not include prompts,
headers, request or response bodies, tool arguments, OAuth tokens, API keys, or
raw metadata blobs.

Treat `worker_delivery_state=timed_out` as degraded telemetry. It should make
the successful provider response fail only if a separate client-facing path
already failed. Use the callback fields to decide whether the timeout belongs
to Langfuse, session history, another built-in callback, or a custom logger.

Use the structured fields to group and triage failures, but keep
`.analysis/todo.md` as the source of truth for active work.

## Schema-rejection diagnostics

AAWM alias attempt records, route-audit events, terminal-audit events, and
terminal-agent JSONL `context` can carry the same stable `schema_rejection`
mapping when structured local or upstream evidence identifies a request or tool
schema rejection. The mapping contains:

- route identity: `provider` and `route_family`;
- bounded classification: `stage`, `reason`, `category`, `object_type`, and
  `safe_keys`;
- optional bounded positions: `item_index` and `tool_index`;
- sanitized upstream identity: `upstream_status`, `upstream_error_class`, and
  `upstream_error_code`, when available;
- optional `field_path` and `schema_category`. Field paths contain only
  allowlisted dotted/indexed structural segments; sensitive, UUID, long-hex,
  and other opaque segments are rejected.

The diagnostic excludes raw prompts, tool descriptions, tool arguments and
outputs, credentials, opaque identifiers, complete schemas, request or response
bodies, and unrestricted exception or provider text. Structured validation
details such as raw messages, input values, and validation context are also not
serialized.

`schema_rejection` is supplemental evidence and does not erase a meaningful
failure identity. Existing specific failure classes and error codes remain
authoritative. If the failure class or code is absent or generic
(`provider_terminal_error` or `unclassified`), that component is recorded as
`schema_rejection`.

This mapping is observability-only. It does not change request validation,
candidate routing, replay-safety decisions, retries or cooldown behavior, or
provider and terms-of-service boundaries.

## Terminal agent error JSONL intake

Some pass-through and AAWM alias failures terminate a spawned agent session
before useful work or a final response. Those outcomes can write structured
rows through `litellm.proxy.aawm_runtime_error_logging.persist_agent_terminal_error`
into `.analysis/<environment>-error.jsonl` under the configured error-log
directory, using the shared AAWM error-log environment resolver.

This path is best-effort local intake only. It does not replace
`.analysis/todo.md` as the durable queue, and it does not claim durable
`session_history` persistence for terminal-agent rows. Alias routing may still
emit separate audit/route events; those are distinct from this JSONL intake.

### Enablement and size control

- Opt-in flag: `LITELLM_AAWM_AGENT_TERMINAL_ERROR_LOG_ENABLED`
  - explicit truthy values: `1`, `true`, `yes`, `on`
  - explicit falsy values disable the writer even if the generic error sink is on
- Default when the flag is unset:
  - enabled if `LITELLM_AAWM_ERROR_LOG_DIR` is set, or
  - enabled if `LITELLM_AAWM_ERROR_LOG_ENABLED` is truthy
  - otherwise disabled
- Directory resolution reuses `_get_aawm_error_log_dir()` and falls back to the
  process working directory's `.analysis`
- Shared max-bytes control: `LITELLM_AAWM_ERROR_LOG_MAX_BYTES`
  - when unset or non-positive, appends continue without a file-size ceiling
  - when set to a positive integer, terminal-agent appends stop once
    the active `<environment>-error.jsonl` file reaches that size
- Ownership/mode repair after append reuses the same
  `LITELLM_AAWM_ERROR_LOG_FILE_UID` / `GID` / `MODE` helpers as the generic sink
- Append failures are swallowed; terminal intake must never fail the client
  request

### JSONL fields and semantics

Each terminal-agent row is one append-only JSON object. Top-level fields include:

- `schema_version` (currently `1`)
- `observed_at` (UTC ISO timestamp)
- `environment` (from the shared AAWM error-log environment resolver)
- `logger` = `litellm.proxy.agent_terminal`
- `level` = `ERROR`
- `message` = `Agent terminal error: <failure_kind>`
- `traceback`, `traceback_text`, `traceback_lines`, `raw_text` (structured
  terminal rows leave these empty/null; they are not traceback dumps)
- `fingerprint` for stable grouping of repeated failure classes
- `failure_kind` and `error_code`
- `status_code` (HTTP status reported for the terminal outcome, when known)
- correlation identity: `agent_id`, `session_id`, `litellm_call_id`
- terminal semantics:
  - `terminal_outcome` — why the attempt ended (for example
    `request_rejected`, `agent_session_terminated`,
    `malformed_tool_call_rejected`)
  - `fallback_result` — what same-request fallback produced (for example
    `none`, `no_candidate_available`)
  - `redispatch_required` — whether the client/orchestrator should redispatch
    rather than treat the session as permanently killed by this row alone
  - `agent_session_killed` — whether this outcome terminated the agent session
- `context` — bounded nested metadata used for triage

### Default terminal `ERROR` contract

Every structured terminal-agent response emits one sanitized default `ERROR`
line prefixed `AAWM_TERMINAL_ERROR`, independent of
`AAWM_ALIAS_ROUTE_VERBOSE_JSON` and `AAWM_ALIAS_ROUTE_LOG_HEALTHY`. Its bounded
diagnostics are limited to endpoint and alias labels, selected
provider/model/route, event and failure classification, status and attempt
counts, terminal/fallback state, attempted-provider and redispatch booleans,
and a hashed correlation identifier.

Nested and wrapped paths share the `aawm_terminal_error_emitted` marker.
Session-owner rejection forwards the direct emitter's marker to its pre-attempt
audit path, including when the marker is separate from request state. The first
successful emission sets the marker and later attempts are suppressed, so one
structured terminal response produces one default line. Durable alias-audit,
route rollup and `session_history` persistence remain separate and continue
after the operator line is suppressed.

The fields come from an explicit allowlist, with secret redaction and bounded
text lengths. Credentials, OAuth/API keys, authorization headers, raw request
or response bodies, prompts, tool arguments or results, provider error text,
and encrypted continuation or reasoning content are excluded. Correlation,
session, request, and trace identifiers are not emitted raw; the default
`ERROR` line uses `sha256:<16 hex>` instead.

Useful `context` identity and attempt fields (when available):

- route/provider: `source`, `container`, `endpoint` /
  `incoming_endpoint`, `upstream_url`, `outgoing_target`, `provider`, `model`,
  `model_alias` / `alias_model`, `alias_family`, `route_family`, `status_code` /
  `error_status_code`
- failure classification: `failure_kind`, `failure_class`, `error_code`,
  `event_type`, `candidate_status`, `failure_phase`, `attempted_provider_call`
- provider failure provenance: `provider_status_code` for an observed HTTP
  response from the provider, `adapter_status_code` for the status carried by
  the adapter before alias terminalization, and `failure_source`,
  `failure_origin` and `provider_failure_class` for attribution and
  classification. Join to the alias audit by `litellm_call_id` and the
  recorded attempt number or index.
- agent/session correlation: `repository`, `tenant_id`, `agent_name`,
  `agent_id`, `agent_role`, `agent_profile`, `thread_source`, `session_id`,
  `thread_id`, `trace_id`, `litellm_call_id`, `dispatch_id`,
  `redispatch_ordinal`
- attempt sequence: `attempt_count`, `attempts`, `candidate_count`,
  `candidates`, plus hidden-retry scalars such as
  `hidden_retry_final_outcome`, `hidden_retry_failure_classification`,
  `hidden_retry_count` when the failure exhausted hidden retries.
  `attempt_count` counts only provider-call starts, meaning an actual HTTP/SDK
  provider callback began; outcomes that fail before provider egress are
  recorded as skips and do not increment `attempt_count`.
- cooldown diagnostics when present: `cooldown_scope`, `cooldown_state_source`
- activity/status summaries: `terminal_activity_status`,
  `actual_prior_tool_activity_summary`
- bounded/redacted request-shape fields for Responses `422` killers:
  `aawm_passthrough_request_shape_summary`,
  `aawm_passthrough_request_shape_fingerprint`,
  `aawm_passthrough_request_shape_error_class`,
  `aawm_passthrough_request_shape_error_message_class`,
  `aawm_passthrough_request_shape_error_body_preview`,
  `aawm_passthrough_request_shape_error_fingerprint`

String context values are secret-redacted and truncated (about 2 KiB). Nested
attempt, candidate, request-shape, and prior-activity structures are rebuilt
from explicit field allowlists; unknown nested fields such as messages, bodies,
headers, tool arguments, and provider response detail are dropped rather than
serialized. Lists are item-bounded before append. The fingerprint is a SHA-256
over a stable lowercased join of failure class tokens, status code, provider,
model alias, route family, endpoint, and the request-shape error fingerprint
when present. Use `fingerprint` to group repeated terminal classes without
losing per-row agent/session/call identity fields.

Common emission paths:

- Responses request-shape `422` (`failure_kind=request_shape_deserialization_failed`)
  from the pass-through exception path, with
  `terminal_outcome=request_rejected`, `fallback_result=none`, and
  `agent_session_killed=true` when an AAWM alias or agent/dispatch identity is
  present; unattributed direct `422` responses are not written to this sink
- AAWM alias no-candidate terminal outcomes
  (`failure_kind=agent_alias_no_candidate`) with
  `terminal_outcome=agent_session_terminated` and
  `fallback_result=no_candidate_available`
- Malformed tool-call detections continue to use
  `.analysis/malformed-error.jsonl` with the same terminal semantic fields
  (`terminal_outcome`, `fallback_result`, `redispatch_required`,
  `agent_session_killed`) for correlation. New rows expose the stable grouping
  hash as `fingerprint`; `failure_fingerprint` is retained as a compatibility
  alias.

### xAI `SAFETY_CHECK_TYPE_CYBER` handling for AAWM aliases

Grok/xAI upstream `403` bodies that include all of `permission-denied`,
`Content violates usage guidelines`, and `SAFETY_CHECK_TYPE_CYBER` are classified
as `safety_policy_denied`.

For managed AAWM aliases (`model_alias` starting with `aawm-`):

- intermediate candidate denials are request-local only
- the denied candidate is excluded for the remainder of the same request so
  alias routing can fall through to the next declared candidate
- LiteLLM does **not** set a durable Redis/model cooldown for this class
- the pass-through layer defers generic failure hooks and does **not** write an
  intermediate terminal-agent JSONL row while same-request fallback can still
  advance
- one terminal-agent JSONL row is written only if fallback exhausts every
  remaining candidate and the alias ends in a no-candidate / agent-session
  terminated outcome

This prevents safety denials from being misread as provider unavailability or
durable cooldown evidence while still creating investigation intake when the
denial actually kills the agent session.

### Direct / non-alias `403` behavior

Direct Grok/xAI routes and non-AAWM aliases keep normal terminal failure
handling for the same `SAFETY_CHECK_TYPE_CYBER` body:

- generic pass-through failure logging and hooks still run
- active error intake is not deferred to alias fallback logic
- operators should treat these as ordinary upstream permission/safety failures
  for that direct route rather than as AAWM multi-candidate fallback events

### Privacy boundaries

Terminal-agent JSONL intake intentionally omits:

- prompts and assistant text
- tool arguments and tool result bodies
- credentials, OAuth tokens, API keys, cookies, and authorization headers
- raw request or response bodies
- encrypted continuation content and reasoning content

Only bounded/redacted route metadata, identity fields, request-shape summaries,
and failure classification tokens are recorded. Account-bound or pinned-lane
diagnostics identify only the bounded lane/classification and never expose the
continuation, reasoning, or other request/response payload. Full-payload capture
remains a separate, stronger operator opt-in and is not enabled by terminal-agent
intake.

## Agent intake workflow

At TODO-driven work startup, inspect:

- `.analysis/*-error.jsonl`
- legacy `.analysis/*-error.log`
- sidecar anomaly intake lines with `event=aawm_observability_anomaly`


For every active intake file, add or update a `.analysis/todo.md` entry for the
underlying resolution. Capture the environment, error detail, traceback context,
intended fix, acceptance evidence, and a cleanup requirement for the source
`*-error.jsonl` or legacy `*-error.log` file.

Do not mark an error-intake-driven item complete until the underlying error is
fixed, verification evidence is recorded, and the corresponding active JSONL or
legacy text intake file has been deleted or archived out of active intake.

## ClickHouse runtime auth intake (aawm-clickhouse)

Active errors in `.analysis/aawm-clickhouse-error.jsonl` that show `UNKNOWN_USER`
for user `default`, `Authentication failed: password is incorrect, or there is no
user with such name` for `default`, or similar default-user auth failures mean a
caller is probing or connecting with ClickHouse user `default` while
`aawm-clickhouse` exposes only configured users (for example `clickhouse`).

Resolve by identifying the caller (manual probe, script, Langfuse web/worker, or
other tooling) and pointing it at explicit credentials instead of implicit
`default`:

- `CLICKHOUSE_URL`, `CLICKHOUSE_USER`, and `CLICKHOUSE_PASSWORD`, or
- `LANGFUSE_CLICKHOUSE_URL`, `LANGFUSE_CLICKHOUSE_USER`, and
  `LANGFUSE_CLICKHOUSE_PASSWORD` for Langfuse-owned paths.

Do not enable or add a `default` ClickHouse user as the fix. Align client env
with the server's configured users.

Repo scripts that query Langfuse ClickHouse
(`scripts/backfill_session_history.py`,
`scripts/backfill_rate_limit_observations.py`,
`scripts/backfill_session_history_runtime_identity.py`,
`scripts/score_agent_trace_quality.py`) now:

- resolve auth from CLI flags or the env vars above (with bounded local defaults
  only when no env is set);
- run a `SELECT 1` preflight before ClickHouse-backed source modes such as
  `langfuse_clickhouse`;
- emit redacted `clickhouse_auth` diagnostics (normalized URL, redacted raw URL
  userinfo, user, and `*_source` fields) without passwords.

`scripts/backfill_session_history_runtime_identity.py` additionally resolves
ClickHouse auth once in `main()` (threaded into preflight/fetch), keyset-pages
GENERATION observations (`--clickhouse-page-size`, optional
`--clickhouse-max-pages` / `--clickhouse-resume-after-id`), and batch-loads
PostgreSQL temp identity tables (`--insert-batch-size`). See
`docs/aawm-session-history.md` § Runtime / Client Identity Backfill.

Archive active `aawm-clickhouse-error.jsonl` intake only after verification shows
no new default-user auth error signatures for the resolved caller class.


## Redaction and local-only handling

Managed prod deployments must mount a writable repo-local analysis directory
into the container and set the sink explicitly, for example:

```text
LITELLM_AAWM_ERROR_LOG_ENABLED=1
LITELLM_AAWM_ERROR_LOG_ENV=prod
LITELLM_AAWM_ERROR_LOG_DIR=/app/.analysis
```

Without that writable mount, prod tracebacks remain visible only in container
logs and never become local `.analysis/prod-error.log` intake. The prod compose
mount should point at this repo's `.analysis` directory; sibling infrastructure
repositories should not keep a second durable queue for LiteLLM runtime errors.

The sink reuses LiteLLM's secret-redaction filter and records traceback context
without adding request bodies, prompt payloads, or tool arguments. Error-intake
files are local sensitive artifacts and must not be committed or pushed.

## Opt-in Diagnostic Payload Capture

Pass-through diagnostic payload capture is disabled by default. It is separate
from runtime error JSONL, `session_history`, provider-error observations, and
Langfuse metadata.

## Opt-in Langfuse input shape/hash summary

Langfuse event fitting still uses budget-aware head/tail truncation for oversized
`input` by default. For stronger privacy on large request bodies, enable:

```text
AAWM_LANGFUSE_INPUT_SHAPE_HASH_ONLY=1
```

Accepted truthy values include `1`, `true`, `yes`, and `on`. When enabled and an
event must be fitted because it exceeds the Langfuse fit target, oversized
`input` is replaced with a bounded `litellm_langfuse_input_summary` object
instead of retained raw head/tail text. The summary records a stable hash,
original and final byte sizes, container type, item counts, role counts,
content-block type counts, bounded shape-only head/tail samples, omitted counts,
and `raw_reconstruction` status. Dict keys are summarized with bounded
non-reconstructive descriptors (`key_index`, `key_hash`, `key_length`, and
category) rather than raw user-controlled key names. Identifier-like values such
as `id`, `call_id`, `tool_call_id`, and `name` are shape-only or hashed/length
only, not previewed. Non-primitive or user-controlled scalar values are not
rendered via raw `str(value)` previews. It must not include raw prompts, tool
arguments, tool names, local file paths or content, source snippets, API keys,
cookies, authorization headers, or raw key names.

`raw_reconstruction.source` is one of:

- `not_available_by_default` when no durable raw-body lookup is configured.
- `cold_storage_object_key` when generation metadata includes
  `cold_storage_object_key` and cold-storage retrieval is configured.
- `full_payload_capture_required` when pass-through full-payload capture is
  enabled; that remains a deliberate short-lived investigation opt-in, not
  routine telemetry.

This mode is not the same as per-call `mask_input` (which redacts Langfuse input
entirely) or raw request/response logging knobs (which send raw material to
observability sinks when explicitly enabled). Metadata compactors from D1-238
and D1-314 are unchanged.

Enable the scoped diagnostic manifest writer with:

```text
AAWM_DIAGNOSTIC_PAYLOAD_CAPTURE=1
AAWM_DIAGNOSTIC_PAYLOAD_CAPTURE_DIR=/tmp/captures/diagnostic_payloads
```

At least one exact-match scope must also be set, otherwise no artifact is
written:

```text
AAWM_DIAGNOSTIC_PAYLOAD_CAPTURE_ROUTE_FAMILIES=codex_responses
AAWM_DIAGNOSTIC_PAYLOAD_CAPTURE_ENDPOINT_TEMPLATES=/grok/v1/sessions/{session_id}/signals
AAWM_DIAGNOSTIC_PAYLOAD_CAPTURE_TRACE_IDS=<trace-id>
AAWM_DIAGNOSTIC_PAYLOAD_CAPTURE_LITELLM_CALL_IDS=<litellm-call-id>
```

When multiple scope dimensions are set, all configured dimensions must match.
Scope values are comma-separated exact strings; regex, substring, and wildcard
matching are intentionally not supported. Use route family for broad but still
bounded investigations, and trace id or LiteLLM call id for one-off captures.

Artifacts are written as local JSON files under
`/tmp/captures/diagnostic_payloads` by default and chmod'd to `0600`. Each
artifact contains a manifest with environment, route family, endpoint template,
trace id, LiteLLM call id, redaction mode, byte counts, hashes, and explicit
omitted-field descriptions. The artifact keeps sanitized request/response
shape data and selected safe header values only. It must not include raw
headers, raw request bodies, raw response bodies, stream bytes, prompts, tool
arguments, OAuth tokens, API keys, cookies, concrete Grok session ids, or local
file content.

The legacy full-payload pass-through capture remains a stronger separate
operator opt-in through `AAWM_CAPTURE_PASSTHROUGH_FULL_PAYLOADS` or its runtime
control file. That mode intentionally persists raw upstream request/response
headers and bodies for short-lived manual investigations and should not be used
as default telemetry.

Native `/rerank` proxy requests use a separate rerank diagnostic manifest
wrapper rather than the pass-through HTTP response helper. The route family is
`rerank`, the endpoint template is `/rerank`, and the artifact records only
request/response shape, byte counts, hashes, and omitted-field descriptions.
Rerank query text, input documents, and returned document text are private
content and must remain summarized as shapes unless a separate full-payload
capture mode is explicitly added and enabled for a short-lived investigation.

Diagnostic manifest coverage by route family:

- OpenAI, Anthropic, Gemini, Vertex, Cohere, and Cursor pass-through HTTP
  handlers use the shared pass-through capture hooks for nonstreaming,
  streaming, and error-shape manifests.
- Native `/rerank` proxy calls use the rerank wrapper described above because
  they flow through `base_process_llm_request(route_type="arerank")`, not the
  pass-through HTTP stack.
- AssemblyAI transcript polling is intentionally not captured per poll. The
  initial pass-through request remains covered by the shared hooks; terminal
  transcript capture should be added only with a transcript-specific manifest
  that emits once per completed transcript and keeps transcript text summarized.
- Vertex AI Live websocket sessions are intentionally not forced into the HTTP
  diagnostic manifest shape. They need a websocket lifecycle manifest with
  explicit open/message/close boundaries before capture should be enabled.

## ChatGPT Codex quota errors

When ChatGPT Codex passthrough returns HTTP 429 with
`error.type = usage_limit_reached`, LiteLLM reshapes the client-facing error
into a structured `rate_limit_error` instead of returning a raw upstream byte
string. The detail preserves upstream quota fields such as `plan_type`,
`resets_at`, `resets_in_seconds`, and `eligible_promo`, adds
`retry_after_seconds`, and sets the `Retry-After` header from the reset data.

Treat this class as upstream account quota exhaustion. It is distinct from
short-lived high-demand throttling, and alias handlers should classify it as
`usage_limit_reached` when deciding whether a fresh dispatch can advance to the
next declared candidate.

## ChatGPT Codex encrypted continuations

When ChatGPT Codex passthrough returns HTTP 400 with
`error.code = invalid_encrypted_content`, LiteLLM treats the response as a known
client/session continuation failure. This usually means the request carried
encrypted reasoning or continuation content that the ChatGPT Codex backend could
not decrypt or parse for that session.

LiteLLM does not retry this class and does not hide the upstream 400 from the
client. It logs a compact warning with
`failure_kind=openai_chatgpt_codex_invalid_encrypted_content`, sends
`traceback_str=None` to failure hooks, and avoids writing an active traceback
entry to the runtime error JSONL file for this known provider/client condition.
Unrelated ChatGPT Codex 400 responses still use the normal exception and error
intake path.

## OpenAI encrypted function-output continuations

When a Codex continuation includes ``function_call_output.encrypted_content``
and later lands on an OpenAI API-key Responses candidate such as
``gpt-5.6-sol``, the upstream may reject the request with HTTP 400 or a
pre-commit 502 whose body is ``error.code = invalid_encrypted_content`` and
``Encrypted function output content could not be decrypted or decoded``.
That ciphertext is ChatGPT/session-bound; it is not portable onto a
different OpenAI credential.

LiteLLM strips ``encrypted_content`` from ``function_call_output`` items that
already carry plaintext ``output`` before OpenAI Responses egress, including
nested ``output`` parts with ``type=encrypted_content``. Nested ciphertext
is stripped only when plaintext is present or the route is designated for
stripping. On ``api.openai.com`` API-key egress, ciphertext-only
``function_call_output`` items (no plaintext ``output``) are also stripped
instead of unwrapped; an empty ``output`` placeholder keeps the ``call_id``
valid. Ciphertext-only retention requires a confirmed ``chatgpt.com`` host
from actual egress URL/host arguments. No URL or an unrecognized host
strips. Explicit ``strip_ciphertext_without_plaintext=False`` cannot bypass
that host check. ChatGPT-host retention also requires an OpenAI/Codex
selected route from those same actual egress arguments plus an existing
genuinely trusted server-side prior-owner source. Request-supplied/generic
``litellm_metadata`` and unsigned encrypted provenance wrappers are not
trusted prior-owner or current-route proof. Synthetic
``session_owner_account_lane`` request metadata must not retain. If this
layer has no authenticated/trusted prior-owner source, fail closed and
strip. Alias text, ``codex_auto_agent_alias`` / ``model_alias_label`` /
``requested_model_alias``, route-family plus selected-model labels, and a
``gpt-5.6-sol(sota-openai)`` suffix are not same-account proof. The original
item is mutated in place so a shallow pass-through copy cannot reserialize
leftover ciphertext onto ``gpt-5.6-sol``. Remaining decrypt failures on
OpenAI API-key Responses (``api.openai.com`` ``/v1/responses``,
``custom_llm_provider=openai``) with exact structured
``error.code = invalid_encrypted_content`` are classified as
``failure_kind=openai_invalid_encrypted_content``. ChatGPT Codex HTTP 400
with the same code remains ``openai_chatgpt_codex_invalid_encrypted_content``.
The OpenAI API-key class is not hidden-retried as a capacity 502, it warns
without a generic traceback, and it stays visible to the client.

This sanitation is driven by explicit ``encrypted_content`` fields and typed
``type=encrypted_content`` parts. LiteLLM does not infer that an ordinary
string ``output`` is ciphertext, so plaintext tool output, including empty or
whitespace-only strings, remains unchanged.
The ``call_id`` and input-item ordering are preserved, as are supported
structured outputs using ``input_text``, ``input_image``, or ``input_file``.
The exact serialized request body rejected in the incident was not captured;
the rejected shape therefore remains unresolved.

## Codex collaboration MESSAGE plaintext frames

A split Codex `agent_message` can carry a visible `MESSAGE` envelope followed
by an `encrypted_content` part whose value is actually a CFG-047 plaintext
text frame. Before OpenAI Responses egress, LiteLLM validates the envelope
and identity, then materializes positively recognized frames using the
existing strict CFG-047 parser. The result remains an `agent_message` with
the original `MESSAGE` envelope and exact decoded text in one visible part.

This is representation normalization, not decryption or blanket ciphertext
removal. Unknown or opaque payloads retain their existing behavior, as do
`NEW_TASK`, `FINAL_ANSWER`, and ordinary visible messages. Tool-output
sanitation and account/session ownership are separate and unchanged.

The September 16 child incident contained a plaintext MESSAGE frame in an
encrypted-content field immediately before an upstream
`invalid_encrypted_content` rejection burst. Source inspection identifies a
survival path for that representation, but the historical serialized request
and loaded container revision were not retained. A reconstructed check can
verify normalization behavior, not identify which field the historical
upstream rejected.

## Codex OAuth continuation affinity

Direct Codex OAuth account affinity comes only from durable server-owned session
ownership or the server-issued ``aawm_codex_affinity_token`` continuation
value. Raw ``codex_oauth_account_label``, ``codex_oauth_account_hash``,
``codex_oauth_lane_key``, and ``codex_auto_agent_selected_account_*`` request
fields never select an account.

The private issuer signs a short-lived HS256 token with the existing
LiteLLM salt/master key. Its required ``iss``, ``aud``, ``type``, ``version``,
``route_family``, ``model``, ``session``, ``iat``, and ``exp`` claims bind the
continuation to the Codex Responses route, model, and session. The account is
represented by a server-keyed opaque reference resolved against the current
inventory; raw account labels, account IDs, OAuth credentials, and lane keys
are not token claims. The token must stay in trusted server continuation state
and must not be copied into provider metadata or logs.

When no durable owner pin exists, a declared token that is malformed, repeated
with conflicting values, tampered, expired, cross-session, cross-model,
cross-route, or unavailable in the current inventory fails before provider
egress with ``aawm_codex_oauth_affinity_token_invalid``. It does not fall
through to fresh account selection. The proxy removes the token from the
provider wire body. Unavailable authenticated pins report only the
non-portable selection state and bounded reset metadata; they do not expose
the selected account identity.

A Codex TUI parent that prints local ``/root/hv2_codex_child`` chrome with
``No agents completed yet`` is Codex client job chrome, not OpenCode Go
child-spawn evidence. Go selection for that window still comes from
Codex-owned AAWM rollup headers such as ``ox-alpha-free(basic)`` targeting
``/zen/go/v1/chat/completions``. If Codex advertised
``functions.collaboration`` / ``wait`` and LiteLLM dropped that namespace
instead of flattening it, the parent has no restored ``spawn_agent`` /
``wait`` function tools and synthesizes those local jobs even while Go
completes parent/child chat turns.

## OpenCode Go completed-turn route-rollup

`_handle_codex_opencode_go_adapter_route` replaces native uvicorn ACCESS
before the Console Go call. A completed JSON or fake-SSE Responses body
must still record an AAWM route-rollup turn (same helper OpenCode Zen and
Cohere already use). Without that record, a successful Ohmypi `PONG` or
Codex child-spawn leaves a 0-byte or spool-only docker-logs window and
harness v2 `docker_logs` fails for a missing `litellm#Ohmypi` /
`litellm#Codex` header. Empty-success fail-closed still raises before the
turn is recorded.

## Inbound uvicorn ACCESS replacement on Codex 429

Early `register_aawm_route_rollup_access_log_replacement` keys native
uvicorn ACCESS on the inbound `/openai_passthrough/responses` path with
`suppress_all_statuses`. That early all-status registration is scoped to
AAWM `/openai_passthrough/responses` ingress; leftover uvicorn ACCESS on
unrelated generic or Grok pass-through failures remains visible. A later
emit that rebuilds the replacement key from a mutated query string must
not discard that inbound key. ChatGPT Codex usage-limit HTTP 429 still
has to consume leftover uvicorn ACCESS instead of printing
`INFO: … "POST /openai_passthrough/responses HTTP/1.1" 429 Too Many Requests`.

Session-owner HTTP 409 from `raise_session_owner_redispatch_required`
registers the same inbound ACCESS replacement with
`suppress_all_statuses=True` only on that AAWM responses ingress. Direct
OpenAI / nested Codex guards can raise that 409 before
`pass_through_request` runs, so leftover uvicorn
`INFO: … "POST /openai_passthrough/responses HTTP/1.1" 409 Conflict`
must still be consumed.

Native catalog `GET /models` and `GET /v1/models` leftover uvicorn ACCESS
is not globally suppressed by `AawmHealthAccessLogFilter`. Existing
request-scoped probe registration consumes leftover ACCESS for those
catalog probes; do not add a global health-filter path for them.
