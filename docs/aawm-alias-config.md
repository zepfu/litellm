# AAWM alias-routing configuration (CFG-002)

Deterministic, directory-based alias-routing configuration for the AAWM
passthrough proxy. One immutable routing snapshot is built at startup from
YAML files in a canonical directory; the snapshot gates readiness and drives
all alias candidate selection for the worker's lifetime. The compiled YAML
snapshot is the sole AAWM alias and candidate authority: there are no built-in
candidate tables and no startup or no-snapshot fallback.

## Canonical directory

```
litellm/proxy/aawm_alias_config/
```

Relative to the repository root (and `/app/litellm/proxy/aawm_alias_config/`
inside the container). The path is resolved from
`litellm/proxy/pass_through_endpoints/aawm_alias_routing/config_startup.py`
at import time; no environment variable override exists.

## Immutable inventory capture

At startup the loader scans the canonical directory into a frozen internal
`_ConfigInventory`. Each regular file is captured as **immutable raw bytes**
plus a content digest, size, and filesystem identity metadata (`st_dev`,
`st_ino`, `st_mtime_ns`, `st_ctime_ns`); each directory records its relative
name, identity metadata, and sorted child names.

The scanner uses **descriptor-anchored, component-by-component `O_NOFOLLOW`
traversal** with pre/post `fstat` consistency checks:

- The root is opened with `O_DIRECTORY | O_NOFOLLOW`; each nested directory
  is opened relative to its parent fd with `O_DIRECTORY | O_NOFOLLOW`; each
  file is opened relative to its parent fd with `O_NOFOLLOW | O_NONBLOCK`.
- Symlinks are detected with `lstat` (via the parent directory fd) and
  rejected before any open, so a symlinked root or ancestor cannot escape the
  canonical tree.
- Each file's `fstat` is taken before and after the bounded read; a change in
  device, inode, mtime, or size during the read fails closed.

Compilation (`_compile_inventory`) operates **exclusively on the captured
bytes** -- never on live filesystem paths. No subset, nondeterministic,
absolute, empty, or `..` inventory input can be injected: relative names are
validated to be non-absolute and free of `..` components before compilation.

## Discovery contract

Discovery is **fail-closed**: any violation marks the alias-config startup
as failed rather than silently skipping a file. The process continues
running; readiness returns 503 and all alias routing fails closed (empty
candidate sets).

- The directory root must not be a symlink.
- Symlinks at any depth are rejected regardless of suffix.
- Non-regular files (FIFOs, sockets, devices) are rejected.
- Directories whose name carries a YAML-like suffix (any case) are rejected.
- Unreadable nested directories are rejected.
- Only **lowercase** `.yaml` / `.yml` regular files are accepted.
  Case-variant suffixes (`.YAML`, `.Yml`) are rejected.
- `__init__.py` is Python package infrastructure and is silently ignored;
  it is not an alias config file.
- Any other regular file is rejected (fail closed).
- Files are ordered by POSIX-sorted relative path for deterministic merge.

## Startup lifecycle

1. `activate_alias_config_directory()` runs once per worker during proxy
   startup, before the lifespan yields (before readiness).
2. The directory is scanned into an immutable `_ConfigInventory` (raw bytes
   captured, identity metadata recorded).
3. The captured bytes are parsed, schema-validated
   (`config_schema.RoutingConfigDocument`), checked for cross-file duplicate
   aliases (case-insensitive), and merged into a single document with
   unambiguous defaults, then compiled into one **immutable**
   `RoutingSnapshot` via `config_compiler.compile_yaml`.
4. The complete tree is scanned **again immediately before activation** and
   the two inventories are compared for exact equality. Any drift
   (add/remove/edit/replace-file/replace-root/replace-nested-directory)
   raises `InventoryDriftError` and fails closed.
5. On exact match, the snapshot is atomically installed as the process-local
   active routing snapshot.

Any failure at steps 2-5 clears any prior snapshot, marks startup as failed,
and blocks readiness. There is no fallback to a partial snapshot, built-in
candidate table, or other non-YAML authority after a failed directory load.

### Drift detection is not a filesystem transaction

The scan-compile-rescan-swap sequence detects **bounded-load** changes that
land between the first scan and the final revalidation. It is **not** a
filesystem transaction. Changes that land **after** the final revalidation
are not observed by this activation and load on the **next restart** (or the
next successful refresh). The read-only container mount (below) is the
primary guarantee against in-container mutation; the rescan is a bounded
defense against host-side races on the bind-mounted source. Startup and
directory refresh share this check; request and failure behavior are
documented in
[refresh semantics](#restart-refresh-and-recovery-semantics).

## Readiness and failure behavior

- `/health/readiness` requires alias-config startup `state=active`. Both a
  **failed** startup and a **not_loaded** startup (never attempted) return
  **503**. The response body includes a sanitized `aawm_alias_config` status
  object.
- When startup succeeds, the same status object is embedded in the 200
  readiness response for observability.
- A failed startup also prevents alias routing from degrading to any
  non-snapshot candidate source: all alias candidate getters return empty
  tuples, so no traffic is dispatched without an active compiled snapshot.

## Secret-safe status and logging

The startup status object exposes only: `state`, `config_hash`,
`config_version`, `config_epoch`, relative file names, alias names, alias
count, and `activation_result`. On failure it exposes only the error **class
name**.

Success logging includes the relative source file names, active aliases, the
full semantic config hash/version, and the activation result.

Raw validation errors, YAML content, secrets, and absolute paths never
appear in status responses or structured log output.

## Alias model and ingress route families

Each config-defined alias is one logical routing identity (e.g. `basic`).
A single alias carries per-candidate `route_family` and
`anthropic_route_family` projections so that Codex ingress and Anthropic
Messages ingress each see only their own route-family view. No cross-provider
fallback is introduced by the alias model.

Every alias compiled from YAML is an ordinary exact-name route and a valid
`alias_reference` or dispatch target. There is no public/internal or
visibility routing distinction in YAML or Python. Codex and Claude TUI
selection catalogs are separate client model-definition lists; they are not
generated from every snapshot alias and do not invent a denylist.

Compilation checks `alias_reference` and dispatch targets as one graph using
active/completed traversal, so a shared acyclic subgraph is validated once.
The graph is bounded before publication: at most **64** alias hops in depth,
**4,096** candidate occurrences in a branch's expanded output, and
**32,768** expansion calls. Dispatch contributes one selected target to a
request; compilation includes that dispatch hop and uses its largest supported
target branch for the depth and output budgets and its expansion work total.
Repeated occurrences remain distinct because references preserve branch
ordering, weighting, and fallback semantics. Runtime selection independently
bounds one top-level resolution to the same depth, output, and total traversal
work, including filtered references and shared subgraphs. A graph beyond a
budget raises an error; startup and refresh reject it without creating or
replacing the oversized snapshot, and unsupported hand-built snapshots fail
closed during selection.

## Provider-pinned aliases (CFG-029)

Provider-pinned aliases are configured acceptance surfaces, not a required
one-to-one inventory of `REGISTERED_PROVIDERS`. The current configured
`provider-<id>` aliases are `provider-openai`,
`provider-openrouter`, `provider-xai`, `provider-kimi_code`,
`provider-alibaba`, `provider-zai`, `provider-cohere`,
`provider-cursor`, `provider-opencode_zen`, and `provider-nvidia`.
These aliases are not operational routing policy. They do not change
`basic` / `work` / `expert` / `sota` candidate order.

Each configured `provider-*` alias is a closed same-provider candidate set:

- Candidates never cross provider boundaries.
- Candidates never `alias_reference` an operational or other-provider
  alias.
- Fallback is allowed only among models inside that alias.

Registered providers without a configured alias are informationally reported
by `uncovered_registered_providers`; they do not cause compilation to fail.

`provider-nvidia` is a registered closed same-provider alias. It uses
NVIDIA NIM credentials only, carries no `alias_reference`, and does not
substitute OpenRouter free Nemotron (`nvidia/nemotron-*:free` stays on
`provider-openrouter`). Validation is provider-specific: only
`provider-nvidia` is NVIDIA evidence.
Its stock Codex route uses NVIDIA-hosted
`nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b`. NVIDIA Build publishes a
262,144-token hosted context and no exact hosted tariff.

OpenCode Zen keeps both adapter forms (`anthropic_opencode_zen_responses_adapter`
and `anthropic_opencode_zen_completion_adapter`). xAI keeps managed
`oa_xai/grok-4.7` and native `xai/grok-4.7` lanes distinct. Cursor Grok
stays on `provider-cursor`. The `provider-anthropic` alias is removed;
Anthropic-native provider implementation remains unchanged.

Auto-agent xAI dispatch has a closed route-family pair per ingress:
`codex_xai_oauth_responses_adapter` /
`codex_grok_native_responses_adapter` for Codex, and
`anthropic_xai_oauth_responses_adapter` /
`anthropic_grok_native_responses_adapter` for Anthropic. There is no xAI
wildcard fallback. A missing, misspelled, or unregistered xAI route is a local
`route_family_validation` ineligibility with
`attempted_provider_call=false`, before credential reads or provider egress.
These no-I/O outcomes are recorded as bounded candidate skips without a
provider budget slot, provider ordinal, attempt count, or durable cooldown.
Fresh and validated portable requests may reselect; pinned or other
nonportable requests fail closed after recording the same truthful no-I/O
accounting.
Local managed xAI OAuth credential readiness errors use
`failure_phase=credential_readiness` and
`attempted_provider_call=false` under the same accounting contract.

Harness v2 publishes these ids on `compiled_aliases` and in group
`provider_coverage`. Operational Ohmypi orchestration still uses the
thirteen mixed `orchestration_children`. Provider coverage is selected with
`--orchestration-children provider_coverage`. Ohmypi auto-retry onto
`sota` / OpenAI is a provider-specific failure, not a pass.

`provider-openai` is the closed egress-validation sequence
`gpt-6-luna` (priority 100), `gpt-6.1-terra` (priority 90),
`gpt-6.1-sol` (priority 80), then `gpt-6-astra` (priority 0). All candidates use
`reasoning_effort: low`; this does not change `sota-openai`.

## Maintained `basic` and `basic-other` alias behavior

The `basic` alias references `basic-other` (priority 110), then falls back to
OpenAI `gpt-6-luna` (priority 0, `reasoning_effort: low`).

`basic-other` orders Cohere (170), Nous Solar Mini 4.5 (160), OpenRouter
Nemotron (150), Alibaba Token Plan `alibaba_token_plan/deepseek-v4.1-flash-1214`
(140, off-peak schedule below), then Z.AI Coding Plan
`zai_coding_plan/glm-5.3-flash` (130, excluded Monday–Friday
`14:00-18:00 UTC+8` and otherwise eligible all day).
These candidates have no configured reasoning-effort override.

## Alibaba DeepSeek off-peak schedule

Alibaba Token Plan `deepseek-v4.1-flash-1214` in `basic-other`,
`work-other`, and `auto-review-other` is eligible during Alibaba off-peak
hours. Monday through Friday exclude `09:00-12:00` and `14:00-18:00`
UTC+8. All other times are eligible, including the `12:00-14:00` gap.
Weekends and Chinese public holidays are eligible all day, including
makeup workdays that fall on a weekend. Each excluded window includes its
start and excludes its end.

The schedule uses a `windows` list with `exclude: true` and the published
Chinese public holiday dates in `except_dates`. No 2026 holidays remain;
the 2027 dates are January 1–3, February 5–13, April 3–5, May 1–5,
June 9, September 15, and October 1–7. Update `except_dates` from the
State Council notice when the next year is published. The holiday list
covers only these three candidates; the other Alibaba schedules, including
the undated DeepSeek V4 Pro window, are unchanged.

The Z.AI Flash candidates in `basic-other` and
`auto-review-other` use `start_time: "14:00:00"`, `end_time: "18:00:00"`,
`utc_offset: "+08:00"`, Monday through Friday, with `exclude: true`.
`work-other` keeps `alias_reference: sota-zai` at priority 120 with that
same parent exclusion. Its optional `provider_schedules` entry for
`alibaba_token_plan` adds `23:00-09:00 UTC+8` only while that reference
expands. The parent window is the weekday peak that is not eligible.
Weekends and all other times remain eligible for the Z.AI leaf. The positive
window includes `14:00` and excludes `18:00`. The Alibaba provider window
includes `23:00` and excludes `09:00`. Direct `sota-zai` and `sota-deepseek`
requests are eligible all day, and their cooldown identity stays on the
owning alias.

`sota-xai` follows native xAI/OIDC (`xai/grok-4.7`, priority 100), then
managed xAI/OAuth (`oa_xai/grok-4.7`, priority 90). Cursor Grok stays on
`sota-cursor` (`cursor_agent/cursor-grok-4.7-high`). `work-other` inherits
the `sota-xai` order through `alias_reference: sota-xai`, and the two xAI
lanes remain distinct. The managed OAuth candidate has no candidate-level
reasoning override: caller `reasoning.effort=xhigh` is sent unchanged to
`oa_xai/grok-4.7`, with requested/native effort metadata and the
provider-native field/provider recorded. Its route rollup is
`grok-4.7(sota-xai):xhigh`. Cursor Agent uses `cursor_agent`, not Cloud Agents
`cursor`.

For this managed `oa_xai`/`sota-xai` flow, Grok 4.7 adapts both the
`collaboration` and `multi_agent_v1` namespaces. Those children are flattened
into provider-bound function tools and sanitized before egress. Provider
function calls and results are restored to stock Codex collaboration and
`multi_agent_v1` tool calls and results with continuation IDs preserved.
Direct Grok-native Responses requests from Codex use the configured Grok OIDC
credential. The proxy promotes the reserved session owner after response
validation confirms successful completion. Stream accounting uses the delivered
terminal response for usage and tool activity.

Codex 0.149 may advertise the same collaboration children as
`functions.collaboration` with child `wait` instead of the catalog keys
`collaboration` / `wait_agent`. AAWM flatten treats those advertised
names as aliases of the catalog adapters so `spawn_agent` / `wait` stay
function tools and are not dropped as an unsupported hosted `namespace`.

Stock Codex V2 carries the collaboration tool's `message` string unchanged
in an `agent_message` encrypted-content slot. AAWM advertises a plaintext
CFG-047 frame for `spawn_agent`, `followup_task`, and `send_message`:
`{"cfg047":1,"encoding":"text","text":"<exact assignment text>"}`.
Native OpenAI egress uses nonreserved wire aliases, with the existing inverse
restoring the client's tool identity and leaving arguments unchanged. Alias
discovery survives repeated preparation of the normalized schema, including
copies without the earlier request's local identity map.

Stock Codex Responses Lite sends its toolset in developer `additional_tools`
input items. AAWM applies identified incremental updates in input order.
Updated definitions replace tools with the same name in their namespace, and
stock withdrawal notices remove the named tools or namespaces. The last
accumulated declaration before the first catalog notice supplies the baseline.
Subsequent declarations apply to that catalog, including stock additions that
carry no new notice. AAWM materializes the active tools before schema
normalization and alias construction, consumes the declarations, and preserves
the order of the remaining input.
Top-level `web_search` tools may accompany the declaration and are retained.
When a standard Responses child inherits Lite history, its top-level function
or namespace catalog supplies the active tools. AAWM consumes the inherited
declarations and validates the child's catalog through the normal tool pipeline.
Unrecognized mixed tool catalogs and non-list declarations are rejected.
Native completion adapters also receive the advertised tools.

A new stock child can carry the parent's completed collaboration spawn call
and the client's matching `aborted` placeholder alongside its own readable
assignment. When stock Codex omits `fork_turns`, the child inherits the
parent's turns. Portable history includes earlier collaboration calls with
their outputs and the bare `goal_objective` output.

Completed `exec` and native `wait` calls can carry matching results with text
and inline PNG images marked `detail: "original"`. The stock `exec` notice for
a running cell and the `wait` call accept decimal cell IDs such as `411` and
qualified IDs such as `g16:177`. A completed `wait` exchange remains readable
even if compaction removed the original cell notice. Completed
`mcp__cua_repl.js` calls require matching text-only results. The child sees
these results without running the calls again.

The parent may already have received a child's plain `FINAL_ANSWER` or
validated `MESSAGE` before spawning another child. These reports remain
readable history when their sender and recipient match the envelope and
the recipient is the spawning parent. Only the final `NEW_TASK` can assign
the new child, and it must match the terminal spawn call.

When every inherited item is portable and the child's session has no
owner or affinity, the alias router uses ordinary initial owner acquisition.
The visible input remains model context. The parent's opaque `reasoning`
items are dropped from the fresh child's provider body, because no route can
restore that ciphertext for a child without an owner. The bare `goal_objective`
output has no call id, which provider transformers drop, so the provider body
carries it as a readable user-role historical message.

The stock client replays the whole thread on every turn, so the child's later
requests append its own reasoning, tool calls, and results after the
assignment. Once the child owns its session, each request is re-validated
through its assignment and only the parent's reasoning inside that inherited
prefix is dropped. The child's own reasoning keeps its owner and reaches the
route, and the request stays an ordinary continuation. Provider response
references and unrecognized tool history require the existing continuation
checks.

Native Codex memory extraction and consolidation use an owner separate from
foreground work on the same session. Extraction uses the fresh, tool-free
Responses request with Codex's strict memory output schema. Consolidation uses
the `x-openai-memgen-request` or native memory subagent header. Both ownership
paths enforce account affinity, leases, and replay guards. Session history
records the original thread ID for the memory requests and foreground work.

On recipient ingress, both `NEW_TASK` and `MESSAGE` encrypted-content slots
must contain a complete valid frame. AAWM decodes its exact text and preserves
the envelope's author, recipient, and task identity. Unknown, malformed, or
opaque assignments fail before provider egress with HTTP 409,
`aawm_codex_assignment_unreadable`, and `non_resumable: true`. Ciphertext is
never displayed as an assignment or recovered by guessing task content.
Encrypted reasoning and function outputs retain their separate handling.

For outbound generated `collaboration.send_message` calls, AAWM preserves a
valid strict frame byte for byte and wraps plain readable text in that frame
without trimming or rewriting it. A four-key CFG-047 frame is projected to the
strict frame only when `task_name` is nonempty, exactly equals the call's
`target`, and the remaining fields form a valid frame; other unsupported
shapes are replaced by a corrective marker that the deployed Codex tool parser
rejects, preserving the original `target` and string `message` values. A call
that cannot be safely represented raises the response-phase wire failure
`aawm_cfg072_send_message_output_rejected`; provider work is not described as
unattempted. The gate applies to generated response output, including targeted
SSE executable arguments and terminal response copies, and does not rewrite
the original request history.

Replaying an affected MESSAGE requires request-local capture evidence binding
the exact delivered sender-message bytes to the native author, recipient, and
target resolution. A strict frame is preserved, while a supported prose or
four-key captured payload is projected to that exact strict frame. Identity
alone, malformed JSON, opaque payload, and mismatched identity or target remain
rejected.

Managed `oa_xai` Responses preparation applies the existing catalog/model-
metadata-driven `rewrite_input_item_types` continuation rewrite before xAI
request sanitization. The rewrite runs only when model metadata requests those
input-item types; it does not use hardcoded model-name checks. This describes
managed `oa_xai` behavior only and does not claim runtime or container
acceptance.

The `basic` Luna fallback's YAML `reasoning_effort: low` is authoritative
through the generic CFG-006 pipeline and replaces caller-provided reasoning.
Luna uses the intended OpenAI/Codex OAuth route.

Cost metadata for these shared candidates is route-specific. Alibaba DeepSeek
V4.1 Flash is reference-priced only under the
subscription `actual_invoice_cost_known=false` contract, using the
international Model Studio direct list rate rather than claiming Token Plan
subscription invoice economics. Cursor Composer 2.5 standard and Cursor Grok
4.6 publish public Cursor list rates as reference-only
(`actual_invoice_cost_known=false`); Cursor Models pool / subscription
invoice cost remains unknown. Reference totals are provenance metadata and
never standard spend or `response_cost_usd`; Luna remains the last-resort
actual routed fallback.

## Provider-specific basic aliases

These Codex aliases retain OpenAI `gpt-6-luna` with
`reasoning_effort: low` as the last resort:

| Alias | Native candidate |
| --- | --- |
| `openrouter_basic` | `openrouter/nvidia/nemotron-3-ultra-550b-a55b:free` |
| `nvidia_basic` | None; uses the OpenAI fallback |
| `cohere_basic` | `cohere/north-mini-code-1-0` |
| `nous_basic` | `nous/upstage/solar-mini-4-5:free` |
| `opencode_basic` | OpenCode Go `muse-spark-1.3-contributor` |

NVIDIA Kimi K3 was removed from `basic-other` and `nvidia_basic` after
provider responses confirmed its retirement. Its unpriced NVIDIA capability
entries were removed from both model catalogs.

Native candidates have no configured reasoning-effort override. Provider
capability and admission checks still apply; configuring an alias does not
establish upstream availability or tool support. Native acceptance requires
the actual provider/model and tool results, not a successful Luna fallback.

Both `basic-other` and `nous_basic` use the free Nous Solar Mini 4.5 route.
The retired free LongCat candidate is no longer selected; its historical
catalog and pricing evidence remains. Free-route unavailability preserves the
eligible fallback chain and does not select a paid Solar or LongCat variant.

OpenCode Go selects its native Responses endpoint for models whose catalog
mode is `responses`; chat-mode candidates retain the existing chat endpoint.
Contributor uses Responses, while Omen remains chat. Omen is deprecated in the
upstream catalog; its configured presence does not establish availability.

## Candidate failure fall-through

If a Redis `GET` for the session owner times out, the router repeats that
read once. It validates the returned owner as usual. If the read still
fails, the request fails closed. This retry never repeats an ownership
write or a provider request.

When a Codex cooldown lookup finds no record, the router caches that result
to avoid repeated reads. Healthy requests for the same candidate may proceed
concurrently within the configured limits. An expired cooldown, a pending
recovery check, or recorded failure evidence still requires a single recovery
probe.

For a fresh Codex alias request, exhausting the bounded same-route retry can
authorize a transition to the next eligible configured candidate. Reselection
excludes the failed candidate through nested `alias_reference` branches while
preserving the remaining configured order. A non-OAuth candidate's rejection
from OAuth account failover does not prevent this candidate transition. The
transition consumes the request owner's decision when the next candidate is
dispatched; it is not a redispatch handoff. Continuation, replay-safety, and
request-budget restrictions still apply.

During Codex alias selection, a deterministic preflight rejection with
`candidate_status: ineligible` and an approved reason (`retired`, `disabled`,
`unsupported`, `contract_incompatible`, or `preflight_skipped`) is recorded as
`candidate_deterministically_ineligible` with `cooldown_scope: none`. It
publishes neither local nor durable cooldown state, and the candidate loop
continues to the next eligible candidate. For a genuinely fresh dispatch, the
candidate loop also records a separate semantic-ineligibility marker under the
existing candidate identity. That marker has a default 300-second TTL, is
bounded to 1,800 seconds, and can be overridden through
`AAWM_CODEX_AUTO_AGENT_CANDIDATE_INELIGIBILITY_TTL_SECONDS` (still capped at
1,800 seconds). It preserves the
compiled YAML order while excluding the marked candidate from later fresh
dispatches; continuations, `previous_response_id` requests, account-bound
requests, and in-flight session redispatches do not consult or migrate this
state. If durable routing state is available, the marker is hydrated across
requests; otherwise the bounded process-local marker remains the admission
boundary. The transient marker may therefore affect later fresh requests during
its bounded TTL, but it is not a durable cooldown record. This is distinct from
provider failures, which use the normal retry and cooldown classification.

A Cursor Agent candidate that raises the explicit retained-session continuation
marker is the bounded exception to that deterministic preflight rule. It is
classified as `continuation_state_unavailable`, records
`attempted_provider_call: false`, and publishes a candidate-scoped 300-second
cooldown for the selected provider/model candidate identity. The cooldown
targets only that candidate's existing state key, so sibling models,
providers, accounts, and route families remain eligible. An unmarked local
replay or tool-schema validation defect remains
`candidate_deterministically_ineligible` with `cooldown_scope: none`.

An explicit Cursor replay-state bound rejection is separately attributable as
`cursor_replay_state_bound_exceeded`. It records `candidate_status: ineligible`
and `attempted_provider_call: false`, marks the continuation phase, and does not
publish cooldown. The candidate loop terminates the alias with the typed
fresh-owner redispatch signal instead of continuing to another candidate.

Upstream-origin evidence authorization is separate from provider-derived
duration and monotonic TTL handling. Only evidence attributable to the upstream
provider may advance provider evidence; client-origin, deterministic,
safety-policy, and cancellation failures do not advance it. Provider-derived
duration remains bounded and is represented with monotonic TTL semantics.
D1-663 durable last-resort behavior is limited to
`codex_failure_evidence_alias`; Anthropic and other non-Codex routes remain
request-local.

## Maintained `work` and `work-other` alias behavior

The `work` alias is compiled from `work.yaml`. Candidate order is:

1. Nested `alias_reference: work-other` (priority 110)
2. OpenAI `gpt-6.2-sol` (priority 0, `reasoning_effort: medium`)

`work-other` is an ordinary configured alias compiled from `work-other.yaml`.
It is a valid exact-name route, a valid `alias_reference` target, and an
Ohmypi orchestration child.

Its candidates are `alias_reference: sota-zai`
(priority 120, excluded Monday–Friday `14:00-18:00 UTC+8`, with an extra
`alibaba_token_plan` provider schedule of `23:00-09:00 UTC+8`),
Alibaba Token Plan `alibaba_token_plan/deepseek-v4.1-flash-1214`
(priority 115, `reasoning_effort: max`, on the Alibaba DeepSeek off-peak
schedule),
`alias_reference: sota-deepseek` (priority 110, scheduled for the daily
half-open window `22:00-08:00 UTC+8`), `alias_reference: sota-moonshot`
(priority 90), and `alias_reference: sota-xai` (priority 80).
Both GLM leaves stay owned by `sota-zai`. The provider schedule filters only
the `sota-zai` Alibaba GLM leaf during expansion and does not change the parent
exclusion, leaf order, or direct `sota-zai` selection. Direct `sota-zai`
remains always selectable and is unchanged.
`sota-xai` currently expands in this order: native xAI/OIDC `xai/grok-4.7`,
then managed xAI/OAuth `oa_xai/grok-4.7`. Cursor Grok remains on
`sota-cursor`. Closing a schedule window prevents new affinity. Existing
session owners keep their affinity.

Alpha's Kimi-backed aliases require a current native-contract descriptor at
`/run/aawm/kimi-descriptor/native-contract.json`. The host file is
`/home/zepfu/.kimi-code/native-contract/native-contract.json`, shared with
the other gateways and the provider-status sidecar. Thoth's
`thoth-kimi-update.service` runs the native CLI update and atomically publishes
this one descriptor with the installed version and existing 96-hour lifetime.
The daily schedule belongs to `thoth-kimi-update.timer`. For an immediate
update, start `thoth-kimi-update.service` and inspect its journal. Descriptor
replacement takes effect on the next Kimi request for every consumer.

## Maintained `expert` and `expert-other` alias behavior

The `expert` alias first references `expert-other` (priority 110), then falls
back to OpenAI/Codex `gpt-6.3-astra` (`codex_responses`, priority 0,
`reasoning_effort: high`). `expert-other` orders Alibaba Token Plan
`alibaba_token_plan/qwen3.8-max` (priority 100, `22:00-08:00 UTC+8`) and
native xAI/OIDC `xai/grok-4.7` (priority 0). The alpha override moves
discounted `qwen3.8-max` to priority 110 and places stable
`alibaba_token_plan/qwen4-max` (`reasoning_effort: max`) at priority 100, both
for the same `22:00-08:00 UTC+8` window. `expert-other` does not include
managed xAI/OAuth, Cursor Grok, or Anthropic candidates.

## Maintained `auto-review` aliases

`auto-review` first references `auto-review-other` (priority 100), then uses
OpenAI `gpt-6-luna` (priority 90, `reasoning_effort: low`).

`auto-review-other` orders Z.AI Coding Plan
`zai_coding_plan/glm-5.3-flash` (priority 110, excluded Monday–Friday
`14:00-18:00 UTC+8`), then Alibaba Token Plan
`alibaba_token_plan/deepseek-v4.1-flash-1214` (priority 100,
on the Alibaba DeepSeek off-peak schedule). Both use low reasoning effort.

## Maintained `sota-openai` alias behavior

The `sota-openai` alias is compiled from `sota-openai.yaml` and currently has
one candidate: OpenAI/Codex `gpt-6.3-astra` (`codex_responses`, priority 100,
`reasoning_effort: high`). The generic `sota` dispatch selects
`sota-openai` for Codex and default origins. Its `grok` branch selects
`sota-xai`, whose order is native xAI/OIDC `xai/grok-4.7`, then managed
xAI/OAuth `oa_xai/grok-4.7`. Cursor Grok remains on `sota-cursor`.

## Candidate schedule windows

A candidate or `alias_reference` may carry an optional `schedule`. Two
mutually exclusive forms are accepted:

```yaml
schedule:
  start: "2026-07-01T00:00:00Z"
  end: "2026-07-15T00:00:00Z"
```

```yaml
schedule:
  start_time: "22:00:00"
  end_time: "08:00:00"
  utc_offset: "+08:00"
```

```yaml
schedule:
  start_time: "03:00:00"
  end_time: "23:00:00"
  timezone: "America/Los_Angeles"
```

Clock windows may add inclusive calendar-date bounds and weekday eligibility:

```yaml
schedule:
  start_date: "2026/09/01"
  end_date: "2026/10/20"
  start_time: "22:00:00"
  end_time: "09:00:00"
  timezone: "UTC"
  weekdays: ["tuesday"]
```

A date/weekday-only schedule is a whole-day calendar gate:

```yaml
schedule:
  start_date: "2026/09/01"
  end_date: "2026/10/20"
  weekdays: ["tuesday"]
```

Absolute windows stay UTC-only and closed-closed (`start <= now <= end`).
Clock windows require a local start time, local end time, and exactly one of
fixed `utc_offset` or an IANA `timezone`. They are half-open: the start is
included and the end is excluded. When `start_time` is later than `end_time`,
the window wraps midnight in the configured zone. Mixing the two forms,
omitting both offset and timezone, using a date-only value, or applying a
timezone-bearing clock time fails closed. `utc_offset: "+08:00"` is a fixed
offset; it is not host-local time and does not apply daylight-saving rules.
An IANA `timezone` such as `America/Los_Angeles` applies its daylight-saving
rules at selection time. For example, the Z.AI `03:00-23:00` eligibility
window blocks `23:00-03:00` at `06:00-10:00 UTC` during PDT and
`07:00-11:00 UTC` during PST.

Dates use `YYYY/MM/DD`; both bounds are inclusive. A daily schedule may
replace `start_time`/`end_time` with a `windows` list of clock pairs that
share the schedule's zone, weekdays, dates, and exclusion. Each pair must
start and end on the same local day, with `start_time` earlier than
`end_time`, and is half-open. The schedule admits the time when any
window contains it. Wrapping or equal clock pairs need the single
`start_time`/`end_time` form.

`except_dates` lists `YYYY/MM/DD` dates that bypass the weekday, date-range,
and clock gates. A listed date is treated as outside the positive window, so
the candidate is eligible when `exclude: true` and ineligible otherwise.

A clock window is owned by
the calendar day containing `start_time`, including the after-midnight portion
of a wrapping window; a whole-day gate uses the schedule zone's local calendar
day directly, or UTC when neither offset nor timezone is set. In the first
bounded example above, September 1 owns the interval through September 2 at
08:59:59 UTC, and October 20 owns its interval through October 21 at 08:59:59
UTC. `weekdays` accepts unabbreviated English names or `0` through `6`, where
Monday is `0` and Sunday is `6`; the schedule timezone's day that owns the
occurrence must match. `exclude: true` inverts a daily window, including its weekday match and
overnight anchor. The candidate is eligible when that positive window does
not contain the current time. Absolute windows cannot set `exclude`. The
default is false and is omitted from the canonical hash. Existing schedules
without `start_date`, `end_date`, `weekdays`, or `exclude` remain
unrestricted by these gates.

The schedule gate applies only to new affinity. Existing session owners are
still found through `include_out_of_schedule` membership.

An alias reference may also declare `provider_schedules`. Each entry names a
registered provider and a schedule window. During expansion, that window is an
extra gate on children of that provider. It does not replace the reference
schedule, rewrite the target alias, change candidate order, or change cooldown
identity. A provider without an entry keeps only its own gates. The same
provider cannot appear twice on one reference. `include_out_of_schedule`
preserves children that fail only this extra gate.

The provider-native credential boundary applies: Opus uses
`anthropic_messages` on both ingress projections and must egress exclusively
through Anthropic-native credentials. The Codex ingress excludes
`anthropic_messages` candidates, so Opus never routes through Codex/OpenAI
credentials; Terra uses `codex_responses` (projected to
`anthropic_openai_responses_adapter` on Anthropic ingress) and keeps its
OpenAI/Codex credential domain on both ingresses.

## Maintained `sota-zai` alias behavior (CFG-021 + ZAI-009)

The public `sota-zai` alias is compiled from `sota-zai.yaml`. Codex
`POST /openai_passthrough/v1/responses` prefers Z.AI Coding Plan
`zai_coding_plan/glm-5.4` on
`codex_zai_coding_plan_chat_completions_adapter` (priority 110), followed by
Alibaba Token Plan `alibaba_token_plan/glm-5.4` (priority 100).
Coding Plan is Codex-only. Keep
`anthropic_route_family` absent on those candidates. Anthropic ingress
sees only the Alibaba leaf. This public alias has no schedule and remains
selectable at all times. Do not invent `aawm-sota-zai` or `sota-zcode`.
Do not add this alias to `sota.yaml` TUI dispatch.

## Maintained `sota-meta` alias behavior

`sota-meta` routes to `muse-wonder-1.0-contributor` through the native Muse
Code gateway with the configured Muse credentials and the caller's requested
reasoning effort.

## Codex passthrough alias catalog (CFG-023)

Non-Codex-native `GET /openai_passthrough/v1/models` lists compiled YAML
aliases from the active routing snapshot. That local catalog GET
registers the AAWM access-log replacement so leftover uvicorn
`INFO: … "GET /openai_passthrough/v1/models"` lines are suppressed
the same way as alias Responses POSTs. Usage is
`POST /openai_passthrough/v1/responses`. Generic `/v1/chat/completions` is
not an alias ingress. The snapshot includes `basic-other`, `work-other`,
`auto-review-other`, `sota-zai`, and `sota-meta`. Non-Codex-native GET
also lists served concrete provider ids with mode/context/cost from the
bundled cost map or `aawm_reference_pricing`. Provenance is explicit and
is not invoice cost. Cursor Grok is distinct from `oa_xai/grok-4.6`.
Usage remains `POST /openai_passthrough/v1/responses`. omp should point at
this passthrough (sibling client config; not committed here).

Ohmypi catalog discovery GETs under `/openai_passthrough`
(`model_group/info`, `model/info`, `v1/model/info`, `v2/model/info`)
are not CFG-023 `/models`. `openai_proxy_route` registers the same
access-log replacement with `suppress_all_statuses=True` and returns
404 without forwarding. Native `GET /model_group/info` (and unprefixed
`/model/info`, `/v1/model/info`, `/v2/model/info`) leftover uvicorn
ACCESS is suppressed by `AawmHealthAccessLogFilter` for all statuses,
including 500 when `prisma_client is None`. Do not add these paths to
harness leftover_uvicorn `allow_paths`.

## Provider-native credential boundary

Anthropic/Claude model traffic must egress exclusively through
Anthropic-native provider routes with credentials accepted for that native
route. If the native Anthropic route or credential is unavailable, the
system fails closed with an explicit routing/authentication error.

Cross-provider egress (Codex OAuth, ChatGPT backend-api, OpenAI adapters)
for a resolved Anthropic/Claude upstream model is prohibited and treated as
a terms-of-service violation. This rule applies to normal routing, fallbacks,
retries, cooldown recovery, probes, and acceptance harnesses.

## Restart, refresh, and recovery semantics

- **Routing snapshot lifetime**: once activated, the routing snapshot lasts
  until a **successful refresh** replaces it or the worker **restarts**. A
  failed refresh preserves the last-known-good snapshot.
- **Refresh request**: an empty body or JSON object without `yaml` reloads
  the canonical directory. An object with a string `yaml` field compiles that
  inline configuration. Malformed nonempty JSON, non-object JSON, and a
  present non-string `yaml` field return a sanitized 400 before source
  loading or compilation.
- **Directory refresh**: re-scans and compiles the complete canonical
  directory, so host-side file additions, removals, and edits can take effect
  without a restart. It uses the startup inventory revalidation check and
  preserves the active snapshot and prior startup source-file metadata if
  drift is detected. Synchronous loading and compilation run on a worker
  thread. After work is scheduled, request cancellation is propagated only
  after the worker finishes, while the per-process refresh lock remains held.
  This prevents a later refresh from publishing ahead of an earlier worker.
  Transactions are serialized within each process; there is no cross-worker
  consensus (see
  [Multi-worker refresh consensus](#multi-worker-refresh-consensus)).
- **Restart**: the startup loader re-scans and compiles the complete canonical
  directory. Recovery from a failed startup still requires a worker restart.
- **Invalid hot refresh**: if a runtime refresh attempt encounters invalid
  config, the active last-known-good snapshot is preserved. No restart is
  needed; routing continues on the prior valid definition.
- **Semantically unchanged refresh**: reports `unchanged` and preserves the
  same active definition (same `config_hash`, same `config_epoch`).
- **Recovery after failure**: requires a config fix followed by a worker
  restart. A failed startup clears the snapshot; there is no automatic retry.

## Read-only container mount

`docker-compose.dev.yml` bind-mounts the canonical directory **read-only**
(`./litellm/proxy/aawm_alias_config:/app/litellm/proxy/aawm_alias_config:ro`).
This blocks **container-side** writes to the config tree. It does **not**
prevent host-side edits to the bind-mounted source. A successful
default refresh observes host-side additions, removals, and edits; otherwise
they load on the next restart.

## CFG-017 source identity and parity contract

For dev parity, `litellm-dev` must load alias-config only from the canonical
`aawm_alias_config` directory in the current checked-out workspace. The
compose mount source (`./litellm/proxy/aawm_alias_config`) must therefore be the
same canonicalized source for every startup and refresh attempt.

Contract-level parity checks for operators are:

1. `docker-compose.dev.yml` contains exactly the mount
   `./litellm/proxy/aawm_alias_config:/app/litellm/proxy/aawm_alias_config:ro`.
2. The mount source resolves to the current repo checkout path
   (`$compose_dir/litellm/proxy/aawm_alias_config`) and no alternate source
   path is used.
3. The preflight inventory path used by startup is the mounted destination
   `/app/litellm/proxy/aawm_alias_config` (no other alias-config source is
   consulted).

The later runtime preflight should compare the host source mount identity
(`realpath` of `compose_dir/litellm/proxy/aawm_alias_config`) against the
expected checkout path and compare startup inventory identity metadata from the
two-pass scan (`root_st_dev`, `root_st_ino`, `root_st_mtime_ns`,
`root_st_ctime_ns`) to guarantee the mounted source did not change before
activation.

## Production parity

`litellm-dev` is the implementation and acceptance environment. Production
parity is enforced during the release process; see [PROD_RELEASE.md](../PROD_RELEASE.md).
The dev compose mount and startup wiring here are the reference
implementation.

## Cooldown-clear operator contract (CFG-004)

The implemented operator ingress for clearing alias-routing cooldown state is:

```
POST /aawm/alias-routing/cooldowns/clear
```

This is the only supported clear path. There is no GET, wildcard/global clear,
or supported Redis/DB side channel.

### Authentication and topology

The request must pass both the authenticated proxy path and explicit checks:

- the authenticated token has `PROXY_ADMIN`;
- the token is the configured LiteLLM master key, compared by safe hash;
- `AAWM_ALIAS_ROUTING_COOLDOWN_CLEAR_SINGLE_WORKER=1` is set literally.

Missing or malformed delegated auth, a missing master key, a non-master token,
or a closed topology gate fails closed. The gate is single-worker only; this
endpoint does not claim multi-worker support. `docker-compose.dev.yml` wires
the flag for the single-worker `litellm-dev` environment and labels that
environment `litellm-dev`.

### Strict request and resolution

The JSON object accepts only string fields `ingress`, `alias`, `provider`, and
`model`. `ingress` is required and must be `codex` or `anthropic`. The target
is exclusive: use `alias`, or use both `provider` and `model`. Combined,
partial, empty, extra, or non-string fields are rejected. Raw keys, hashes,
namespaces, patterns, global-clear fields, and internal identifiers are
forbidden.

Resolution uses only the active routing snapshot. Unknown targets are
rejected. Exact provider/model matches resolving to multiple distinct
identities or route-family projections are ambiguous and rejected. Codex
uses `route_family`; Anthropic uses `anthropic_route_family` and fails closed
if that projection is unavailable.

### Clear semantics and response

After snapshot resolution, each identity is reserved before local or durable
inspection. The local lane index and authoritative durable identity membership
are then unioned, in-flight publication intents are drained with a bounded
wait, and prior state is inspected. Mutation uses sorted per-key barriers,
the family mutation lock, then sorted probe locks. Durable state is removed by
an atomic compare-and-clear transaction. Local cooldown-derived state and
lane-index entries are invalidated, followed by strict durable, identity,
local-state, and local-index postcondition checks.

Responses include `result`, `family`, `target_description`, `ingress`,
resolved provider/model/route-family `candidates`, `keys_cleared`,
`members_removed`, `affinity_preserved`, `prior_state_source`,
`bounded_remaining_ttl_seconds`, `environment`, `namespace`, and
`timestamp_utc`. `result` is `cleared` or idempotent `not_active`; the latter
is returned only after authoritative absence proof. Missing cache, Redis
errors, transaction uncertainty, membership drift, publication-drain timeout,
or failed postconditions fail closed. Each HTTP exit emits one sanitized audit
event with target, candidates, ingress, result, prior source/TTL,
environment, namespace, and bounded error code. Secrets, credentials, raw
keys, hashes, and traceback locals are excluded.

There is no dry-run parameter or inspection-only endpoint. Clearing stale
state is safe after quota replenishment but does not replenish provider quota,
budget, or rate limits; an upstream that remains exhausted can recreate
cooldown state. The endpoint performs no provider traffic and does not restart
workers.

### Operator procedure

There is no dry-run parameter or inspection-only cooldown endpoint. The clear
request mutates local state and durable state; do not use it as a probe.

Perform this non-mutating preflight first:

1. Confirm the target environment is the single-worker `litellm-dev` proxy and
   that `AAWM_ALIAS_ROUTING_COOLDOWN_CLEAR_SINGLE_WORKER=1` is configured.
2. Check the implemented readiness surface:

```bash
curl -sS http://127.0.0.1:4001/health/readiness
```

Require HTTP 200 and inspect `aawm_alias_config.state=active`, the expected
`environment` outside the response if your deployment labels it, and the
snapshot's `config_hash`, `config_version`, and `aliases`. The requested alias
must be listed there. Readiness does not expose cooldown membership or TTL.
There is no supported remote Redis inspection command or raw-key/hash
procedure for CFG-004.
3. For an exact provider/model request, inspect the same active configuration
   source that produced the snapshot:

```bash
rg -n -C 2 'alias:|provider:|model:|route_family:|anthropic_route_family:' \
  litellm/proxy/aawm_alias_config/
```

Use only the provider and model values in that schema, and use the matching
`route_family` for `codex` or `anthropic_route_family` for `anthropic`. Do not
infer a target from a Redis key. Confirm the upstream quota issue has been
addressed before clearing. The source inspection cannot prove current
cooldown membership or TTL; those are available only in the clear operation's
sanitized result.
4. After the preflight evidence is recorded, send the master key with one
   strict request:

```bash
curl -sS http://127.0.0.1:4001/aawm/alias-routing/cooldowns/clear \
  -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
  -H "Content-Type: application/json" \
  -d '{"alias":"basic","ingress":"codex"}'
```

An exact target uses the actual snapshot identity:

```json
{"provider":"openai","model":"gpt-6-luna","ingress":"codex"}
```

5. Require `cleared` or `not_active`, inspect the returned candidates, source,
   TTL, environment, and namespace, and correlate the sanitized audit event.
   Do not treat a 409/503 as a successful clear.

## Failure-action shadow mode (D1-586)

Alias routing classifies failures into the open `FailureEvent` vocabulary and,
separately, maps each class to a configurable action (`observe`, `retry_same`,
`failover`, `cooldown`, `terminal`, `redispatch`). The first delivery emits only
a deterministic **shadow** decision on retryable attempt records as
`shadow_failure_action` so operators can compare current cooldown/retry behavior
with the mapped action. Enforcement of class-keyed retry/failover remains
**disabled**; client and unknown-origin events stay non-cooling and
non-retryable regardless of the mapped action.

## Multi-worker refresh consensus

Explicitly **out of scope**. Each worker performs its own deterministic
directory load at startup. There is no cross-worker coordination, distributed
lock, or consensus protocol for config activation.

## Snapshot-only alias authority

AAWM alias names and candidate sets come only from the active compiled YAML
snapshot. There is no built-in candidate table and no startup or no-snapshot
fallback. Missing, failed, or inactive config fails closed with empty candidate
sets and blocked readiness.

A name that is absent from the snapshot is an ordinary unknown model identity
and follows the same generic snapshot lookup failure as every other absent
name. No identity-specific recognition, rejection, redirect, or compatibility
path applies.

Generate a standalone comparison report for the alpha and production trees.

```
LITELLM_LOCAL_MODEL_COST_MAP=True ./.venv/bin/python scripts/aawm_alias_report.py --output /tmp/aawm-alias-report.html
```

The command compiles the effective alias trees from `litellm-alpha` and
`aawm-litellm` using bounded `docker cp`, then reads their readiness endpoints.
Pass `--alpha-config-dir` or `--production-config-dir` to compile an existing
offline directory instead of Docker for that side. Override the readiness URL
options as needed. The report marks runtime readiness as unavailable rather
than treating a compiled tree as verified.

## Cohere source identity (COHERE-001)

The AAWM direct Codex Cohere alias route is a **direct, native provider lane**,
not routed through OpenRouter or any other proxy egress. It uses the Cohere API
with `https://api.cohere.com/v2/chat` as the default endpoint. The effective
endpoint may be validated as native Chat V2 on `api.cohere.com` or
`api.cohere.ai`. The provider/lane identity is `cohere` / `cohere_native`.
Codex-shaped ingress selects the `codex_cohere_chat_completions_adapter` route
family. This is a Codex adapter route to Cohere's native API, not an OpenRouter
route.

### Provider identity

- The direct Codex Cohere alias route must originate from the Cohere-native
  provider route. Cross-provider routes (e.g. through OpenRouter, Codex OAuth
  adapters, or ChatGPT backend-api) are not direct Cohere alias traffic.
- Proven selection/attempt metadata is limited to the alias, provider, model,
  route, and lane. The route-rollup endpoint label may also identify the
  endpoint. Aliases that include Cohere candidates set the exact `model` string
  and `provider: cohere` in YAML; the selected route family is
  `codex_cohere_chat_completions_adapter` and the lane is `cohere_native`.
- `provider-cohere` exposes the direct Cohere lane. `provider-openrouter`
  exposes `openrouter/nvidia/nemotron-3-ultra-550b-a55b:free` through
  OpenRouter. Capacity, errors, and cooldowns are tracked per provider lane.
- Historical requests to `openrouter/cohere/north-mini-code:free` also
  belong to the OpenRouter lane.
- The Cohere adapter removes transformer-added function-tool `strict` descriptors
  before Chat V2 egress while preserving nested JSON Schema fields, including a
  property named `strict`.

### Credential cooldown scope

Direct Cohere alias cooldowns keep three explicit scopes. Authentication
(HTTP 401/403), billing exhaustion (HTTP 402), and monthly quota failures
share one credential sentinel. Per-model RPM stays on that model's cooldown
key. Validation and cancellation publish no cooldown.

The sentinel is a truncated SHA-256 of the key the failed attempt selected,
shaped `cohere:credential:<12 hex>`. Failure publication writes that captured
fingerprint as `cohere:__credential__:<sentinel>` through the existing memory
and durable cooldown stores. It does not re-read the canonical key at
publication time, so a key change while a request is in flight cools only the
key that request used. Later sibling selection checks the key that would be
used for the new attempt, so the replacement key stays eligible. A different
key has a different sentinel. Other providers do not use it. A missing
credential stays on an unscoped sentinel and cannot publish a shared cooldown.
A 429 that mentions a trial, or a monthly-trial plan, together with a
per-minute rate limit stays on the model key. Exhausting an explicitly
per-minute quota while naming that plan, or beside a separate monthly-usage
figure, also stays on the model key. Credential scope for HTTP 429 requires
exhaustion of the monthly quota or capacity itself.
Raw credentials never enter the sentinel, cooldown keys, logs, or public error
details. How long a stored cooldown lasts remains the existing cooldown
duration; this scope decision does not choose a monthly reset horizon.

For COHERE-002 usage observations, the source identity is limited to accepted
direct Codex Cohere terminal HTTP 200 `/v2/chat` calls with
`provider=cohere`, `lane=cohere_native`, and
`credential_scope=cohere_trial_default`. Calls are counted once by stable
`litellm_call_id` in `public.locally_counted_accepted_calls`. Display snapshots
still go to `rate_limit_observations` as `source=locally_counted`. OpenRouter
free daily remains on the `session_history` meter until a later cutover;
OpenCode Zen and NVIDIA NIM have no local numeric policy in this commit.
Anthropic adapter integration and Anthropic testing or acceptance are not part
of this Cohere contract. Migration, deployment, and authenticated acceptance
remain separately authorized.

### Dev compatibility key

- Canonical runtime credential environment variable: **`COHERE_API_KEY`**.
- The legacy **`COHERE_KEY`** is retained only as a dev-time compatibility
  fallback. It does not appear in production deployments. Do not introduce new
  references to `COHERE_KEY`; prefer `COHERE_API_KEY` consistently across new
  code, configs, and documentation.
