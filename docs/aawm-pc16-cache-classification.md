# PC16 cache classification

`build_pc16_classification` assigns workload and phase for
`metadata.pc16_cache_evidence_v1`. It does not write the database.
Prompt text, one-off id lists, and UUID shape are not inputs. Alias
and model text are not inputs. An unlabeled request is workload
`unknown`, source `absent`. `attempt_id` and `terminal_outcome` do
not make it ordinary.

`classify_pc16_historical` is pure and does not write. An explicit
workload label plus a reason is kept. With no authoritative workload
evidence the result is workload `unknown`, source `absent`,
confidence null, and reason `insufficient_evidence`. Timestamps alone
never become a label.

## Validation header

Cache-nightly sends request header `x-aawm-cache-validation` with
value exactly `1` (the integer 1 or the string `1`). Header matching
is case-insensitive. The raw header is not stored and is not
forwarded. Cohere's outbound header map stays empty.

Cohere, OpenCode, and Grok-native replace the outbound header map.
Before that replacement, a verified ingress header is recorded on
the request state when the stamp is given that request. It is not
written as `pc16_server_validation_marker` and it is not stored by
metadata dict identity. The production history builder does not
receive the request. While the server still has the request, it
copies reduced evidence onto the logging kwargs that builder
already receives: the workload kind and whether this call was
marked validation. That value is not the FastAPI request, the auth
object, the body, or a dict id. Classification reads it from those
kwargs when `request` is omitted. An echoed header, a caller
string, and a plain dict copied into metadata stay absent. A
second callback that was not given this call's reduced evidence
does not become validation. Passing the request still reads the
same state. The outbound body and a caller metadata field are not
sources.

Value `1` sets `validation_marker` to `present`. When that marker
decides the workload, the workload is `validation`, source
`ingress`, reason `validation_marker`, and confidence null. It
wins over ordinary traffic, including an explicit trusted launch
of `ordinary`.

It does not win over an explicit trusted launch of `subagent`,
`auto_review`, `memory`, or `synthetic`. Both signals together are
ambiguous: workload `unknown`, source `absent`, reason `ambiguous`,
confidence null. `validation_marker` stays `present`. A trusted
launch of `validation` stays source `trusted_launch`; the marker
stays present and is not a conflict.

Any other value, including `0`, or a missing header sets
`validation_marker` to `absent`. That request is an unmodified client
and is not validation. A missing or other header does not select
`ordinary`.

## Workload

`workload` is `ordinary`, `subagent`, `auto_review`, `memory`,
`validation`, `synthetic`, or `unknown`. Caller `workload_type`,
including `agent_memory`, is not a launch label. The shipped
accounting path ignores caller `is_ordinary`, `is_subagent`,
`is_auto_review`, `is_memory`, and `is_synthetic`. Ordinary is
positive. The server stamps it only for a verified server launch or
an evidenced server route, and only when child, review, and memory
context is unambiguous. A launch is a server-hashed principal on a
request the server did not mark `aawm_prompt_cache_auth_unverified`.
The route is the inventory bind the server already recorded.
Originator, user-agent, an echoed bearer, `user_id`, and that
unverified flag are not either one. Codex-native header checks
remain routing and are not workload evidence. The bind proves the
route. It does not prove ordinary work when child context is
unresolved. The unverified flag keeps that bind from standing in
for a hashed principal. Source is `ingress`, not `trusted_launch`.
An empty `UserAPIKeyAuth`, `/v1/chat/completions`, a caller
boolean, a body alias, or `thread_source` cannot set that kind.
Auto-review uses its own kind only after the server resolves that
alias or records the auto-review parent session. That verified
auto-review route is the server review control. Stock ingress does
not pass a server child value. Inventory found no positive server
child launch beyond caller hints on permissive alpha, so that stock
classification stays unresolved. A client `x-openai-subagent`
header, user-agent, or originator is not a child association. With
no server association, that client claim stays `unknown`: not
ordinary and not subagent. Quota exemption is model review policy.
It does not select `subagent`, and forwarding the exempt-model
header does not either. The memory kind wins alone, so a memory
request does not become ordinary or ambiguous when another kind is
also present. The kind and the validation decision stay on the
request until the logging kwargs are built. Session history then
reads the reduced evidence on those kwargs. Streaming success and
streaming failure copy the same kwargs onto the logging object and
use that builder. A new metadata dict does not inherit another
request's validation or workload. Omitting both the request and
this call's reduced evidence does not keep the previous label.
They are not object tokens or `pc16_server_validation_marker`
strings in the body, so an ordinary, validation, or
validation-unverified stamp keeps the fingerprint of the unstamped
body. A copied body stays unlabeled unless that callback's logging
kwargs carry this call's reduced evidence. The Muse early return
does not change the Muse route. A caller string or boolean stays
unknown. Logging and durable JSON drop only process-marker keys,
even when the value is a copied object `safe_json_dumps` would
stringify. Unrelated keys stay, including non-string keys. A value
with no marker is not copied. Classified flags remain. The builder
still treats an explicit `launch_workload` argument as
`trusted_launch` and one explicit ingress flag as `ingress`.

Ordinary is verified for a server-hashed principal and for an
inventory bind with no child claim, on the Codex responses
passthrough, when that reduced evidence reaches the history
builder. This baseline does not cover a stock server child launch.
Unverified auth, originator, a permissive bearer, and a client
subagent header stay unknown.

`workload_source` is `trusted_launch`, `ingress`, `inferred`, or
`absent`. `workload_confidence` is `high` or `low` for `inferred`
and null otherwise.

Resolution order:

1. A timing-only side channel is workload `unknown`, source
   `absent`, and phase `unknown`. It is not a cache miss. The
   validation marker is still reported from the header.
2. A present marker plus a trusted launch of `subagent`,
   `auto_review`, `memory`, or `synthetic` stops at the ambiguous
   result in the validation-header section.
3. A present marker otherwise decides `validation` from ingress,
   except a trusted launch of `validation`, which stays
   `trusted_launch`.
4. Otherwise `launch_workload` in the enum, except `unknown`, is
   source `trusted_launch` with null confidence. `ordinary` is
   ordinary only from this trusted launch or from `is_ordinary`.
5. Otherwise exactly one of `is_ordinary`, `is_subagent`,
   `is_auto_review`, `is_memory`, or `is_synthetic` is that
   workload from ingress. More than one is `unknown`, source
   `absent`, reason `ambiguous`. `is_memory` covers memory and
   consolidation. Consolidation is not its own workload.
6. Otherwise an `inferred` mapping with workload, reason, and
   confidence `high` or `low` is source `inferred`. The reason and
   confidence are kept. A partial inference is not evidence.
7. Otherwise workload is `unknown` and source is `absent`.
   `attempt_id`, `terminal_outcome`, prompt text, UUID shape, and
   id lists do not select `ordinary`.

Compaction is phase `compaction`. It is not a workload and does not
change workload.

## Phase and session relation

`phase` is `cold`, `warm`, `compaction`, `post_compaction`,
`overlap`, or `unknown`.

`session_relation` is `new_session`, `idle_gap`, `scope_change`,
`same_session`, or `unknown`. These fields are separate. Relation
answers how the call sits in the session. Phase answers the cache
comparison class.

`ten_minute_convention_seconds` is always 600. A same-session gap
strictly greater than 600 seconds is an idle gap for comparison
only. It is not a provider cache TTL. A gap of exactly 600 seconds
is not an idle gap.

Phase uses the first match:

1. Side channel: `unknown`. Do not report this as a cold miss.
2. `is_compaction`: `compaction`. `first_followup` is null.
3. `prior_was_compaction` when this call is not compaction:
   `post_compaction`. That call is not the first tool follow-up,
   so `first_followup` is false.
4. `overlap`: `overlap`.
5. Scope change, or a same-session gap over 600 seconds: `cold`.
   `same_session` false is phase `unknown`. It is not a new session.
6. A predecessor with `append_only` true: `warm`.
7. No predecessor while the call is still the same session:
   `cold`. `first_followup` is null.
8. Otherwise `unknown`. A predecessor that is not append-only is
   not warm.

On the warm path, `first_followup` is the boolean argument. True is
the first warm follow-up. False is a later warm follow-up. A
non-boolean argument is null. Other phases do not copy that flag,
except post-compaction, which is false.

Session relation is not read from `comparison.reason`.
`missing_baseline` is not proof of the same session.
`scope_mismatch` is not proof of a different session. The shipped
wire derives it from the trusted principal, session digest, and
durable predecessor:

- No durable prior attempt for that principal and session digest:
  `unknown`. Restart and registry eviction look the same. They are
  not a new session. `derive_pc16_session_relation` does not return
  `new_session`. The shipped evidence leaves phase unset so the
  report SQL can mark the session's earliest durable dispatch as
  history `new` and phase `cold`, and a missing predecessor that is
  not that first row as history and phase `unknown`.
- Same principal, session digest, provider, model, and account,
  with `gap_seconds` strictly greater than 600: `idle_gap`.
  600 seconds is only the comparison convention, not a provider TTL.
  The report maps stored `idle_gap` to history `idle` and phase
  `cold`. A gap over the report comparison window is that same pair
  when this relation was not stored.
- Same principal and session digest, but provider, model, or
  account digest differs from the durable predecessor:
  `scope_change`. A later return to the old provider does not use
  the pre-switch attempt as predecessor.
- Session digest or principal missing, or nothing that
  distinguishes a first attempt from the same session: `unknown`.
- Otherwise: `same_session`.

The report still maps a stored `new_session` to history `new` and
phase `cold`. This writer does not store that value. Stored
`idle_gap` is history `idle` and phase `cold` unless an earlier
phase rule already matched. `scope_change` stays phase `cold` on
this wire. Compaction stays a phase, not a workload, and the stored
evidence object keeps the phase enum when phase is set.

## Attempt identity and provider

`logical_request_id` and `attempt_id` are both kept. They may
differ and are not collapsed into one id. `dispatch_kind` and
`terminal_outcome` are echoed when provided. Terminal outcomes
`overlap`, `failed`, `cancelled`, and `unsent` stay distinct and
are not collapsed into each other or into phase.

`resolved_provider` is the upstream provider string. When that
value indicates xAI or Grok, including Codex-on-grok-build, the
resolved provider is `xai`. The alias never relabels the provider.
An alias that looks like OpenAI does not move a Grok upstream off
`xai`. Alias `nous` does not override a different upstream.
Upstream `nous` stays `nous`.

## Muse and Nous coverage

These files were read only and were not rewritten:

- `/home/zepfu/projects/litellm/.analysis/cache-rca-20261216-muse.csv`
- `/home/zepfu/projects/litellm/.analysis/cache-rca-20261216-nous.csv`

Neither file has workload, phase, or validation-marker columns, so
neither has authoritative workload or phase evidence.
`classify_pc16_historical` stays `unknown` with reason
`insufficient_evidence`. Coverage is incomplete. Labels stay
`unknown`. The sessions below are not a fabricated substitute for
the acceptance sets.

Muse: 23 calls and 6 distinct session HMACs (runs 1 through 6).
Gateway, TBH session, and thread HMACs match one to one.
Authoritative workload/phase evidence: 0. Unknown: all 6 observed
sessions. Acceptance asks about nine Muse probe sessions. Those
nine are not labeled in this file.

Nous: 73 rows in blocks `pilot`, `initial`, and `confirmation`,
with 18 non-empty `session_id_digest` values. 35 rows have an
empty digest and are not an extra identified session.
Authoritative workload/phase evidence: 0. Unknown: all 18 observed
digests. Acceptance asks about five Nous validation sessions.
Those five are not labeled in this file.
