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
is case-insensitive. The raw header is not stored.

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
`validation`, `synthetic`, or `unknown`.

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
5. Scope change, a different session, or a same-session gap over
   600 seconds: `cold`.
6. A predecessor with `append_only` true: `warm`.
7. No predecessor: `cold`. `first_followup` is null.
8. Otherwise `unknown`. A predecessor that is not append-only is
   not warm.

On the warm path, `first_followup` is the boolean argument. True is
the first warm follow-up. False is a later warm follow-up. A
non-boolean argument is null. Other phases do not copy that flag,
except post-compaction, which is false.

Session relation, independent of the phase winner:

- `scope_changed`: `scope_change`, and the phase rule above makes
  the phase `cold` unless an earlier phase rule already matched.
- Otherwise `same_session` false: `new_session` and phase `cold`
  on the same terms.
- Otherwise a same-session gap over 600 seconds: `idle_gap` and
  phase `cold` on the same terms.
- Otherwise: `same_session`.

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
