# PC16 Cache Comparison

`litellm/integrations/aawm_session_history/pc16_cache_comparison.py` compares
two bounded attempts. It does not call a provider, read a live prompt cache,
or change routing. The published evidence object remains
`metadata.pc16_cache_evidence_v1`. This module owns the comparison object
returned by `build_pc16_comparison`.

## Predecessor

The predecessor is chosen at dispatch from attempts already durably accepted.
It is the nearest prior attempt, in dispatch order, that was accepted and
completed, with the same trusted principal, environment, session digest,
provider, model, and account-scope digest. Building a history record does not
advance that predecessor. It is recorded only after durable terminal
acceptance of a completed primary. A later flush of an older attempt does not
replace a newer eligible predecessor. Two attempts that both have dispatch
timestamps still order by those timestamps, so a late flush of an older
stamped attempt does not jump ahead of a newer stamped send. A compaction
with no dispatch timestamp is placed at the newest stamp already accepted.
It does not sort after later stamped sends. Those later sends match the
newest post-compaction predecessor. The boundary still stops a match across
the compaction. An unstamped compaction with no accepted stamp stays
unorderable and does not sit after later stamped sends once a stamped
compaction establishes a boundary. It still blocks a delayed send that has
no demonstrated order across that first unstamped compaction. A different
trusted principal does not share that
predecessor. A restart leaves the in-process registry empty. Each session
chain keeps at most 32 newest eligible attempts and the compaction boundary
that still gates them. Older eligible attempts are dropped. The registry
also keeps at most 128 session keys and evicts the key whose newest
acceptance sequence is oldest. That eviction is not a time TTL. Neither cap
is the 600-second comparison gap convention or a provider cache TTL. When
the 32-attempt cap drops an older prefix, the oldest retained attempt is
not the first follow-up; that flag stays unknown. The first tool-result
follow-up is a distinct flag from a later turn. Registry eviction or the
32-attempt cap is not that first follow-up and is not a new session.

The callback carries one server-built digest, the hashed `token`, only
when `UserAPIKeyAuth.check_api_key` itself hashed an `sk-` key or a JWT.
That digest is not also stored as `api_key`, `api_key_hash`, or
`user_api_key_hash`, and it is not copied into both callback kwargs and
`litellm_params`. A hash-shaped token is not sufficient.
`_authenticated_principal` reads that object's `token` first, then
`api_key`, then those two hash fields. It ignores metadata. A
caller-supplied hex string, a `hashed-jwt-` prefix, or a metadata hash is
not provenance. The unverified pass-through flag omits the projection even
when the echoed bearer hashes to 64 hex. Any other raw string is not a
principal, and the projection is omitted. Anonymous and unverified auth
are `identity_unavailable`. Provider account scope stays a separate
verified digest, not this principal. Logging metadata stays distinct from
this principal.

Overlap, proxy response-cache hits, and incomplete terminals are not
predecessors. After a scope switch, a later return to the old route does not
use the pre-switch attempt. Compaction state is known before classification.

These are not predecessors: retries, fallbacks, parallel branches,
reservations, unsent attempts, and any terminal outcome other than
`completed`. A later retry compares with the last accepted completed primary,
not with the failed try. A nearer completed retry or parallel branch is also
skipped.

Compaction is a boundary, not a content predecessor. If the current attempt or
the nearest prior content attempt is compaction, there is no predecessor and
the comparison reason is `compaction_boundary`.

A nearer accepted completed attempt whose trusted principal, account,
provider, model, environment, or session differs is not skipped in favor of
an older match.
Key rotation is an `account_scope_digest` change. The caller records
`scope_mismatch` when that nearer attempt existed but failed scope. No
baseline yields `missing_baseline`. This comparison does not produce
`first_request`. There is no false match.

`retention_expired` is an explicit flag supplied on the candidate. The walk
stops at that candidate. An older attempt is not accepted in its place, and
the reason is `retention_expired`. The ten-minute gap convention is not
retention expiry.

A set `diagnostic_error` makes the comparison unavailable with reason
`diagnostic_failure` and does not raise.

## Prefix and fields

The predecessor message fingerprint is compared with the same-length prefix of
the current fingerprint. `append_only` is true only when that prefix is
identical and the current fingerprint is at least as long.
`first_changed_position` is the first index that differs, or null when the
prior prefix matches. `matched_prior_length` is the prior length when that
prefix matches, otherwise the length of the matching lead.

Digest fields use `missing` when both sides lack a value, `new` when only the
current attempt has it, `removed` when only the predecessor has it, `equal`
when the digests match, and `changed` otherwise. Provider, account, and model
use the same rule on their bounded identity values. Unavailable comparisons
leave each field null. Null is not a `missing` or `equal` classification.
`missing` on both sides is not a material difference. `removed` counts as one:
instructions are `prefix_changed`, and tools or the cache key are
`tool_or_key_changed`.

When the current attempt carries both an ingress fingerprint and an outbound
fingerprint, those lists are compared the same way. Both digests use one
private domain, so identical bodies are `identical` and different bodies are
`changed`. One missing list leaves `ingress_outbound` null.
`proxy_server_request.body` is the original ingress copy. It is not the
final outbound serialization. The outbound fingerprint comes from the body
captured at provider send after transformation. If that send body is absent
the reason is `final_wire_unavailable` and ingress text is not matched.

Fingerprints longer than the retained bound of 40 are not truncated into a
prefix match. The comparison is `unavailable` with reason
`comparison_exceeded_bound`.

`observed_difference` is `identity_changed` for provider, account, or model;
then `prefix_changed` for the message prefix or instructions; then
`tool_or_key_changed` for tools or the cache key; then `settings_changed` for
settings, session headers, or retention. A provider-reported cause is copied
onto the comparison and is not an observed difference. `backend_placement`
stays `unknown`.

`gap_seconds` is the current dispatch `started_at` minus the predecessor
`completed_at` when both are epoch seconds. A missing predecessor completion
is not replaced with `start_time`. That predecessor stays incomplete or
overlapping and is not a warm content predecessor. The gap does not by itself
make the comparison unavailable.

## Ten minutes and first follow-up

`ten_minute_convention_seconds` is `600`. That constant is a comparison
convention for readers of the evidence. It is not a provider cache TTL, and
this module does not apply it as one. It is not retention expiry and it is
not the 32-attempt in-process chain cap.

Whether the first follow-up in a session should be classified as a miss is a
classification concern. This module does not implement that classification.

## Privacy

`digest_pc16_text` returns a scoped HMAC-SHA256 hex digest. The key is
process-stable. Provider-account hashes in this fork are unkeyed fingerprints
of the selected credential, so they do not supply an HMAC server secret. When
`LITELLM_SALT_KEY` or `LITELLM_MASTER_KEY` is set, the key is derived from
that deployment secret. Otherwise the process uses a random key. The raw text
is never the key and is never returned.

`bound_pc16_request` accepts already-split fields and digests raw strings
before storage. It drops raw messages, tool schemas, authorization headers,
bearer tokens, API keys, and user labels. Stored content fields are digests.
`cache_key_digest` and `comparison.fields` for `tools` and `cache_key` are
safe derived values and are kept. Full cache keys are not. Caller-supplied
`pc16_cache_evidence_v1`, comparison, and classification metadata are
discarded before the diagnostic is computed, including when a later step
raises. The stored object is the server diagnostic only.
The accounting owner may set `retention_expired` on the bounded attempt; that
flag is boolean and is not a secret.

## Route limit

Muse direct and `sota-meta`, and Nous direct and its aliases, use this same
comparison once upstream attempt identity exists. This module does not probe
live Muse or Nous. It compares bounded attempts the accounting owner supplies.
It does not change Nous routing.
