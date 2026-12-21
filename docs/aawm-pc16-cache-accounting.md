# PC16 native prompt-cache accounting

`metadata.pc16_cache_evidence_v1` is stored on `session_history` for one upstream generation attempt. `schema_version` is `1`. Rows written before this contract have no object and stay valid. Nothing here rewrites those rows or backfills a zero into native evidence.

## Counts

`input`, `cached_read`, and `cache_write` each have `count`, `presence` (`present`, `missing`, `invalid`), `semantic_source` (`provider_usage`, `normalized_litellm`, `client_visible`, `absent`), and `state`.

`state` is `explicit_zero`, `positive`, `missing`, `invalid`, `unsupported`, `ineligible`, `error`, `cache_creation`, `proxy_response_cache`, or `unknown`.

Explicit zero is presence `present`, count `0`, and state `explicit_zero`. A database integer `0` with no native presence flag is `unknown`, not explicit zero. Missing terminal usage is `missing`. A non-integer counter is `invalid`.

Provider input shapes are normalized once. `input_normalized` is then true. Anthropic `cache_read_input_tokens`, OpenAI `prompt_tokens_details.cached_tokens`, and a LiteLLM usage object become one `cached_read`. Those read shapes are not added together. OpenAI `prompt_tokens` and Responses `input_tokens` already include cached tokens, so a cached count is not added again. Anthropic `input_tokens` excludes cache read and cache write, and those components are included once. A reconstructed zero does not override a stamped missing, and an unstamped nested dictionary is not explicit zero.

`cache_creation_input_tokens` and cache-write tokens set `cache_write.state` to `cache_creation` when positive. They are not provider reads. `proxy_response_cache` on `cached_read` is a proxy response cache, not a provider read.

## Identity

Each actual upstream send records `logical_call_id`, `attempt_id`, `attempt_ordinal`, `resolved_provider`, `wire_model`, `endpoint`, `alias` (null when direct), `environment`, `deployed_revision`, `terminal_outcome`, `dispatch_kind` (`primary`, `retry`, `fallback`, `parallel_branch`, `reservation`), `started_at`, and `completed_at`. The two clocks are UTC epoch seconds, or null. A sealed attempt uses its own `dispatched_at_utc` and `native_terminal_observed_at_utc`. `followup_started_at_utc`, another attempt, and the session-history row start or end are not copied. An unsent attempt keeps both clocks null. A sealed attempt and the callback for the same call id and ordinal are one dispatch; the accounting path does not mint a second attempt id. A failed primary callback whose row call id differs binds to the server-sealed primary on the same server logical id when the sealed attempt is ordinal 1, the callback is also a failed primary, and the wire model matches. The callback keeps its own row id and the sealed attempt keeps its original clocks and outcome. Retries and fallbacks keep that logical call id and use distinct attempt ids. `pre_send_aborted` and `synthetic` stay `unsent` and are not sends. A mirrored observation sets `mirrored_observation` and reuses the original attempt.

`account_scope` is `{status: trustworthy|unavailable, scope_digest}`. The digest is hex only, and only when this server already produced it from a verified provider account. A caller hex `account_hash`, `provider_account_hash`, or `scope_digest` is not that digest. Raw account labels are not stored. A missing account stays `unavailable` and is not a scope switch. Prompts, credentials, full cache keys, bearer tokens, and raw account ids are not stored.

The comparison reads bounded fingerprints taken from the prepared httpx body at the provider send. `complete_input_dict` stays the pre-call logging envelope and is not that send. `proxy_server_request.body` is ingress. A client `outbound_watermark` or `watermark_input_audit` is not a send. Without the server send receipt the comparison reason is `final_wire_unavailable`. `prompt_cache_retention` on the posted body is part of the retention digest.

Nous direct and openai-compatible aliases use the OpenAI SDK httpx client by default. That client stamps the receipt from the request it has built, immediately before send. `HTTPHandler` stamps the same receipt when the call posts through it, including OpenAI-like chat and the base HTTP handler. A caller-supplied httpx client this process did not create has no hook. The Codex adapter still does not stamp pre-acompletion kwargs. Credential preflight does not send.

Codex traffic whose upstream is xAI or `grok-build` is `resolved_provider=xai`. Nous is `nous` only when the upstream send says so, not because an alias contains Nous. Solar Mini under a compatibility adapter keeps that actual upstream name.

## Route inventory

`generation_route_inventory()` is a code inventory, not a live probe. `supported` means a send can fill counts from real usage. `unsupported` means the provider response has no native prompt-cache usage to read. `unobserved` means the route exists and this change does not claim a live row.

OpenAI Codex OAuth and direct OpenAI reads are supported. xAI Grok usage reads are supported. Timing-only `grok_side_channel` and `grok_prompt_cache_v1.side_channel` records are excluded from measured reads. Muse direct and `sota-meta`, Nous direct and aliases, Alibaba, and Z.AI are unobserved here. Kimi and Cohere can supply native read counts when their usage includes them. The inbound Codex `prompt_cache_key` those adapters drop is not a read.

## Failures

Comparison and classification are optional. If those calls fail, the attempt still records `comparison.reason=diagnostic_failure` or `classification.workload=unknown`. The generation is not failed by this attach path.
