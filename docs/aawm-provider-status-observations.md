# AAWM Provider Status Observations

## MS-031: shared Kimi native contract

The authoritative capture source is the Thoth installation at
`/home/zepfu/.kimi-code/bin/kimi`. Capture its current native contract locally;
a historical WSL installation is not the client authority. The `MS-032`
updater service and timer were disabled and inactive on October 20, 2026.
CLI self-update is separate from OAuth refresh and is not a prerequisite for
the managed contract. Recheck unit state before maintenance; updater
activation and descriptor publication require separate rollout authorization.

The Kimi usage poller is one consumer of the same sanitized native contract
descriptor used by managed chat, the Codex adapter, the Claude adapter, and
the raw gateway. The descriptor contains the exact endpoint
`https://api.kimi.com/coding/v1`, native client name/version, the native
`User-Agent` and header names, service-owned non-personal identity values,
issued/expiry timestamps, and an integrity digest. Managed model allowlisting
remains in existing `kimi_code` provider metadata/config and is not part of the
descriptor.

The descriptor contains no token, personal device, account, session, or caller
identity. Reject caller attempts to spoof its endpoint, native header/version,
freshness, digest, or identity fields. Replacement is validated and atomically
published without a LiteLLM restart. The configured host directory is mounted
read-only at `/app/kimi-descriptor`, and the consumer path is
`/app/kimi-descriptor/native-contract.json`.

The standalone image default
`LITELLM_KIMI_NATIVE_CONTRACT_REQUIRED=false` is compatibility mode. Managed
dev Compose defaults the gate to `true`. Required mode requires a resolved
Kimi identity, not a fresh descriptor. An expired but structurally valid
descriptor remains usable as the last valid identity and records sanitized
stale-source telemetry. If the descriptor is missing, malformed,
digest-invalid, endpoint-mismatched, version-incoherent, or hostile, installed
Kimi remains available through the conservative built-in identity with
sanitized source telemetry. Neither fallback may use generic `moonshot/*`,
API-key authentication, another provider, or another endpoint.

The descriptor does not define usage-to-chat correlation. Any such join must
be proved by the polling and persistence runtime evidence; prompt text,
caller-supplied identity, and model-name guesses are not descriptor join keys.

The provider-status sidecar records non-inference front-door health signals for
configured providers. It probes DNS, TCP/TLS, and optional ICMP paths, then
writes rows to `public.provider_status_observations`.

## COHERE-002: direct native usage observations

Accepted direct Cohere terminal HTTP 200 `/v2/chat` calls are counted exactly
once by stable `litellm_call_id`. The immutable event ledger is
`public.locally_counted_accepted_calls`; snapshots still go to
`rate_limit_observations` as `source=locally_counted`, not provider-reported.
Monthly usage is shared per credential with a locally enforced monthly limit of
1000; numeric `quota_used` is counted from `accepted_at`. RPM usage is
exact-model and is compared with model metadata. Missing or unknown RPM
metadata, and missing or non-numeric usage, remain unknown and do not block.
Stale or reset observations are ignored.

This contract applies only to `provider=cohere`, `lane=cohere_native`,
`credential_scope=cohere_trial_default`, and the direct Codex Cohere route.
OpenRouter free daily remains on the `session_history` meter until a later
cutover. OpenCode Zen and NVIDIA NIM have no local numeric policy in this
commit. Anthropic adapter integration and Anthropic testing or acceptance are
not part of Cohere work. Migration, deployment, and authenticated acceptance
have not been performed; each remains separately authorized.

`scripts/run_provider_status_observations_loop.py` emits one
`provider_status_observations_cycle` JSON line per cycle. The aggregate fields
include:

- `row_count`
- `success_count`
- `failure_count`
- `inserted`
- `skipped`
- `skip_error_class`
- `skip_reason`

When `failure_count > 0`, the cycle log also includes bounded
`failure_summaries`. Each entry contains only:

- `provider`
- `endpoint_key`
- `probe_type`
- `error_class`
- redacted and truncated `error_message`

The summaries intentionally omit raw metadata, provider payloads, prompts,
resolved IP details, and credentials. If more failed rows exist than the
summary cap, `failure_summaries_omitted_count` records how many failed rows were
not included in the log payload. All-green cycles omit the summary fields so
normal logs stay compact.

## Passive OAuth Credential Health

The sidecar can inspect the existing Grok OIDC, Codex OAuth, xAI OAuth,
Kimi OAuth, and Nous Portal OAuth credential files without refreshing or
modifying them. This mode is
intended for read-only consumers such as Thoth, where another host remains the
single credential writer but `provider_auth_observations` and
`provider_auth_current` still need fresh health state.

The inspection performs local file reads only. It does not acquire credential
locks, repair metadata, write files, or make network calls. Each non-Codex
provider emits one sanitized event. Codex emits one event per enabled inventory
record plus `codex_oauth_health_aggregate`. Health is `healthy` when every
enabled record is fresh, `degraded` when some remain usable, and `terminal`
when none are usable. Events omit credential paths, raw account IDs, and all
token values. Persisted rows use `source_task=provider_auth_health_poll` and
metadata flags `passive_read_only=true`, `network_calls=false`, and
`credential_file_mutated=false`.

Relevant environment variables:

- `AAWM_PROVIDER_AUTH_HEALTH_POLL_ENABLED`: enables the passive inspection.
  Defaults to disabled so existing credential-refresh ownership is unchanged.
- `AAWM_PROVIDER_AUTH_HEALTH_POLL_INTERVAL_SECONDS`: minimum seconds between
  inspections; defaults to `3600`.

For managed xAI OAuth, passive inspection is explicitly not a refresh-success
signal. It records local-file health and usability in separate metadata and
never sets `last_success_at`. When a scheduled refresh failure belongs to the
same stable `credential_identity` and `credential_generation`, the passive row
retains degraded refresh-state and sanitized scheduler error evidence even if
the old access credential is locally usable. A differing generation is reread
once to reject a stale snapshot, and the replacement is accepted only when its
stable identity still matches. Only a successful actual refresh or a confirmed
different usable generation clears the failed state and either exact terminal
suppression class, `invalid_grant` or `refresh_token_reused`. A failed refresh
also remains authoritative through later not-due scheduler cycles that make no
token-endpoint attempt. Other xAI refresh errors remain retryable and do not
receive terminal suppression.

## Cursor Agent Auth Refresh

The sidecar owns automatic maintenance of the Cursor Agent credential in
`/home/zepfu/.config/cursor/auth.json`. LiteLLM proxies mount that directory
read-only and only consume the replacement produced by the sidecar. The auth
task writes through the sibling
`/home/zepfu/.config/cursor/auth.json.lock` and atomically replaces the auth
file in place, so consumers observe the replacement without a restart.

The dev Compose task is enabled with:

- `AAWM_CURSOR_AGENT_AUTH_REFRESH_ENABLED=1`
- `AAWM_CURSOR_AGENT_AUTH_FILE=/home/zepfu/.config/cursor/auth.json`
- `AAWM_CURSOR_AGENT_AUTH_LOCK_FILE=/home/zepfu/.config/cursor/auth.json.lock`
- `AAWM_CURSOR_AGENT_AUTH_FILE_UID=1000` / `GID=1000` / `MODE=0o600`
- `AAWM_CURSOR_AGENT_AUTH_REFRESH_INTERVAL_SECONDS=300`
- `AAWM_CURSOR_AGENT_AUTH_REFRESH_BUFFER_SECONDS=300`
- `AAWM_CURSOR_AGENT_AUTH_FORCE_REFRESH=0`
- `AAWM_CURSOR_AGENT_AUTH_HTTP_TIMEOUT_SECONDS=30`

The interval is independent of `AAWM_PROVIDER_STATUS_INTERVAL_SECONDS`. When
an exchangeable `apiKey` is present, the sidecar calls the verified
`/auth/exchange_user_api_key` endpoint and persists the complete returned
credential shape, including `accessToken` and any provider-returned
`refreshToken`. It never executes or supervises the Cursor CLI. When only an
expired or near-expiry access token is available, or no exchangeable API key
exists, the task fails closed with sanitized credential-health evidence
rather than treating that token as usable. Optional Cursor Agent usage polling
remains a separate, disabled task.

## Deadline-Aware OAuth Refresh Scheduling

The scheduled Grok OIDC, managed xAI OAuth, Kimi OAuth, Codex OAuth, and
Nous Portal OAuth tasks
have two separate timing controls:

- The outer eligibility cadence is the provider-status loop cadence
  (`AAWM_PROVIDER_STATUS_INTERVAL_SECONDS`). On each eligible outer cycle, the
  sidecar performs a read-only credential inspection and derives
  `refresh_due_at` from the credential expiry and the provider refresh buffer.
  Managed Codex uses the earlier of its expiry-based deadline and 24 hours
  after issue when both timestamps are known. See the
  [Codex refresh deadline](aawm-oauth-credential-maintenance.md#oauth-refresh-deadline-contract)
  for buffer and missing-metadata rules. Other
  managed credentials retain `max(300, issued_lifetime_seconds * 0.5)` and
  the degraded `300`-second fallback when lifetime metadata is unavailable.
  Each provider reports its effective value as `refresh_threshold_seconds`.
  Eligibility cadence and refresh threshold are separate controls. A
  `refresh_not_due` inspection does not consume the endpoint-attempt throttle.
  A local or pre-network helper failure also
  leaves that throttle untouched and may retry on the next outer cycle. Every
  outer cycle reinspects the current credential pathname, including an inode
  replaced by an external credential writer.
- The actual token-endpoint attempt throttle is per task, and for Codex is
  isolated per inventory label. The scheduler passes an explicit
  `on_token_endpoint_attempt` callback to the refresh helper. The helper invokes
  that callback immediately before the outbound token endpoint request, after
  local validation, lock acquisition, and request construction. Only that
  callback updates the monotonic last-attempt timestamp. Legacy `attempted`
  summary flags are descriptive evidence and are not throttle authority.

Refresh events include sanitized scheduler evidence such as
`eligibility_checked_at`, `expires_at`, `refresh_due_at`,
`next_refresh_check_at`, `last_actual_attempt_at`, `actual_attempted`,
`actual_attempt_count`, `eligibility_cadence_seconds`,
`refresh_attempt_interval_seconds`, `refresh_buffer_seconds` or
`refresh_threshold_seconds`, `credential_health`, `usable`, and redacted
error fields. The result classes are:

- `refresh_not_due`: the credential remains outside its refresh deadline. A
  forced operation failure can still retain this class when the credential
  remains not-due; the scheduler records the failure metadata while leaving the
  credential usable and healthy.
- `refresh_due`: the credential is due and no endpoint failure was recorded.
- `refresh_failed`: an eligible helper operation failed before or during the
  actual token-endpoint attempt while the credential was not already expired.
  An outer cycle skipped by the actual-attempt throttle retains this failure
  and degraded health until a later inspection or operation changes the result.
- `expired`: expiry overrides a refresh failure and the credential is not
  usable.

Missing or malformed expiry or lifetime data never makes a credential
permanently fresh. An otherwise usable credential with missing or unparseable
`expires_at` is eligible for the safe refresh path and is reported as degraded.
Threshold selection follows the provider-specific rules above. A malformed or
unreadable credential is reported as malformed and unusable until recovery.
Inspection and operation errors are bounded and redacted before they enter
events or persisted auth observations.

Managed xAI lifecycle metadata is produced by the same evaluator for request
readiness, refresh eligibility, and passive health. Sanitized observations may
include `structurally_valid`, `access_available`, `refresh_possible`,
`route_usable`, `route_unusable`, `refresh_due`, `terminal_unrefreshable`,
`lifecycle_state`, `route_unusable_reason`, `route_unusable_at`, and
`route_safety_buffer_seconds`. `refresh_due` and `route_usable` remain separate
signals, so proactive refresh does not create a request outage.

The pre-refresh inspection and post-refresh inspection are both retained in
the scheduler evidence. The post-refresh file is authoritative when a helper
replaces the credential with an earlier or later expiry. If the post-refresh
read is transiently unavailable, the scheduler retains the pre-refresh expiry
and deadline rather than discarding known state. The attempt throttle is
process-local monotonic state. After a restart, the current credential is
re-inspected from wall-clock expiry and no stale pre-restart timestamp is
reused.

Credential replacement is lock-protected and atomic: the refresh helper writes
the complete sanitized credential payload to a private same-directory
temporary file, applies the resolved private metadata, and atomically replaces
the target. Read-only LiteLLM consumers re-read the replaced inode and do not
need a restart. Runtime and persisted evidence may retain provider, scope,
result class, expiry, safe Codex label/hash, and bounded error metadata, but
must not contain access, refresh, or ID tokens, authorization headers, the full
credential payload, or a reversible account identity. Persisted auth records
use a hashed file identity rather than the raw credential path.

The managed xAI dev Compose contract is exact:

- `AAWM_XAI_OAUTH_REFRESH_INTERVAL_SECONDS=300`
- `AAWM_XAI_OAUTH_REFRESH_BUFFER_SECONDS=300`
- `AAWM_XAI_OAUTH_FORCE_REFRESH=0`

The Hermes Nous Portal OAuth dev Compose contract is exact:

- `AAWM_NOUS_OAUTH_REFRESH_ENABLED=1`
- `AAWM_NOUS_OAUTH_AUTH_FILE=/home/zepfu/.hermes/auth.json`
- `AAWM_NOUS_OAUTH_LOCK_FILE=/home/zepfu/.hermes/auth.lock`
- `AAWM_NOUS_OAUTH_AUTH_FILE_UID=1000` / `GID=1000` / `MODE=0o600`
- `AAWM_NOUS_OAUTH_REFRESH_INTERVAL_SECONDS=300`
- `AAWM_NOUS_OAUTH_REFRESH_BUFFER_SECONDS=300`
- `AAWM_NOUS_OAUTH_FORCE_REFRESH=0`
- `AAWM_NOUS_OAUTH_HTTP_TIMEOUT_SECONDS=30`

The sidecar image packages the shared Hermes Nous auth resolver and the
stdlib-only Alibaba subscription identity helper. It does not import the full
Alibaba provider transformation.

The sidecar is the sole automatic Hermes writer. Proxies mount
`/home/zepfu/.hermes` read-only. Directory mounts, not file mounts, keep atomic
credential replacement visible without restart. Hermes CLI auto-refresh must
not run against the same file. Do not copy Hermes 120s native skew as the
sidecar buffer. Refresh tokens are single-use: a token-endpoint success
followed by a failed atomic replace is terminal for that refresh token; do not
replay it. Operator recovery is a Hermes CLI break-glass re-login on Thoth:

```text
hermes auth add nous
```

Never copy the WSL Hermes file over the Thoth file. The 2026-08-21 WSL-to-Thoth
scoped bootstrap import is not refresh acceptance.

These are checked-in development configuration defaults. They are not
deployment or runtime acceptance evidence.

## Codex OAuth Inventory Boundary

Managed Codex proxy consumers use only the explicit
`LITELLM_CODEX_OAUTH_INVENTORY`. Development Compose enrolls ordered
`account1` and `account2` records at
`/home/zepfu/.codex/account1.auth.json` and
`/home/zepfu/.codex/account2.auth.json`, each with a separate matching lock
file, stable non-secret labels, explicit model eligibility, and
operator-supplied expected account hashes. It supplies the same inventory to
the provider-status sidecar so deployment configuration cannot silently drift.

The LiteLLM proxy mounts `/home/zepfu/.codex` read-only. The sidecar mounts that
directory read-write for lock ownership and atomic credential publication.
Neither mount enrolls files: only paths named in the inventory are eligible,
and there is no `~/.codex/auth.json`, glob, backup-file, or `api.openai.com`
fallback for proxy requests.

The sidecar loads this inventory whenever Codex refresh, passive health, or
quota polling is enabled. Every enabled record has independent refresh,
passive-health, and quota timers. One timeout, malformed/revoked credential,
identity mismatch, or lock conflict is recorded for that label and does not
suppress later records, including an otherwise idle `account2`. Refresh and
health aggregates are `healthy` when every enabled record is usable,
`degraded` when some are usable, and `terminal` when none are usable. Events
emit only the configured label and pinned safe hash for account identity.
When inventory mode is configured, those record paths are the only Codex paths
used by provider-status refresh, health, and quota work; the generic
`~/.codex/auth.json` primitive is available only outside inventory mode.
Refresh scheduler evidence and actual-attempt throttles remain independent for
each label; one account's due check, failure, or endpoint attempt does not
consume the other account's timer.

OPENAI-004 request routing consumes the same explicit inventory plus the
sidecar's fresh per-account provider-exposed scheduled quota observations.
The proxy selects only enabled, auth-healthy, model-eligible accounts;
treats definitive account exhaustion (`usage_limit_reached`), account-scoped
rate limits, and candidate-unavailable as eligible for traversal through every
other eligible interchangeable account before terminal error. Transient
provider overload has a separate retry policy: the current OpenAI Responses
capacity path uses bounded progressive same-account retries and a request-wide
deadline, returning a retryable `503` when that deadline is exhausted; legacy
transient paths retry once before a retryable pre-stream `503`. Nonportable
opaque continuation state remains pinned. When no account is admissible,
routing returns a structured safe `429`; metadata contains only
label/hash/lane/failover details without raw IDs or secrets.

An ordinary weekly-quota observation alone does not exclude a quota-exempt
Codex helper. An upstream-verified `usage_limit_reached` refusal does exclude
the refused account, model and credential lane from fresh helper selection,
even when ordinary cooldowns are bypassed. It uses the existing provider-reset
or fallback TTL and configured cap; other models and accounts remain eligible.
Existing five-hour hard admission still applies.

The required continuation contract permits same-conversation migration in both
directions when the owner exhausts quota **or available capacity**; capacity
exhaustion does not also require quota exhaustion. Transient overload alone
does not prove account exhaustion. A replacement send must bind matching
credentials, account headers and ownership, preserve provider/model and
supported history, avoid duplicate output/tools, and retain replacement-account
affinity. `OPENAI-041` tracks the remaining implementation and stock-client
acceptance; the current retry behavior is not proof of full migration
acceptance.

Managed Codex OAuth dispatch never falls back to
`api.openai.com` API keys or unlisted credential files. Full operator contract:
`docs/aawm-oauth-credential-maintenance.md` section `Codex multi-account
request routing (OPENAI-004)`.

Enrollment, removal, label/hash handling, permissions, rotation, and rollback
are defined in `docs/aawm-oauth-credential-maintenance.md`.

### Scheduled quota observation and consumer contract

`aawm_tristore` is the deployment contract for scheduled Codex quota
observations and their LiteLLM consumers. The sidecar persists scheduled
per-account quota snapshots; LiteLLM uses selected Codex account identity to
keep session history, response-derived observations, and quota consumers on
the same account boundary. When merged route/provider metadata proves a
selected native Codex route (`openai` with `codex_responses` or `codex_oauth`),
selected `codex_oauth_account_hash` / `provider_account_hash` values are
stable configured account identities and are preserved verbatim by LiteLLM
rate-limit attribution. They are not hashed again and do not fall through to
caller API-key or Authorization-derived identity when present. Outside that
Codex-selected context, generic account extraction retains its established
caller/API-key precedence and `_short_hash` behavior; `provider_account_hash`
is not a generic override. Optional generic provider status selectors remain
supported only as already implemented; they are not Codex deployment
authority.

## Grok banked usage-limit resets (XAI-005 / XAI-006 / XAI-007)

The sidecar can poll grok.com `GetRemainingResets` for banked usage-limit reset
tokens. This is independent of the ten-minute (600-second) Grok CLI billing
poll. Auth reuses
the existing Grok OIDC file (`AAWM_GROK_OIDC_AUTH_FILE`); there is no separate
cookie file, `AAWM_GROK_WEB_AUTH_*` variable, or grok-web cookie mount.

The request is stdlib gRPC-Web: `POST` to
`https://grok.com/prod_mc_billing.ConsumerUiSvc/GetRemainingResets` with Bearer
OIDC only (never Cookie plus Bearer), an empty 5-byte gRPC-Web frame, and
`User-Agent: aawm-provider-status-observations`. The poller never calls
`RedeemReset` and never substitutes managed `oa_xai` OAuth on grpc-status 16.

Parser outcomes:

- empty data frame plus `grpc-status 0` is a known zero inventory
- missing tokens, truncated frames, leftover bytes, or nonzero grpc-status
  other than 16 are unknown and do not persist a synthetic empty inventory
- grpc-status 16 / HTTP 401/403 is `reauthentication_required`; last good
  credit state is retained and xAI OAuth is not invoked

Successful inventories persist hashed rows into the existing
`provider_credit_*` tables:

- `provider=xai`
- `credit_family=xai_usage_limit_reset`
- `credit_type=usage_reset_token`
- `source=xai_grok_web_remaining_resets`
- `parser_version=xai_grok_web_remaining_resets_v1`

Credit identity uses `derive_provider_credit_identity(..., hash_provider_credit_id=True)`.
Account identity is `probes.account_identity_hash(user_id)` and never the raw
user id. Persist only nonempty token ids with `validity_end` still in the
future. Missing before expiry synthesizes `used`; at or after expiry
synthesizes `expired`. Failed/unknown polls skip synthesis. A known zero
inventory synthesizes used/expired for previously available rows.

Relevant environment variables:

- `AAWM_XAI_RESET_POLL_ENABLED`: defaults to disabled (`0` / `false`).
- `AAWM_XAI_RESET_POLL_INTERVAL_SECONDS`: defaults to `600`.
- `AAWM_XAI_RESET_POLL_HTTP_TIMEOUT_SECONDS`: defaults to `30`.
- `AAWM_XAI_RESET_POLL_URL`: defaults to the grok.com `GetRemainingResets`
  endpoint. Attempts/backoff match Grok billing (`3` / `0.5s`).

Each due attempt emits a sanitized `xai_reset_poll` event including
`last_good_state_retained`. Events must not contain access tokens,
Authorization headers, cookies, or raw token ids. A reset-poll failure does
not fail `grok_billing_poll`.

## Grok OIDC Refresh Task

The same sidecar can also own the scheduled Grok native OIDC credential refresh.
This is separate from the five-minute provider front-door probes. In shared
multi-provider compose layouts the sidecar may mount `/home/zepfu/.grok`
writable. On the operator WSL host, however, native Grok OIDC refresh is owned
by the dedicated WSL-local dual credential writer described in
[WSL-local dual credential writer (XAI-003 / XAI-004)](#wsl-local-dual-credential-writer-xai-003--xai-004)
so multi-provider sidecars and both LiteLLM proxies stay non-writers for both native Grok OIDC and managed `oa_xai/*` OAuth. LiteLLM
mounts that directory read-only and reads the credential directly for
`xai/grok-composer-2.5-fast`, `xai/grok-build`, and `xai/grok-build-0.1`.

Relevant environment variables:

- `AAWM_GROK_OIDC_REFRESH_ENABLED`: enables the scheduled task.
- `AAWM_GROK_OIDC_AUTH_FILE`: Grok CLI auth JSON path. When unset, the
  sidecar falls back through `LITELLM_XAI_GROK_AUTH_FILE`,
  `LITELLM_XAI_OAUTH_GROK_AUTH_FILE`, `GROK_AUTH_FILE`, `GROK_HOME/auth.json`,
  and finally `/home/zepfu/.grok/auth.json`.
- `AAWM_GROK_OIDC_LOCK_FILE`: file lock path used while writing the auth JSON.
- `AAWM_GROK_OIDC_AUTH_FILE_UID`: optional uid applied to the atomic auth-file
  replacement. Use this when the sidecar runs as a different container user
  than the host Grok CLI owner.
- `AAWM_GROK_OIDC_AUTH_FILE_GID`: optional gid applied to the atomic auth-file
  replacement.
- `AAWM_GROK_OIDC_AUTH_FILE_MODE`: optional private file mode applied to the
  atomic auth-file replacement. Group/other-readable or writable values are
  rejected and fall back to `0600`. Ownership/mode snapshot, resolve, and apply
  for this refresh path use the shared helpers in
  `litellm/secret_managers/credential_file_metadata.py` (same clamp/ownership
  safety as the Codex/xAI refresh scripts).
- `AAWM_GROK_OIDC_REFRESH_INTERVAL_SECONDS`: outer eligibility/retry cadence;
  development defaults to `300` seconds.
- `AAWM_GROK_OIDC_REFRESH_BUFFER_SECONDS`: minimum threshold input and
  degraded fallback when lifetime metadata is unavailable; with valid issued
  lifetime metadata, eligibility uses `max(300, issued_lifetime_seconds * 0.5)`.
- `AAWM_GROK_OIDC_FORCE_REFRESH`: explicit override that refreshes on every
  scheduled attempt even if the current token still appears valid; development
  defaults to `0`.
- `AAWM_GROK_OIDC_HTTP_TIMEOUT_SECONDS`: token endpoint timeout.

Credential lock acquisition is nonblocking and fail closed. A held lock,
unavailable `fcntl`, or failed lock open/acquisition aborts that refresh without
an unlocked write or an indefinite wait.

Each due attempt emits a separate `grok_oidc_refresh` JSON line with sanitized
status fields such as `attempted`, `refreshed`, `skipped`, `auth_file`,
`scope`, `expires_at`, `error_class`, and `error_message`. The event must not
contain access tokens, refresh tokens, id tokens, client secrets, raw auth
headers, or the full credential payload.

When Grok OIDC refresh is enabled, the sidecar also performs a metadata-only
repair on every provider-status cycle before billing polls or token refreshes.
It applies the configured auth-file uid/gid/mode without reading or rewriting
token values and emits `grok_oidc_metadata_repair` only when it repairs the file
or encounters an error. This bounds damage from another process recreating the
shared auth file with container-owned metadata between hourly refreshes.

## WSL-local dual credential writer (XAI-003 / XAI-004)

On the operator WSL host, native Grok OIDC and managed `oa_xai/*` OAuth refresh
are owned by one dedicated dual-writer unit, not by the multi-provider
`provider-status-observations` sidecar and not by either LiteLLM proxy.

- Compose: `docker-compose.wsl-grok-oidc.yml`
- Launcher: `scripts/ensure-wsl-grok-oidc-sidecar.sh` (`--status` default,
  `--apply`, `--stop`)
- Static smoke: `tests/wsl-grok-oidc-sidecar-smoke.sh`

### Ownership and consumers

- This WSL-local sidecar is the **only automatic writer** of both:
  - native Grok OIDC: `/home/zepfu/.grok/auth.json`
  - managed xAI OAuth (`oa_xai/*`): `/home/zepfu/.litellm/xai/oauth-auth.json`
- The two families stay independent: separate files, separate lock files,
  separate sanitized event names (`grok_oidc_*` vs `xai_oauth_*`), and separate
  metadata env vars. Native Grok OIDC must never populate managed xAI OAuth and
  the reverse must not happen either.
- `aawm-litellm` and `litellm-dev` remain **read-only consumers** of both files.
  They require **no restart** when either credential is refreshed or replaced
  under its own lock.
- Manual Grok CLI / Grok Build login is **break-glass only** for the native
  family. Use it when the native refresh token is revoked, the native credential
  file is missing/corrupt, or the automatic writer cannot recover. After a
  manual login, the sidecar resumes non-forced native refresh from the new file
  without proxy restarts.
- Managed `oa_xai/*` recovery remains on the managed OAuth path
  (`scripts/xai_oauth_refresh.py` / operator re-auth for that family). Do not
  copy native tokens into the managed file.

### Cadence and safety

The dedicated unit reuses image `aawm-provider-status-observations:prod` but
overrides the entrypoint to a dual-family loop around
`scripts/grok_oidc_refresh.py` and `scripts/xai_oauth_refresh.py`. Front-door
probes, DB apply/schema, anomaly scan, billing, Codex/Kimi/Alibaba writers, and
auth health poll stay disabled. Only the two credential directories are mounted
writable; Codex, Kimi, and Alibaba credential dirs are not mounted.

A single cycle can run both refresh tasks. Each family keeps independent
config variables even when both use the same defaults:

The `300`-second values below are the eligibility/retry cadence and minimum
threshold input. Valid lifetime metadata uses
`max(300, issued_lifetime_seconds * 0.5)`; missing or malformed lifetime
metadata uses the `300`-second degraded fallback.

Managed xAI's omitted lock option is derived from the canonical resolved auth
file and uses its `.lock` sibling. Distinct custom auth files therefore do not
serialize each other, while relative or symlink aliases for one file share one
lock identity. An explicit lock value is accepted only when it resolves to that
canonical sibling; arbitrary paths are rejected before the refresh writer reads
or mutates credentials.

Rendered native defaults:

- `AAWM_GROK_OIDC_REFRESH_ENABLED=1`
- `AAWM_GROK_OIDC_AUTH_FILE=/home/zepfu/.grok/auth.json`
- `AAWM_GROK_OIDC_LOCK_FILE=/home/zepfu/.grok/auth.json.lock`
- `AAWM_GROK_OIDC_AUTH_FILE_UID=1000` / `GID=1000` / `MODE=0o600`
- `AAWM_GROK_OIDC_REFRESH_INTERVAL_SECONDS=300`
- `AAWM_GROK_OIDC_REFRESH_BUFFER_SECONDS=300`
- `AAWM_GROK_OIDC_FORCE_REFRESH=0`
- `AAWM_GROK_OIDC_HTTP_TIMEOUT_SECONDS=30`

Rendered managed defaults:

- `AAWM_XAI_OAUTH_REFRESH_ENABLED=1`
- `AAWM_XAI_OAUTH_AUTH_FILE=/home/zepfu/.litellm/xai/oauth-auth.json`
- `AAWM_XAI_OAUTH_LOCK_FILE=/home/zepfu/.litellm/xai/oauth-auth.json.lock`
- `AAWM_XAI_OAUTH_AUTH_FILE_UID=0` / `GID=0` / `MODE=0o600`
- `AAWM_XAI_OAUTH_REFRESH_INTERVAL_SECONDS=300`
- `AAWM_XAI_OAUTH_REFRESH_BUFFER_SECONDS=300`
- `AAWM_XAI_OAUTH_FORCE_REFRESH=0`
- `AAWM_XAI_OAUTH_HTTP_TIMEOUT_SECONDS=30`

Shared unit safety defaults include `AAWM_PROVIDER_STATUS_APPLY=0` (no DB writes
required). Sanitized events include independent
`grok_oidc_metadata_repair` / `grok_oidc_refresh` and
`xai_oauth_metadata_repair` / `xai_oauth_refresh` lines; token material is never
logged.

### Launcher, health, and proxy isolation

The launcher preflights the image and **both** credentials, captures exact
container ID / start timestamp / restart count for both LiteLLM proxies, starts
or stops only `wsl-grok-oidc-refresh` with
`docker compose -f docker-compose.wsl-grok-oidc.yml ... --no-deps --no-build`,
and fails if either proxy snapshot changes. Never run a broad compose
`up`/`down` for this unit, and never mention a proxy service in a mutating
compose command for this file. Status mode works before activation.

Native preflight validates host-readable mode `0600` and uid/gid `1000/1000`
plus issuer/client/access/refresh metadata. Missing or malformed expiry/lifetime
metadata is accepted so the helper can take the `300`-second degraded fallback
refresh path. Managed preflight validates mode `0600` and root-family ownership
(`0/0`, accepting legacy `65534` until the sidecar rewrites ownership).
Because the host user often cannot read the root/nobody-owned managed file, the
launcher validates managed metadata from `stat` and, when the file is unreadable,
uses a disposable **read-only** `docker run` of the existing prod image with a
read-only mount to validate JSON safely. No secrets are printed.

Managed preflight uses the same exact-scope selector as the request and refresh
paths. It rejects missing scopes in multi-record documents and does not select
records by JSON key order; only an unambiguous legacy flat record is accepted.

Managed xAI request, refresh, health, and eligibility paths also share one
read-only file/scope resolver. It checks every supplied path and scope value for
agreement before selecting the documented precedence winner. A resolved
`credential_identity` is a nonsecret hash of the canonical auth-file target and
exact scope only; it is stable across token rotation and does not contain raw
paths, credential fields, or filesystem metadata. The separate nonsecret
`credential_generation` digest includes only published file metadata and safe
lifecycle fields, never token values. Configuration conflicts return sanitized
errors without selecting an identity or contacting the provider.

Combined credential/process health requires **both** credential records to have:

- a current access credential (`key` or `access_token`)
- a refresh token
- the expected client ID / scope
- mode `0600`
- helper eligibility outside its refresh deadline:
  `max(300, issued_lifetime_seconds * 0.5)` with valid lifetime metadata, or
  the `300`-second degraded fallback when lifetime metadata is missing or
  malformed

Native health also requires issuer `https://auth.x.ai`. Managed health may omit
issuer. The launcher waits for that combined healthcheck before reporting
`apply_ok`; a missing or malformed expiry remains degraded while the running
sidecar attempts the safe helper refresh. Healthcheck and refresh logs emit no
access tokens, refresh tokens, id tokens, or raw credential payloads.

## Grok Billing Poll Task

The same sidecar can also run an explicit ten-minute (600-second) Grok billing
poll. This is telemetry-only and separate from the five-minute provider
front-door probes and the Grok OIDC refresh task. The poll reads the current
OIDC credential from
`AAWM_GROK_OIDC_AUTH_FILE`, derives the Grok account identity headers from the
scoped credential record, and calls
`https://cli-chat-proxy.grok.com/v1/billing?format=credits` with Grok CLI-style
headers. The request includes the OIDC bearer token plus `x-userid`,
`x-grok-user-id`, `x-teamid`, and `x-email` derived from the credential
`user_id`, `team_id`, and `email` fields. The poll persists the returned billing
snapshot as a sanitized `rate_limit_observations` row using the same stored field
shape and dedupe guard as the LiteLLM callback path.

### Native Grok client-version consumers

The billing poll resolves its Grok client version for every outbound request
attempt. An explicitly supplied `--grok-billing-client-version` is an
operator-only override. Otherwise, request-time precedence is:

1. `AAWM_GROK_BILLING_CLIENT_VERSION`
2. `LITELLM_XAI_GROK_CLIENT_VERSION`
3. `GROK_CLIENT_VERSION`
4. the shared native Grok client-version cache

There is no fixed-version fallback. A present override is authoritative, so an
empty or invalid value fails that request instead of falling through to a
lower-precedence source. The native Grok OIDC request path uses
`LITELLM_XAI_GROK_CLIENT_VERSION` as its explicit emergency override, then the
legacy `GROK_CLIENT_VERSION`, then the same shared cache. Normal operation
leaves the overrides unset.

The cache is part of the native Grok OIDC contract used by Grok requests and
billing. It is separate from managed xAI OAuth for `oa_xai/*`; managed OAuth
does not read the native version cache, and neither credential family may be
used as a substitute for the other.

For billing, the resolved version creates the actual outbound `user-agent` and
`x-grok-client-version` headers. Request events and persisted evidence are
derived from that same header object, rather than reconstructing an expected
header set after the request. Version provenance is limited to sanitized fields
such as `client_version_source`, `client_version_cache_source`, and
`client_version_cache_path_class`; it does not expose the configured host path
or cache contents.

### Native Grok client-version cache maintenance

Consumers read `AAWM_GROK_CLIENT_VERSION_CACHE_PATH`, which defaults to
`/run/aawm/grok/native-client-version.json`. The maximum accepted record age is
configured by `AAWM_GROK_CLIENT_VERSION_CACHE_MAX_AGE_SECONDS` and defaults to
`172800` seconds. Missing, malformed, invalid, future-dated, or stale cache
records fail closed. The cache is re-read for every request attempt, so its
writer must publish a complete file by atomic replacement; the next request
observes the replacement without a LiteLLM or sidecar restart.

Local development and Thoth mount the host cache directory selected by
`AAWM_GROK_CLIENT_VERSION_CACHE_DIR` (default
`/home/zepfu/.cache/aawm/grok`) read-only at `/run/aawm/grok`. Mount the parent
directory, not the JSON file, so atomic inode replacement remains visible to
the containers. Cache discovery or refresh belongs in host maintenance outside
request serving. Do not add a host command, CLI invocation, package lookup, or
subprocess to the request path.

Grok billing has two distinct payload shapes and must not be conflated:

- `GET /v1/billing?format=credits` (credit-format): weekly Grok Build credit
  usage. When `config.currentPeriod.type` is `USAGE_PERIOD_TYPE_WEEKLY`, the
  snapshot uses quota key `xai_grok_build_weekly_credits:credits`,
  `quota_period=weekly`, and billing boundaries from `billingPeriodStart` /
  `billingPeriodEnd` or `currentPeriod.start` / `currentPeriod.end`.
  `creditUsagePercent` is **used** percent; `remaining_pct` stores
  `100 - creditUsagePercent`. When a fresh weekly period omits
  `creditUsagePercent` but includes weekly period bounds, the sidecar persists
  `0%` used / `100%` remaining with explicit `grok_billing_weekly_fresh_period`
  evidence (matching the TUI `Weekly limit: 0%` display).

- `GET /v1/billing` (no format): monthly request counters via `monthlyLimit.val`
  and `used.val`. These persist as `xai_grok_build_monthly_requests:requests`
  with `quota_period=monthly` and are **not** used as a fallback for weekly
  credit percent.

## Kimi Code Native Usage Observations

The optional native Kimi Code usage poll records
`source=kimi_code_usage`, `provider=kimi_code`, `client=kimi-code`,
`model=kimi-code`, and `quota_type=quota_units`. Its versioned parser records
the parser/source versions and parser path in safe evidence; a parsed reset is
stored in `expected_reset_at`, while an absent or malformed reset remains
unknown rather than guessed. Account identity is represented only by the
derived `account_hash`, never by the raw account fields.

Native quota windows use
`kimi_code_5h:quota_units`, `kimi_code_7d:quota_units`, and, when supplied,
`kimi_code_monthly:quota_units`; a supplied parallel limit is a separate
concurrency observation. The units are provider-native quota units, not token,
USD, output-length, or model-capability claims. Missing optional monthly,
parallel, reset, or usage values do not prove unlimited quota, zero usage, a
disabled model, or a billing outcome.

Malformed or missing Kimi usage telemetry is a degraded observation, not a
successful zero-quota snapshot. Account-wide quota/capacity evidence applies a
shared managed-account cooldown. Authenticated `/models` capability or effort
rejection is candidate-scoped, so it does not cool unrelated managed models.
An alias declaration does not enable Kimi Code: a configured route plus a valid
credential and accepted capability remain required.

The provider-status sidecar enables this poll with the existing Kimi Code
credential already mounted for OAuth maintenance. It sends an authenticated
`GET https://api.kimi.com/coding/v1/usages`; it does not create, copy, or
reauthorize a credential. The scheduled quota cadence is ten minutes (600
seconds) and is independent of the five-minute provider-status and Kimi
OAuth-maintenance loop.

Relevant Kimi usage environment variables:

- `AAWM_KIMI_USAGE_POLL_ENABLED`: enables the scheduled native usage poll.
- `AAWM_KIMI_USAGE_POLL_INTERVAL_SECONDS`: minimum seconds between usage poll
  attempts; the managed sidecar default is `600`.
- `AAWM_KIMI_USAGE_POLL_HTTP_TIMEOUT_SECONDS`: native usage endpoint timeout;
  the managed sidecar default is `30`.

Each due attempt emits one sanitized `kimi_usage_poll` JSON event. Successful
runtime verification requires `status_code=200`, `persisted=true`, and a
positive parsed `observation_count` without logging an access token or raw
credential payload.

This is an interpretation-only documentation update. It adds no
`session_history` or observation schema, view, or API change, so no
`dashboard-shell` handoff is needed.

## Z.AI Coding Plan quota polling

The optional Z.AI Coding Plan quota poll records account-scoped 5-hour and
weekly remaining windows from `GET https://api.z.ai/api/monitor/usage/quota/limit`
with `Authorization: Bearer <key>`. It does not scrape the z.ai SPA, does not
call bare `/api/monitor/usage`, and does not send inference traffic as a health
check. An optional `GET https://api.z.ai/api/biz/subscription/list` supplies a
hashed `customerId`; subscription failure must not blank a valid quota payload.

Persisted rows use `source=zai_coding_plan_quota_poll`,
`provider=zai_coding_plan`, `client=zai-coding-plan`, and `model=zai-coding-plan`.
The mapper accepts both live `CREDIT_LIMIT` absolute remaining windows and
OpenQuota `TOKENS_LIMIT` percent / `TIME_LIMIT` count windows. Account identity
is hashed; raw keys and customer ids are never persisted. Routing is not blocked
when the poll is off or unknown.

Relevant environment variables:

- `AAWM_ZAI_CODING_PLAN_QUOTA_POLL_ENABLED`: enables the scheduled poll.
  Defaults to disabled (`0`).
- `AAWM_ZAI_CODING_PLAN_QUOTA_POLL_INTERVAL_SECONDS`: minimum seconds between
  attempts; default `600`.
- `AAWM_ZAI_CODING_PLAN_QUOTA_POLL_HTTP_TIMEOUT_SECONDS`: quota HTTP timeout;
  default `30`.
- Credential order is `ZAI_KEY` then `ZAI_CODING_PLAN_API_KEY`. Ordinary
  `ZAI_API_KEY` / `ZHIPU_API_KEY` are not used.

## Cursor Agent monthly usage observations

The optional Cursor Agent usage poll records account-scoped monthly
included spend from Dashboard Connect
`POST /aiserver.v1.DashboardService/GetCurrentPeriodUsage` on
`https://api2.cursor.sh`. This is not Cloud Agents `GET /v0/me`, not the
`agentn` turn host, and not `public.provider_status_observations`.

Persisted rows use `source=cursor_agent_usage`, `provider=cursor_agent`,
`client=cursor-agent`, `model=cursor-agent`, `quota_key=cursor_agent_monthly:cents`,
`quota_period=monthly`, and `quota_type=cents`. Mapping from the 2026-08-12
camelCase dashboard dump (spend in USD cents):

- `quota_used` ← `planUsage.includedSpend`
- `quota_limit` ← `planUsage.limit`
- `quota_remaining` ← `planUsage.remaining`
- `quota_period` ← `monthly`

`totalPercentUsed` / `autoPercentUsed` / `apiPercentUsed` are **not**
`totalSpend / limit`. The trustworthy included fraction is
`includedSpend / limit`. Account identity is hashed; raw tokens and
account ids are never persisted. Failed refreshes emit a sanitized
`cursor_agent_usage_poll` event with `last_good_state_retained=true` and
do not write a replacement row, so the last valid observation stays.

Weekly Cursor Grok Bot used/limit/reset remains truthful unknown. There
is no weekly `quota_key`. Do not treat xAI Grok Build weekly credits or
BugBot license RPCs as Grok Bot. Reevaluate only when
`AAWM_CURSOR_AGENT_GROK_BOT_USAGE_SOURCE` names a verified Dashboard or
Connect RPC; that env is a checkpoint, not a quota source.

Relevant environment variables:

- `AAWM_CURSOR_AGENT_USAGE_POLL_ENABLED`: enables the scheduled poll.
  Defaults to disabled so the sidecar does not send live dashboard traffic.
- `AAWM_CURSOR_AGENT_USAGE_POLL_INTERVAL_SECONDS`: minimum seconds between
  attempts; default `600`.
- `AAWM_CURSOR_AGENT_USAGE_POLL_HTTP_TIMEOUT_SECONDS`: dashboard RPC
  timeout; default `30`.
- `AAWM_CURSOR_AGENT_USAGE_DASHBOARD_URL`: Dashboard host override;
  default `https://api2.cursor.sh`.
- `AAWM_CURSOR_AGENT_GROK_BOT_USAGE_SOURCE`: optional reevaluation
  checkpoint for a future weekly Grok Bot RPC. Empty keeps Grok Bot
  unknown.

Auth matches CURSOR-004: `CURSOR_AUTH_TOKEN` preferred, then
`CURSOR_API_KEY` as Bearer. `CURSOR_CLI_KEY` is ignored.

The provider-status sidecar image ships only the stdlib Cursor usage
helpers (`constants.py`, `dashboard.py`, and `usage.py`). It does not
package the full `cursor_agent` provider, `common_utils.py`, or `httpx`.
Dashboard polling uses `urllib` with those stdlib helpers.

## ChatGPT conversation-init observations

The collector observes the ChatGPT frontend's native
`POST /backend-api/conversation/init` request and response on an owned page.
It does not fabricate a fetch or submit model messages or conversation content.
Whether the native request actually omitted its body is recorded as evidence,
not imposed as a universal no-body contract. Account-pin provenance comes from
the matching native request and its CDP `ExtraInfo` events, not from assumed
account fields in the conversation-init response.

This path has two cooperating pieces:

- Browser-boundary collector: `litellm/llms/chatgpt/conversation_init.py`
  accepts an injected transport, observes the native exchange, redacts
  cookies, tokens, headers, raw storage, and personal fields, then atomically
  writes a credential-safe JSON snapshot no larger than the 1,000,000-byte
  reader budget. It refuses symlink destinations. A failed current capture
  retains the prior file only when that file parses and passes the same
  sanitized persistability and serialized-size checks.
  The public
  `collect_conversation_init_snapshot_from_oracle_browser(...)` entry point
  attaches to a bound Oracle browser over CDP and observes the native exchange
  on an owned page. The attach path does not launch Chrome or open a persistent
  profile. It does not export cookies, storage, credentials, or raw headers.
- Sidecar task: `scripts/run_provider_status_observations_loop.py` retains a
  legacy regular-file consumer and optionally runs bound live capture through
  the public collector. The sidecar never directly HTTP-calls `chatgpt.com`,
  never reads Oracle cookies, and never ships `authenticator.py`,
  `common_utils.py`, or `httpx`.

The sidecar image packages `conversation_init.py`, the owned
`scripts/chatgpt_oracle_browser_session.mjs` helper, and pinned Playwright with
Chromium shared libraries/Xvfb, `rsync`, and `xauth`; it does not download another
browser. Persist uses the existing
`rate_limit_observations` insert path. Conversation-init writes use
`AAWM_CODEX_QUOTA_DSN` through the same DSN resolver as Codex quota writes,
falling back to the general provider-status DSN. Account identifiers and
collector source paths are hashed; titles, names, usernames, workspace fields,
feature notes, emails, cookies, token values, and unknown string fields are
redacted. Strings are retained only for explicit telemetry fields such as
model/feature identity (including native limits-progress `feature_name`),
status, state, mode, window, and reset timestamps.
Finite numeric token usage counters such as `input_tokens`, `output_tokens`,
and `token_limit` remain available in sanitized projections. Snapshot
`raw_provider_fields` omit `observed_at` so repeated identical polls do not
defeat dedup. Empty `model_limits`, `limits_progress`, or `blocked_features`
collections, and absent fields, are `empty_unknown` / `absent_unknown`. They
are not proof of unlimited capacity or zero usage.

Validated bare identities in named collections, numeric-string usage values,
and supported reset-field aliases survive projection. Non-finite or overflowing
numbers are rejected locally. A wholly malformed collection response does not
replace a reusable snapshot; usable partial responses and genuinely empty
collections remain distinct. Projection limits carry explicit truncation
evidence through file rereads, rather than inferring loss from row counts.
Malformed numeric fields are retained only as safe field-name markers, so the
affected entry is excluded while usable sibling entries remain. Browser
challenge evidence is retained separately from browser-cleanup failures and
continues to drive the bound-session cooldown.

When `AAWM_CHATGPT_CONVERSATION_INIT_ACCOUNT_BINDINGS` is absent, the sidecar
preserves legacy file-only mode. That mode covers only the one
configured snapshot path and must not be described as live all-account
coverage. The existing last-good file behavior applies only to this mode.
Explicit empty or whitespace values are invalid JSON; `{}` enables bound mode
with missing-binding coverage. A legacy database write failure preserves
`capture_coverage_status=legacy_file_snapshot` and reports
`persistence_coverage_status=database_write_failed`.

When the binding variable is present, its exact nonsecret interface is a JSON
object keyed by the `LITELLM_CODEX_OAUTH_INVENTORY` label:

```json
{
  "account1": {
    "cdp_endpoint": "http://127.0.0.1:9222",
    "page_target_id": "target-id-for-account1"
  },
  "account2": {
    "oracle_profile_path": "/run/aawm/oracle/account2",
    "oracle_profile_directory": "Default"
  }
}
```

Each label selects either an existing `cdp_endpoint` plus `page_target_id`
binding or an `oracle_profile_path` binding with optional
`oracle_profile_directory`. The example illustrates configuration, not verified
account2 coverage. The value is supplied through
`AAWM_CHATGPT_CONVERSATION_INIT_ACCOUNT_BINDINGS` (or the matching CLI
option). Bound mode iterates
`_require_codex_oauth_inventory(config).ordered_records(enabled_only=True)`
with no model filter, so every enabled inventory account needs a matching
binding. Each account is captured to a separate fresh sanitized temporary
path. The sidecar parses and persists only when the current capture was
written, the collector returned `account_identity_verified=true`, and its
canonical-12 `account_hash` matches the inventory pin. A source-path hash is
never accepted for bound persistence. Binding, browser-session, dependency,
and identity failures are isolated in explicit per-account coverage and do
not cause another account's current capture to be persisted incorrectly. A
retained old snapshot is never counted as a fresh bound capture.
Bound telemetry reports `capture_coverage_status` separately from
`persistence_coverage_status`; `fresh_capture_count` counts only current
identity-verified bound captures, so legacy file rereads leave it at zero.
The aggregate `request_body_omitted` is null until native capture evidence is
available; `request_body_omission_status` is `not_observed`, `observed`, or
`mixed`. Per-account `account_coverage` entries expose the corresponding
nullable native-capture value without retaining request bodies. In one-shot
status, bound capture or persistence coverage of `partial`, `failed`,
`inventory_unavailable`, `database_write_failed`, or
`database_write_skipped` degrades optional health. Persistence
`not_applied` is intentional dry-run behavior and does not degrade health;
required refresh failures still control the one-shot exit code.

When a bound capture cannot write a current snapshot,
`account_coverage[].collector_failure_reason` is either null or one of these
fixed sanitized values:
`invalid_expected_account_hash`, `browser_boundary_unavailable`,
`malformed_browser_response`, `browser_challenge`, `http_auth`,
`http_error`, `http_http_error`, `native_identity_unverified`, `native_capture_error`,
`native_capture_incomplete`,
`native_capture_invalid_account_hash`,
`native_capture_invalid_identity_source`,
`native_capture_incomplete_selector_evidence`, `native_capture_uncorrelated`,
`native_capture_invalid_request_method`,
`native_capture_invalid_body_observation`,
`native_capture_invalid_browser_challenge`,
`conflicting_native_payload_account_id`, `native_payload_identity_mismatch`,
`invalid_retry_after_seconds`,
`account_identity_mismatch`, `missing_authoritative_account_id`,
`conflicting_authoritative_account_id`, `payload_not_present`,
`payload_not_mapping`, `payload_marker_missing`,
`collections_wholly_malformed`, `account_identity_unverified`,
`account_identity_missing`, or `snapshot_write_failed`. These values describe
the rejected current capture; they do not replace a reusable last-good
snapshot.

The same per-account entry exposes bounded structural diagnostics from the
sanitized current payload: `model_limits_state`, `limits_progress_state`, and
`blocked_features_state` are fixed enums (`absent_unknown`, `empty_unknown`,
`present`, `partial`, or `malformed`); `malformed_entry_count` and
`valid_observation_count` are nonnegative counts capped at 800;
`projection_truncated` reports projection truncation; and
`malformed_collection_projection` reports collection members dropped by
sanitization. These fields contain no collection values, identities, dynamic
keys, schema strings, or raw errors, and remain zero/unknown when no payload
was available.

Relevant environment variables:

- `AAWM_CHATGPT_CONVERSATION_INIT_POLL_ENABLED`: enables the sidecar file
  consumer or bound capture. Defaults to disabled.
- `AAWM_CHATGPT_CONVERSATION_INIT_POLL_INTERVAL_SECONDS`: minimum seconds
  between attempts; default `600`.
- `AAWM_CHATGPT_CONVERSATION_INIT_SOURCE_PATH`: regular-file JSON snapshot;
  default `/run/aawm/chatgpt/conversation-init.json`.
- `AAWM_CHATGPT_CONVERSATION_INIT_URL`: documented POST URL. The sidecar does
  not fetch this URL.
- `AAWM_CHATGPT_CONVERSATION_INIT_ACCOUNT_BINDINGS`: optional nonsecret JSON
  object mapping inventory labels to a CDP or Oracle profile binding;
  enables bound per-account live capture.
- `AAWM_CHATGPT_CONVERSATION_INIT_BROWSER_CDP_ENDPOINT`: optional CDP endpoint
  used by direct attach-only collector calls; bound sidecar mode uses the
  endpoint from each account binding.
- `ORACLE_BROWSER_CDP_ENDPOINT`: fallback CDP endpoint for the established
  Oracle browser boundary. The default is `http://127.0.0.1:9222`.
- `AAWM_CHATGPT_ORACLE_NODE_EXECUTABLE`: mounted Oracle Node executable.
- `AAWM_CHATGPT_ORACLE_PACKAGE_DIR`: mounted installed Oracle package/module tree.
- `AAWM_CHATGPT_ORACLE_CHROME_EXECUTABLE`: mounted Chrome executable.

The profile alternative uses existing Oracle code through the owned helper,
copies the read-only base profile into a private working profile, and cleans up
only its private processes and files. It must not open the shared base profile
as a competing persistent browser context. It runs headed Chrome with an Xvfb
fallback when `DISPLAY` is absent; it is not a standalone service.
The Linux caller checks process-handle support before launch, creates a private
scratch root, uses private `HOME`/XDG config and cache directories, and retains
stable handles for its children through cancellation.
Cleanup also runs after helper exit, stops residual owned children, and verifies
scratch removal. Failed process or file cleanup is an explicit capture failure,
not a silently successful poll. No shared Oracle session is terminated.

The actual sidecar is owned by
`aawm-infrastructure/docker-compose.thoth-litellm.yml` and runs as UID 1000.
Chrome, the installed Oracle Node/module tree, and base profiles are supplied
through read-only runtime mounts. Allocate sufficient memory for the existing
sidecar plus Chrome and its temporary profile. Keep copied profiles on private
ephemeral storage; do not mount the base profile writable. Deployment and
per-account recurring persistence require separate operational verification.

Polling uses a 600-second default cadence. `Retry-After` and backoff apply to
the shared browser session, preserving other sessions and prior observation
rows. A deferred or failed capture is not fresh evidence and does not replace
prior rows or establish account coverage.

### Native ChatGPT history observation

`observe_native_chatgpt_history_from_oracle_browser(...)` is a separate
attach-only observer for ordinary Chat history. It requires the nonserialized
lifecycle capability supplied by the private profile owner, the owner's
persistent supervised registry, the exact CDP endpoint and anchor target, and
the selected account's configured canonical-12 inventory hash. It creates one
owned page in that browser context and performs one ordinary
`https://chatgpt.com/` navigation. Cleanup uses one absolute operation deadline
with reserved phase budgets for target close, termination, reaping, and scratch
removal.

The observer never calls history endpoints directly. When the selected
inventory account has a validated OAuth snapshot, its bearer and
`ChatGPT-Account-Id` headers are applied only to admitted history GETs; these
headers are never retained in output. The observer never reads cookies or
storage, or submits a model message. Unknown same-origin
`GET` backend/API bootstrap routes continue observation without storing their
payloads. Unknown `POST`, mutation, and model-unsafe routes are aborted.
Authenticated `GET /backend-api/conversations` index traffic plus
conversation-detail and message-pagination GETs are projected into
metadata-only pages. Those pages carry conversation IDs, generation/request
identities, requested vs recorded-final model slugs, timestamps, surface, and
pagination flags. Titles, prompts, answers, cookies, tokens, authorization
headers, and raw browser storage never leave the observer.

`classify_native_history_request(...)` and
`observe_native_history_from_injected_events(...)` are the same guard and
projection path with an injected transport, so tests can drive the shipped
classifier without a live browser.

### History-backed usage ledger

Conversation-init capacity remains on `public.rate_limit_observations` with
`source=chatgpt_conversation_init`. History-backed generation attempts use the
dedicated PostgreSQL usage-ledger tables created by
`scripts/apply_chatgpt_usage_ledger_2026_09_08.sql` and written through
`scripts/chatgpt_chat_usage_capture/pg_ledger.py`. The sidecar persist adapter
is `scripts/chatgpt_chat_usage_capture/native_history_ingest.py`. That schema
grants the sidecar database role `aawm` SELECT/INSERT/UPDATE on the usage-ledger
tables so host and container persist paths can write coverage gaps and reconstructed
attempts. Reconstructed attempts are not provider quota charges.

The ledger keeps requested-model, recorded-final-model, and raw-slug evidence
separate. Attempt identity plus revision/alias idempotency prevent rescans and
48-hour overlap from inflating counts. Chat stays separate from Work, Codex,
API, Deep Research, image, voice, and Agent Mode. `PgLedger.count_attempts`
returns per-account/per-model counts by calendar window. A second identical
ingest is a deduplicated no-op.

Bound sidecar capture iterates every enabled Codex OAuth inventory account.
An account without a usable Oracle browser binding is recorded as
`missing_binding` on both the conversation-init coverage row and
`history_usage`; it is never omitted or mixed with another account's balances.
The one-shot `--chatgpt-native-history-probe-account-label` entry remains
available for a supervised inventory-account observation after the parent
confirms that the bound browser session has no active conversation-history
cooldown.

Relevant additional environment variables:

- `AAWM_CHATGPT_NATIVE_HISTORY_PROBE_ACCOUNT_LABEL`: one-shot probe inventory
  label; skips other sidecar work.
- `AAWM_CHATGPT_NATIVE_HISTORY_PROBE_COOLDOWN_CLEARED`: required parent
  confirmation that the bound session is not in a history cooldown.

## Alibaba Token Plan quota polling

The provider-status sidecar can poll the authenticated ModelStudio Token Plan
console contract without sending inference traffic. It records the provider's
reported 5-hour, 7-day, or monthly Credit usage windows as:

- `alibaba_token_plan_5h:credits`
- `alibaba_token_plan_7d:credits`
- `alibaba_token_plan_monthly:credits`

Alibaba reports each window as a consumed fraction. The sidecar converts that
fraction to `remaining_pct`, preserves the provider reset timestamp, and leaves
absolute limit/used/remaining columns null because this console response does
not provide authoritative absolute Credit limits. It does not invent absent
quota windows. Alibaba may omit a reset timestamp for a window whose consumed
fraction is exactly zero. That unused window is persisted with
`remaining_pct=100`, `expected_reset_at=NULL`, and explicit
`reset_at_state=absent_unused_window` evidence. A missing reset for a consumed
window remains malformed telemetry and is not persisted.

LiteLLM admits Alibaba candidates using only fresh, exact-environment,
healthy observations for the single configured account: either both `5h` and
`7d`, or a monthly-only window. Missing, stale, unhealthy, malformed,
mismatched, partial, unavailable, or ambiguous evidence is unknown/fail-closed
for recovery and cannot clear
`alibaba_token_plan:__account_quota__:alibaba_token_plan`. A fresh confirmed
exhausted window blocks all Alibaba candidates even when its reset has expired
or another window is unavailable. Early recovery clears only that cooldown
key, and only for a complete positive window set (`5h` and `7d`, or monthly
alone) whose reset times are finite and in the future with no fresh exhausted
evidence. Newer unavailable evidence invalidates older positive cached
observations; cross-account positive ambiguity neither blocks nor clears.

The same scheduled poll separately reads the manual reset-card inventory from
`zeldaHttp.apikeyMgr./tokenplan/personal/api/v2/reset-card/list`. These cards
are operator-consumable weekly quota resets, not the automatic quota-window
reset timestamps above. Observation is read-only: it lists cards but never
consumes or applies a reset.

Manual reset-card rows reuse `public.provider_credit_observations` and
`public.provider_credit_current` with
`provider=alibaba_token_plan`,
`credit_family=alibaba_token_plan_manual_quota_reset`, and
`source=alibaba_token_plan_reset_card_list`. Each card has a stable SHA-256
`credit_identity` derived from the hashed account scope and `cardNo`; raw
`cardNo` is never stored. Sanitized fields retain `cardType`, `effectiveAt`,
and `expiresAt`, while normalized columns use `granted_at=effectiveAt`,
`expires_at`, per-row `available_count` (`1` or `0`), and lifecycle `status`.
Visible unexpired cards are `available`; visible expired cards are `expired`.
A previously visible `available` card that disappears before expiry becomes
`used`, while one that disappears at or after expiry becomes `expired`.
Unchanged inventories dedupe through the shared credit writer. An empty list is
valid and transitions any previously available cards without fabricating a
card row. The reset-card inventory event exposes the aggregate as `available_count`.

Authentication uses international RAM access-key credentials, not a console
ticket file, cookie jar, or `sec_token`. On each due poll the sidecar reads
`ALIBABA_RAM_KEY` and `ALIBABA_RAM_SECRET` (optional
`ALIBABA_RAM_PRINCIPAL` contributes only to a hashed fingerprint). Those
credentials sign one ACS3-HMAC-SHA256 `GenerateCLIAccessToken` POST to
`modelstudio.ap-southeast-1.aliyuncs.com` `/modelstudio/cli/generateAccessToken`
(API version `2026-02-10`) with an empty body. The returned `cliAccessToken`
is cached in process memory and sent as `Authorization: Bearer` to the
Singapore ModelStudio CLI gateway
`https://bailian-singapore-cs.alibabacloud.com/cli/api.json`. Gateway form
bodies carry only `params` plus `region=ap-southeast-1`. China console hosts
are rejected.

The cached Bearer is reused across subscription, usage, and reset-card list
calls and across poll cycles. A known application-level authentication
envelope (`NotLogined`, `NoPermission`, `Team.NotAuthorised`,
`AuthorityPolicies.NoPermission`, or the narrow login/session allowlist) or
an HTTP 401/403 triggers at most one remint per endpoint fetch, followed by a
single replay. A still-failing replay fails closed as `auth` with no second
mint. Mint HTTP 401/403 or a `NoPermission` mint envelope is also `auth`.
A failed usage or subscription poll keeps the last-good subscription payload in
memory only while that payload is still inside its active interval
(`start_at - 120s <= now < end_at`). A due subscription refresh replaces the
cache only after the replacement is fully fetched, parsed, and still inside
that interval. Fetch or parse failure retains the previous subscription when
it is still active (`last_good_state_retained=true`,
`subscription_freshness_status=stale`) and clears it when it is missing or
outside the interval (`last_good_state_retained=false`,
`subscription_freshness_status=unavailable`). An expired retained state cannot
authorize inference or healthy quota. A successful refresh reports
`subscription_freshness_status=fresh`. Either failure leaves reset-card
inventory uncollected. A failed reset-card inventory leaves stored reset-card
current rows unchanged and does not mark the current quota poll degraded.

Each `alibaba_quota_poll` event reports value-free mint telemetry:
`auth_source`, `token_cached`, `mint_attempted`, `mint_succeeded`,
`refresh_attempted`, `refresh_succeeded`, and `credential_reset`. No RAM
secret, principal, Bearer token, account identifier, cookie, or response body
is ever logged or persisted.

The sidecar does not copy the Token Plan inference API key, run browser
flows, launch `bl` or other secondary CLIs, ask for passwords, or automate
MFA. Credential rotation is a process environment change; a new RAM
fingerprint discards the cached Bearer and remints on the next due poll.

The usage and manual reset-card list requests run at startup and then on the
configured usage cadence. Subscription metadata is refreshed at startup, on
the configured subscription cadence, and inside an interval-derived lead of
`max(60 seconds, 5% of the active interval)` before `end_at`. That lead is
not shortened to the poll interval, so a refresh is due while the cached
subscription is still usable. The subscription
response supplies the active-plan status, plan specification, period
boundaries, and a plan-instance identifier used only to derive `account_hash`;
the raw identifier is not persisted.

Relevant environment variables:

- `ALIBABA_RAM_KEY`: RAM access-key ID used to mint the console Bearer.
- `ALIBABA_RAM_SECRET`: RAM access-key secret used for ACS3 mint signing.
  Never log or persist this value.
- `ALIBABA_RAM_PRINCIPAL`: optional RAM principal. Used only to hash the
  in-memory credential fingerprint; never logged or persisted.
- `AAWM_ALIBABA_QUOTA_POLL_ENABLED`: enables the scheduled poll.
- `AAWM_ALIBABA_QUOTA_POLL_INTERVAL_SECONDS`: minimum seconds between usage
  polls; the managed sidecar default is `600`.
- `AAWM_ALIBABA_SUBSCRIPTION_POLL_INTERVAL_SECONDS`: minimum seconds between
  subscription refreshes; the managed sidecar default is `21600`.
- `AAWM_ALIBABA_QUOTA_POLL_HTTP_TIMEOUT_SECONDS`: request timeout; the managed
  sidecar default is `30`.
- `AAWM_ALIBABA_QUOTA_GATEWAY_URL`: override for the ModelStudio CLI gateway.
  Defaults to `https://bailian-singapore-cs.alibabacloud.com/cli/api.json`.
  Keep the default unless contract verification proves a provider change.
  China hosts are not valid overrides.
- `AAWM_ALIBABA_QUOTA_POLL_MAX_ATTEMPTS`: bounded attempts per endpoint call;
  the managed sidecar default is `2`.
- `AAWM_ALIBABA_QUOTA_POLL_RETRY_BACKOFF_SECONDS`: base exponential backoff for
  transient failures; the managed sidecar default is `0.5`.

Each due attempt emits two sanitized JSON events. `alibaba_quota_poll` reports
current usage and subscription normalization only. `alibaba_reset_card_inventory`
reports reset-card status, attempt counts, `freshness_at`, `freshness_status`,
visible and available card counts, credit observation/insert counts, and
whether this inventory was persisted. A timeout, malformed reset-card payload,
or inventory persistence failure sets that event's own error state and leaves
`current_provider_evidence` false. It does not copy stored cards into the
event or change `alibaba_quota_poll` to degraded. `freshness_at` stays at the
last successful inventory time, or null when none exists. Runtime quota
success requires HTTP 200 responses, an active subscription, valid recognized
usage windows, successful configured persistence, and no credential, raw
response, account identity, RAM secret, Bearer token, or traceback in
container logs. Reset-card success additionally requires a valid reset-card
array, including an empty array. The reset-card poll is list-only and never
calls `/reset-card/use`.

Anthropic unified response headers persist separate weekly buckets:

- `anthropic_unified_7d:7d` — baseline unified seven-day quota (`quota_period=seven_day`, `window_minutes=10080`).
- `anthropic_unified_7d_oi:7d_oi` — Fable / overage-included weekly bucket from
  `anthropic-ratelimit-unified-7d_oi-*` (and `llm_provider-anthropic-ratelimit-unified-7d_oi-*`)
  headers. Representative claim and overage status fields are stored in
  `raw_provider_fields` (for example `seven_day_overage_included`). Interval
  materialization maps this key to `quota_type = weekly_overage_included`, not
  `weekly_special`.
- `anthropic_unified_7d_sonnet:7d_sonnet` — retired Sonnet-specific weekly-special
  series kept for historical rows; new Fable traffic must not be labeled as Sonnet.

The `public.rate_limit_intervals` materialized view has historical migrations
(`scripts/apply_rate_limit_intervals_mview_2026_06_03_antigravity.sql` and the
older `scripts/apply_rate_limit_intervals_mview_2026_05_23.sql` without
Antigravity pool rows). Those migration names and historical rows are retained
as database history; they do not define a current Antigravity route. The view
explicitly allows quota key
`xai_grok_build_weekly_credits:credits` and maps it to `quota_type = 'weekly'`
in the final projection CASE. That mapping is deliberate: weekly Grok Build
credit intervals must roll up under the same `weekly` bucket as other weekly
quota keys, not under raw observation `quota_type` alone. Unlike most quota
keys, weekly Grok Build credits also materialize observations with
`remaining_pct = 100` (fresh weekly period / `grok_billing_weekly_fresh_period`)
so a new interval closes out the prior depleted window instead of leaving an
old 0% row open past reset. Monthly Grok request
rows (`xai_grok_build_monthly_requests:requests`) continue to enter via
`quota_type = 'requests'` when `remaining_pct < 100`.


### Concurrent Refresh and Unique Index Contract (D1-491)

Both rebuild scripts create a plain seven-column unique index
`rate_limit_intervals_unique_idx` over `(provider, model, quota_key,
quota_type, fromdate, expected_reset_at, remaining_pct)` with
`NULLS NOT DISTINCT`. No expression wrappers (such as `COALESCE(model, '')`)
appear in the index definition; the `COALESCE` is retained only inside the
window `PARTITION BY` clauses for correct interval-grouping semantics.
This column-only shape satisfies the PostgreSQL requirement for
`REFRESH MATERIALIZED VIEW CONCURRENTLY` eligibility.

For databases still carrying the older expression-based unique index, a
one-time repair script is provided:
`scripts/apply_rate_limit_intervals_concurrent_index_2026_07_25.sql`.
It acquires the same advisory lock used by dashboard-shell maintenance
(`hashtext('dashboard-shell'), hashtext('materialized-view-maintenance')`),
runs fail-closed preflight guards for raw column-key duplicates and
null-vs-empty model collisions, creates a temporary eligible unique index,
performs `REFRESH MATERIALIZED VIEW CONCURRENTLY` while both indexes coexist,
then atomically drops the old index and renames the new one to the canonical
name. The script does not drop or recreate the materialized view and does not
mutate pg_cron schedules.

When a non-weekly credit payload includes only billing-period boundaries with
no usage fields, the sidecar may still persist a period-only monthly credits
snapshot with null `remaining_pct`.

Relevant environment variables:

- `AAWM_GROK_BILLING_POLL_ENABLED`: enables the scheduled billing poll.
- `AAWM_GROK_BILLING_POLL_INTERVAL_SECONDS`: minimum seconds between billing
  poll attempts; the managed sidecar default is `600`.
- `AAWM_GROK_BILLING_POLL_HTTP_TIMEOUT_SECONDS`: billing endpoint timeout.
- `AAWM_GROK_BILLING_URL`: billing endpoint URL.
- `AAWM_GROK_BILLING_CLIENT_VERSION`: explicit billing-only client-version
  override. It has no default and should remain unset outside emergency or
  diagnostic use.
- `LITELLM_XAI_GROK_CLIENT_VERSION`: explicit native Grok emergency override
  and second-precedence billing override. It has no default.
- `GROK_CLIENT_VERSION`: legacy native Grok and billing override. It has no
  default.
- `AAWM_GROK_CLIENT_VERSION_CACHE_DIR`: host directory mounted read-only at
  `/run/aawm/grok` for local development and Thoth. Defaults to
  `/home/zepfu/.cache/aawm/grok`.
- `AAWM_GROK_CLIENT_VERSION_CACHE_PATH`: in-container cache path. Defaults to
  `/run/aawm/grok/native-client-version.json`.
- `AAWM_GROK_CLIENT_VERSION_CACHE_MAX_AGE_SECONDS`: maximum cache record age.
  Defaults to `172800`.
- `AAWM_GROK_BILLING_CLIENT_IDENTIFIER`: Grok CLI client identifier header.
- `AAWM_GROK_BILLING_XAI_TOKEN_AUTH`: `x-xai-token-auth` header value.
- `AAWM_GROK_BILLING_MODEL`: model label stored with the billing snapshot.
- `AAWM_GROK_BILLING_HTTP_METHOD`: HTTP method used for billing poll requests.
  Defaults to `GET`.
- `AAWM_GROK_BILLING_INCLUDE_MODEL_OVERRIDE`: when true, include
  `x-grok-model-override` using `AAWM_GROK_BILLING_MODEL` on billing poll
  requests. Defaults to true so the sidecar matches successful native Grok
  passthrough/manual billing calls. Set to false only when an operator
  explicitly wants the older minimal header shape. The sidecar still sends
  `content-type: application/json`; disabling model override only omits
  `x-grok-model-override`. The model label is still persisted on
  `rate_limit_observations.model` regardless of this setting.
- `AAWM_GROK_BILLING_POLL_MAX_ATTEMPTS`: maximum billing poll attempts per
  scheduled run, including retries.
- `AAWM_GROK_BILLING_POLL_RETRY_BACKOFF_SECONDS`: base backoff seconds between
  retryable billing poll failures.

The billing poll retries only transient transport/capacity failures and the
known Grok `400` timeout/cancel response (`The operation was cancelled` /
`Timeout expired`). Auth failures and provider rate limits (`401`, `403`, and
`429`) are not retried; they are surfaced as a single degraded telemetry event
for that scheduled run.

Each due attempt emits a separate `grok_billing_poll` JSON line with sanitized
status fields such as `attempted`, `persisted`, `skipped`, `auth_file`,
`resolved_auth_file`, `auth_file_source`, `billing_url`, `client_version`,
`user_agent`, `client_version_source`, `client_version_cache_source`,
`client_version_cache_path_class`, `model`, `status_code`, `attempt_count`,
`retry_count`, `poll_max_attempts`, `observation_count`, `inserted_count`,
`error_class`, and `error_message`. For D1-304 debugging, the event also
includes compact request/transport diagnostics such as `http_client`,
`request_method`, `billing_host`, `billing_path`, `billing_query_keys`,
`billing_query_present`, `header_names`, `include_model_override`,
`model_override_configured`, `client_identifier`,
`x_xai_token_auth_configured`, and `request_contract_fingerprint`.

The fingerprint is derived from the non-secret request contract only: HTTP
method, billing host/path, query key names, the actual client version and
user-agent, client identifier, whether `x-xai-token-auth` is configured,
model-override flags, and header names. It must not include authorization
tokens, account identity values, raw auth payloads, resolved IP addresses, the
configured cache path, cache contents, or the configured `x-xai-token-auth`
value. The event must not emit dedicated identity fields or raw auth headers.
It must not contain access tokens, refresh tokens, id tokens, client secrets,
account identity values (`user_id`, `team_id`, `email`, or the derived
`x-userid`, `x-grok-user-id`, `x-teamid`, and `x-email` headers), or the full
billing credential payload. Billing poll failures are logged and do not raise
out of the sidecar loop.

Successful sidecar billing polls copy the same safe request-contract evidence
into `rate_limit_observations.evidence` with
`request_contract_source=grok_billing_sidecar_poll`. This lets later DB-only
investigations distinguish snapshots inserted by the scheduled sidecar from
snapshots extracted from Grok passthrough/manual traffic without storing auth
tokens or account identity values. The evidence records the client version,
user-agent, and sanitized version source from the headers used by the successful
request.

Successful native Grok billing passthrough calls also record comparable
request-contract metadata in Langfuse/session-history metadata and copy the
fingerprint into `rate_limit_observations.evidence` when a Grok billing payload
is extracted. Those fields are prefixed with
`grok_billing_passthrough_` and include the HTTP client, method, target
host/path, query key names, outbound header names, user-agent, whether
`x-xai-token-auth` was configured, and a non-secret request-contract
fingerprint. They intentionally omit authorization tokens, account identity
values, raw auth payloads, resolved IP addresses, and the configured
`x-xai-token-auth` value. Compare that passthrough fingerprint with the
sidecar `request_contract_fingerprint` when investigating sidecar billing poll
parity.

## Codex Reset-Credit Poll Task

The sidecar can poll Codex reset credits and live usage every ten minutes.
It queues these checks before the browser session poll so an early rejection
can reach the refresh scheduler while the browser is still running.
An HTTP 401 with `token_expired`, `token_revoked` or `token_invalidated`
marks only the rejected access token for the next scheduled refresh check.
The poll itself never exchanges refresh tokens or redeems credits. Every run
independently reads every enabled `LITELLM_CODEX_OAUTH_INVENTORY` record, calls
the native ChatGPT reset-credit **detail** endpoint (default
`https://chatgpt.com/backend-api/wham/rate-limit-reset-credits`) and the native
ChatGPT live-usage endpoint (`AAWM_CODEX_USAGE_URL`, default
`https://chatgpt.com/backend-api/wham/usage`) with that record's exact
`Authorization: Bearer <token>` and `ChatGPT-Account-Id` headers, and
continues after any component-specific or account-specific failure. Failure of
reset-credit detail does not suppress live-usage polling for that account, and
failure for one account does not suppress either component for another.
Reset-credit rows use `public.provider_credit_observations`; live usage windows
are written synchronously to `public.rate_limit_observations`. The generic
quota resolver honors a configured `AAWM_CODEX_QUOTA_DSN`; it does not enforce
a particular database. This deployment must leave it unset or set it to the
same `aawm_tristore` DSN as quota consumers, not split scheduled Codex windows
onto another database. The provider-status script reuses the existing
observation schema.

`AAWM_CODEX_USAGE_URL` remains the backward-compatible env name for the live
usage URL and defaults to `/wham/usage`. Banked credits still come only from
the reset-credit detail endpoint. The aggregate `/wham/usage` response and its
rate-limit window reset fields are **not** credit expiry; only per-credit
`expires_at` from the detail `credits[]` entries (or explicit credit-level
fields) define banked credit expiry.

OPENAI-023 keeps reset-credit observations distinct from live quota-window
observations. Reset-credit success does not prove quota availability, and live
usage success does not rewrite banked credit state. Live usage parsing reads
`rate_limit.primary_window`; a base window of `604800` seconds is normalized as
the overall seven-day quota family. The recorder does not invent an overall
five-hour row, while provider-present Spark windows remain distinct
observations in their own family. Fresh-account weekly ranking uses the latest
available valid observation, including historical values whose reset has since
passed. Age and `stale` status do not force inventory-priority fallback.
Wrong-environment, wrong-family, malformed, or missing-value evidence remains
unusable for comparison. Only current confirmed exhaustion imposes a hard quota
exclusion; old zero values do not prolong it. Response-derived OpenAI telemetry
can still supply hard quota exclusions. Account identity remains the stable
configured account hash; credential material is never logged.

Relevant environment variables:

- `AAWM_CODEX_RESET_CREDIT_POLL_ENABLED`: enables the scheduled poll.
- `AAWM_CODEX_RESET_CREDIT_POLL_INTERVAL_SECONDS`: minimum seconds between poll
  attempts (default `600`).
- `AAWM_CODEX_OAUTH_WEEKLY_BALANCE_THRESHOLD_PCT`: minimum percentage-point
  pool spread in comparable latest-known weekly remaining quota required for
  fresh OpenAI account dispatches to prefer the highest remaining account
  (default `10`). Ties and incomparable observations retain inventory order.
- `AAWM_CODEX_OAUTH_QUOTA_OBSERVATION_ENVIRONMENT`: exact shared Codex quota
  producer scope. When unset, the consumer uses its runtime environment;
  explicitly empty scope disables comparison. Dev and alpha Compose both
  default to the provider-status sidecar's `AAWM_LITELLM_ENVIRONMENT` value
  (`dev` by default). Override both consumers together if the producer changes.
  Runtime environment labels and session-ownership namespaces are unchanged.
- `AAWM_CODEX_RESET_CREDIT_POLL_HTTP_TIMEOUT_SECONDS`: HTTP timeout.
- `AAWM_CODEX_USAGE_URL`: live usage poll URL (defaults to `/wham/usage`).
- `AAWM_CODEX_RESET_CREDIT_POLL_MAX_ATTEMPTS`: max attempts per scheduled run.
- `AAWM_CODEX_RESET_CREDIT_POLL_RETRY_BACKOFF_SECONDS`: retry backoff base.
- `AAWM_CODEX_QUOTA_DSN`: optional Postgres DSN used only for direct Codex
  quota persistence; falls back to the general sidecar DSN when unset.

Fresh account selection freezes one observation view for the entire consulted
account set, refreshing that set together when hydration is due. Unchanged
quota values may be deduplicated across polls; ranking does not require a row
or timestamp heartbeat every ten minutes. Poll cadence, deduplication and
storage are unchanged. Weekly comparison retains valid reset provenance and
the requested quota family without an age cutoff; accounts may have different
reset timestamps. Shared polls reflect account usage across dev and alpha,
not either process's request counts. Local response-derived observations do
not substitute for missing shared weekly comparison evidence. The comparison
policy, hard-exhaustion bounds and per-attempt audit contract are documented in
[model management](my-website/docs/proxy/model_management.md#managed-codex-oauth-account-failover).

The detail parser reads `credits[]` with `status`, `reset_type`, `granted_at`,
`expires_at`, `redeem_started_at`, and `redeemed_at` when present. Each visible
credit becomes one observation row with stable `credit_identity` (provider `id`
when present, otherwise a derived hash from account, family, grant/expiry, and
reset type). Normalized columns include `granted_at`, `expires_at`, `status`,
`redeem_started_at`, `redeemed_at`, `operator_annotation`, and `source_url`.
`available_count` is `1` per available credit row (aggregate available count in
poll events is the number of visible available credits). Seed/backfill metadata
in the recorder applies operator annotations and source URLs for known historical
credits and emits absent historical credits as `used` or `expired` rows without
storing secrets or raw account ids.

Lifecycle: credits still returned by the detail endpoint keep provider-derived
status (typically `available`) until `expires_at`; a visible or stored
`available` credit past `expires_at` without provider redemption timestamps is
inferred as `expired`. A previously stored `available` credit that no longer
appears before `expires_at` is inferred as `used`. Provider `redeemed_at` /
`redeem_started_at` are preferred when present.

Account identity is hashed (stable short SHA-256 prefix) before storage. Rows
omit `client` and `client_version`. Inserts dedupe on the latest row per
`credit_identity` when status, counts, timestamps, and annotations are unchanged.

Each due attempt emits `codex_reset_credit_poll` with sanitized fields such as
`account_label`, `account_hash`, `attempted`, `persisted`, `status_code`,
`attempt_count`, `retry_count`, `available_count`, `inserted_count`,
`quota_storage_status`, `quota_window_states`, `quota_period_states`,
`quota_health`, `poll_url`, `error_class`, and `error_message`.
`inserted_count` covers the synchronous reset-credit writer;
quota rows report `quota_storage_status=persisted` and
`quota_inserted_count` after the synchronous direct insert. Provider-exposed
scheduled quota windows are healthy when every window actually present in the
provider payload is fresh. Absent or unsupported scheduled quota is usable and
routes fail-open. Stale or unknown windows retain their reset/freshness evidence
but store no fabricated remaining or used percentage. Upstream scope and model
are
stored only when the response actually supplies them; a model-like limit name
is not promoted to model specificity.

`codex_quota_poll_aggregate` is `healthy` when every enabled account is usable
and each quota status is `healthy` or `absent`; `degraded` when at least one
account is usable but that condition fails; and `terminal` when no account is
usable.
Events must not contain access tokens,
refresh tokens, raw auth headers, account IDs, emails, or credential paths.

The detail endpoint is undocumented and provider-owned; shape may change without notice.

## One-Shot Exit Policy

With `--once`, enabled `grok_oidc_refresh`, per-account
`codex_oauth_refresh`, `xai_oauth_refresh`, and `nous_oauth_refresh` events
are required tasks. A successful refresh or successful no-op/skipped refresh
satisfies the task. For managed xAI OAuth and Nous Portal OAuth, a later cycle
that skips because the previous attempt returned `invalid_grant` /
`refresh_token_reused` on the same credential identity is a successful skip,
not a second token-endpoint call. Any required failure returns a non-zero
process status.
Telemetry, metadata repair, passive health, Kimi work, and aggregate events
are optional; their failures are reported as optional degradation without
changing the required exit status. Native Grok OIDC, managed xAI OAuth, and
Nous Portal OAuth remain separate credential families and tasks.


## Observability Anomaly Scan Task

The same sidecar can also run a scheduled session-history and rate-limit
telemetry anomaly scan. This is separate from the five-minute provider
front-door probes, credential refresh tasks, and ten-minute allowance/billing
tasks. When enabled, the
scan reads recent `public.session_history` and `public.rate_limit_observations`
rows and looks for persistence or mapping inconsistencies such as missing
provider/model fields, alias metadata that was not promoted, token or tool
activity counters that do not match persisted activity, parsed git commit/push
activity counters that were not rolled up to `session_history`, or stale
rate-limit reset timestamps that still have matching recent traffic. Git
commit/push anomaly triggers use the parsed `session_history_tool_activity`
counter fields; broad command-text regex matches are retained only as bounded
example context because shell heredocs and generated notes can mention
`git commit` without executing it.

The history window uses `COALESCE(end_time, start_time, created_at)`. A call
that started before the cutoff still qualifies if it ended in the window.
Tool activity has its own `created_at` cutoff.

To index this window on Thoth, run the following once as the table owner
during a low-I/O maintenance window. The concurrent build scans the table
twice and adds index maintenance to writes. The script refreshes planner
statistics and prints the index definition. No sidecar restart is needed.

```sh
psql -X -d aawm_tristore \
  -f scripts/apply_session_history_observed_at_index_2026_12_14.sql
```

If the build fails, inspect the definition and validity of
`public.session_history_observed_at_idx` before retrying. The script stops
on a duplicate name. Verify the range scan with `EXPLAIN` and compare buffer
reads and duration on the next scheduled run.

Wait-accounting checkpoints are not completed provider usage. A row is treated
as a checkpoint for repository/provider coverage only when `call_type` and
`end_time` are null, `metadata` contains `wait_accounting`, and every token,
cache, tool, and cost value is zero or null. These rows are omitted only from
`missing_provider`, `missing_repository_for_agent_context`, and
`large_null_repository_cluster`; other session-history checks remain unchanged.
Finalized usage, legacy rows, and explicitly unresolved repository rows retain
their existing handling.

The `missing_repository_for_agent_context` class is limited to rows where a
repository should be derivable from trusted agent or AAWM alias context. Generic
native Grok shell/pager passthrough rows (`provider=xai`, `client_name=grok-build`,
`passthrough_route_family=grok_cli_chat_proxy`) are excluded when they are not an
AAWM alias and carry no trusted repository source.

Rows that have already been classified as Codex repository text with an
untrusted source (`metadata.tenant_id_source=repository_untrusted` and
`metadata.repository_tenant_fallback_skipped=true`) are not treated as
`missing_repository_for_agent_context`; those rows are unresolved attribution,
not proof that a trusted repository was dropped. The sidecar still surfaces
large groups of non-excluded null repositories through
`large_null_repository_cluster`, which lets operators investigate dashboard
`unknown` repository spikes without backfilling prompt-derived or file-like
repository guesses. Once a repair pass stamps
`metadata.session_history_repository_status=unresolved` and
`metadata.session_history_repository_unresolved=true`, those rows are no longer
treated as unclassified active anomaly intake; fresh unclassified null rows
remain actionable.

The `stale_rate_limit_reset_with_recent_traffic` class only considers rate-limit
observations whose `observed_at` falls inside the same recent lookback window
used for the scan (`AAWM_OBSERVABILITY_ANOMALY_SCAN_LOOKBACK_HOURS`). Older
reset rows are ignored so historical `DISTINCT ON` snapshots cannot be matched
against unrelated recent provider traffic. Rows with a non-null `account_hash`
are also skipped for this anomaly because `session_history` does not carry a
matching account identifier; joining only on provider/model would produce
cross-account false positives until same-account traffic can be proven.

Relevant environment variables:

- `AAWM_OBSERVABILITY_ANOMALY_SCAN_ENABLED`: enables the scheduled scan task.
- `AAWM_OBSERVABILITY_ANOMALY_SCAN_INTERVAL_SECONDS`: minimum seconds between
  scan attempts. Defaults to `3600`.
- `AAWM_OBSERVABILITY_ANOMALY_SCAN_LOOKBACK_HOURS`: recent database window
  scanned for anomalies. Defaults to `4`.
- `AAWM_OBSERVABILITY_ANOMALY_SCAN_STATEMENT_TIMEOUT_MS`: bounded statement
  timeout for each analytical query. Defaults to `15000`.
- `AAWM_OBSERVABILITY_ANOMALY_SCAN_ERROR_LOG_DIR`: directory for
  `<environment>-error.jsonl` anomaly intake. Defaults to
  `LITELLM_AAWM_ERROR_LOG_DIR` when set, otherwise `/app/.analysis`.
- Shared size bound (same env var as the generic AAWM error sink):
  `LITELLM_AAWM_ERROR_LOG_MAX_BYTES` (default `10485760` / 10 MiB). The sidecar
  refuses appends that would exceed this projected size rather than rotating or
  rewriting the shared active file. `LITELLM_AAWM_ERROR_LOG_BACKUP_COUNT` is not
  used by this writer (backup-count `0` must never delete unresolved intake here).

In managed dev compose the task is enabled by default with its independent
one-hour cadence. The scan uses the sidecar environment name
(`AAWM_LITELLM_ENVIRONMENT`) for the output filename, so a `dev` sidecar writes
`/app/.analysis/dev-error.jsonl` inside the container and `.analysis/dev-error.jsonl`
in this repo when `.analysis` is mounted.

Each due attempt emits a separate `observability_anomaly_scan` JSON line with
sanitized status fields such as `attempted`, `status`, `lookback_hours`,
`anomaly_count`, `anomaly_classes`, `error_log_record_count`, and
`error_log_path`. Healthy scans keep `status=healthy`. When one or more anomaly
classes match, the scan sets `status=anomalies_found` and appends only new or
materially changed anomaly intake rows into the environment error file.

Intake write behavior (RR-089):

- **Append-safe shared sink**: the sidecar only opens
  `<environment>-error.jsonl` with `O_APPEND` (create+write). It never rewrites,
  truncates, renames, rotates, or unlinks the active shared JSONL. Concurrent
  generic/terminal AAWM writers that append to the same path therefore cannot
  lose rows to a sidecar read/merge/`os.replace` race.
- **Dedupe / standing check**: records are keyed by
  `(environment, anomaly_source, anomaly_class)` against the latest prior row for
  that identity in the active file (read-only index). An identical standing
  anomaly is not re-appended every scan interval (`error_log_record_count=0`).
  Material changes (row_count, expected, lookback, or sample identities) append a
  fresh durable row with a new `observed_at`; prior unresolved rows remain until
  operator cleanup. Distinct anomaly classes remain separate rows.
- **Preserve unrelated intake**: non-`aawm_observability_anomaly` JSONL rows
  already present in the active file are left untouched because the file is never
  rewritten. Unresolved intake is never deleted merely because it is unresolved,
  including when `LITELLM_AAWM_ERROR_LOG_BACKUP_COUNT=0`.
- **Bound growth / projected-size refusal**: if `current_size + pending_line_bytes`
  would exceed `LITELLM_AAWM_ERROR_LOG_MAX_BYTES`, the write is refused
  (`error_log_record_count=0`) and existing intake is left intact. Ownership/mode
  repair still runs after successful appends only.
- **Operator signal**: `error_log_record_count` is the number of anomaly rows
  newly appended on that scan, not the total lines in the file.

Each anomaly record uses `event=aawm_observability_anomaly` and should
include at least:

- `environment`
- `observed_at`
- `error_class`
- `error_message`
- `anomaly_class`
- `anomaly_source` (`provider_status_observations_sidecar`)
- `lookback_hours`
- `row_count`
- `expected`
- bounded `examples`
- `recommended_todo`
- `cleanup_requirement`

The examples are intentionally bounded samples for triage. They must not include
raw prompts, tool arguments, request or response bodies, auth headers, API keys,
or credential payloads.

Treat these JSONL rows as normal active error intake, not as a separate queue.
Convert each anomaly class into or update a matching `.analysis/todo.md` item,
investigate the underlying telemetry mapping or persistence path, verify healthy
data, and then delete or archive the source `<environment>-error.jsonl` file once
the anomaly is resolved and recorded in completed notes. Scan failures are logged
as `status=scan_failed` on the sidecar event and do not raise out of the sidecar
loop.

## Langfuse ClickHouse `default.observations` metadata (Map)

Langfuse stores observation metadata in ClickHouse as a **Map**, not a JSON
string column. On `aawm-clickhouse`, `default.observations.metadata` is
`Map(LowCardinality(String), String)` (values are strings). Related columns
used in provider audits include `provided_model_name` (`Nullable(String)`) and
`start_time` (`DateTime64(3)`).

**Do not** filter provider identity with `JSONExtractString(metadata, 'custom_llm_provider')`
or similar JSON extractors on `metadata`; ClickHouse returns Code 43
`ILLEGAL_TYPE_OF_ARGUMENT` because the first argument is not JSON text.

**Use Map key access instead**, for example:

```sql
metadata['custom_llm_provider'] = 'anthropic'
```

Example Anthropic/Claude observation count (July 2026 window), verified after
replacing the bad predicate:

```sql
SELECT count()
FROM default.observations
WHERE start_time >= toDateTime64('2026-07-01 00:00:00', 3)
  AND (
    provided_model_name ILIKE '%claude%'
    OR provided_model_name ILIKE '%anthropic%'
    OR metadata['custom_llm_provider'] = 'anthropic'
  );
```

This repo's backfill scripts already use `metadata[...]` patterns; ad-hoc probes
and sibling dashboards should follow the same shape.
