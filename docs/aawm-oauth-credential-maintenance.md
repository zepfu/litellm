# AAWM OAuth Credential Maintenance

## MS-030/MS-031: managed Kimi contract boundary

The supported native client for this contract is the Thoth installation at
`/home/zepfu/.kimi-code/bin/kimi`. Capture its current supported behavior
locally; a historical WSL installation is not the client authority.

`MS-032` installed the Thoth daily updater as `thoth-kimi-update.service` and
`thoth-kimi-update.timer`. Both were disabled and inactive on October 20,
2026. CLI self-update is separate from OAuth credential refresh and is not a
prerequisite for the managed contract. Verify the installed client and unit
state before maintenance; updater activation and descriptor publication require
separate rollout authorization.

All AAWM Moonshot traffic is OAuth-only through `kimi_code/*` and the Kimi Code
`/coding/v1` upstream; no AAWM route uses a Moonshot API key. Generic upstream
LiteLLM `moonshot/*` support remains unchanged caller-supplied API-key
functionality. It is not converted to OAuth, governed by this descriptor, or
selected as an AAWM route or fallback.

Managed chat, the Codex and Claude adapters, the raw gateway, and usage
polling consume one sanitized native contract descriptor. It contains the
exact endpoint `https://api.kimi.com/coding/v1`, native client name/version,
the native `User-Agent` and header names, service-owned non-personal identity
values, issued/expiry timestamps, and an integrity digest. It contains no
bearer or refresh token and no workstation hostname, hardware model, kernel
release, personal device identifier, account, session, or caller identity.

Managed model allowlisting remains in existing `kimi_code` provider
metadata/config and is not part of this descriptor. Native usage/chat
correlation remains polling and persistence behavior outside the descriptor.

The descriptor is authoritative and caller-spoof rejection is mandatory.
Validate and publish replacements atomically so readers see a new snapshot
without a restart. The host descriptor directory is configured by
`AAWM_KIMI_NATIVE_DESCRIPTOR_DIR` and mounted read-only at
`/app/kimi-descriptor`; consumers read
`/app/kimi-descriptor/native-contract.json`. The image contains the
resolver, not a captured descriptor or OAuth credential.

Alpha mounts the same host directory,
`/home/zepfu/.kimi-code/native-contract`, read-only at
`/run/aawm/kimi-descriptor` and sets `LITELLM_KIMI_NATIVE_CONTRACT_PATH` to
`/run/aawm/kimi-descriptor/native-contract.json`. All consumers use the one
descriptor published by `thoth-kimi-update.service`, scheduled daily by
`thoth-kimi-update.timer`. Read the loaded descriptor to establish each
consumer's native client identity.

The standalone image default
`LITELLM_KIMI_NATIVE_CONTRACT_REQUIRED=false` is compatibility mode and does
not establish exact-parity acceptance. Managed dev Compose defaults the gate
to `true`. Required mode needs a current descriptor or a previously valid
descriptor within the bounded last-known-good window; when neither is
available, it returns a sanitized 503 before Kimi provider egress. A fresh,
replay-safe Codex alias request may continue to the next configured eligible
candidate. Direct Kimi routes and pinned or non-fresh requests retain the Kimi
refusal. The Kimi adapter keeps its native endpoint and OAuth route; this
failure does not retry through a Moonshot API key or generic `moonshot/*` route.

This document is the operator-facing maintenance guide for AAWM OAuth and OIDC
credential files used by LiteLLM and the provider-status sidecar. It covers the
shared publish path introduced and hardened under RR-065, RR-074, RR-075, and
RR-092.

Related deeper context:

- `docs/aawm-session-history.md` (per-provider route ownership and telemetry)
- `docs/aawm-provider-status-observations.md` (sidecar probe and auth observation loop)

## Scope

| Family | Writer | Typical consumer | Default portable auth path |
| --- | --- | --- | --- |
| Codex / ChatGPT OAuth | Provider-status sidecar, using `scripts/codex_oauth_refresh.py` once per enabled inventory record | LiteLLM Codex adapter routes | Explicit `LITELLM_CODEX_OAUTH_INVENTORY`; managed dev enrolls `/home/zepfu/.codex/account1.auth.json` and `/home/zepfu/.codex/account2.auth.json` |
| Managed xAI OAuth (`oa_xai/*`) | `scripts/xai_oauth_refresh.py` (sidecar) | LiteLLM managed xAI OAuth routes | `~/.litellm/xai/oauth-auth.json` |
| Grok native OIDC | `scripts/grok_oidc_refresh.py` (sidecar) | LiteLLM Grok native routes | Caller-supplied configured path |
| Kimi Code CLI OAuth (`kimi_code`) | Existing Kimi Code CLI grant; sidecar refresh only when enabled | Configured LiteLLM Kimi Code consumers | `~/.kimi-code/credentials/kimi-code.json` |
| Nous Portal OAuth (`nous`) | `scripts/nous_oauth_refresh.py` (sidecar); Hermes CLI is break-glass re-login only | LiteLLM read-only Hermes consumers | `~/.hermes/auth.json` |

LiteLLM is a **read-only consumer** of these files during request handling. It
selects a still-valid access token (or fails the candidate with a clear
refresh-required message). It must not refresh, seed, or rewrite these
credentials on the request path. Direct Nous inference reads
`providers.nous` then `credential_pool.nous`. Request loading, refresh
defaults, sidecar configuration, and passive health share one auth file.
Direct Codex Responses requests for `nous/...` use the Nous adapter without
selecting an OpenAI OAuth account or API key. Route and session history
identify Nous even when OpenAI Codex OAuth inventory is enabled.
Precedence is an explicit non-default path, then
`AAWM_NOUS_OAUTH_AUTH_FILE`, `LITELLM_NOUS_OAUTH_AUTH_FILE`,
`LITELLM_HERMES_AUTH_FILE`, `AAWM_HERMES_AUTH_FILE`, else
`~/.hermes/auth.json`. A blank value falls through. Request loading expands
that selection immediately. Sidecar refresh and passive health expand the
same file at use and keep the portable `~/.hermes/auth.json` string when the
default file is selected. When an older request or sidecar order would open
a different file, the process logs the winning source and the legacy source
labels only.

### Native Grok OIDC request snapshots

Native Grok request preparation reads the OIDC credential and client-version
cache through immutable, process-local snapshots. Descriptor metadata checks,
file reads, and JSON validation run off the request event loop. Each
credential/version path has a single-flight validation lock; a file-generation
change or route-safety expiry invalidates the cached snapshot before a later
request rebuilds it. Missing, malformed, ambiguous-scope, expired, or
near-expiry records fail closed. Request handling never refreshes or writes
these files.

### Managed xAI OAuth request snapshots

Managed xAI request preparation uses an immutable, process-local snapshot
keyed by credential family, canonical auth-file target, and exact scope.
Configuration resolution, descriptor metadata checks, file reads, and JSON
validation run off the request event loop. Concurrent requests share one
single-flight parse for a credential generation. A change in file identity or
metadata, or entry into the route-safety expiry buffer, invalidates the cached
snapshot before a later request rebuilds it. Missing, malformed, ambiguous-
scope, expired, or near-expiry records fail closed; request handling never
refreshes or writes the managed credential file.

When managed xAI returns a provider-owned `401` before response commitment,
alias routing, direct LiteLLM async routes, OpenAI passthrough, and the
Anthropic compatibility adapters may make one recovery attempt. The retry
reuses the exact request body and the exact bound file and scope. It is
allowed only when a forced reread reports a changed trusted generation with
the same non-secret account identity. An unchanged generation, a second
`401`, missing or unproven account evidence, or a different account ends
recovery; native Grok OIDC does not use this policy.

### Managed xAI account inventory and rollover

Set `LITELLM_XAI_OAUTH_INVENTORY` to one strict JSON object to use more than
one managed xAI OAuth record:

```json
{
  "schema_version": 1,
  "accounts": [
    {
      "label": "primary",
      "auth_path": "/run/secrets/xai-primary.json",
      "scope": "https://auth.x.ai::example-primary",
      "priority": 0,
      "enabled": true,
      "expected_account_identity": "sha256:0000000000000000000000000000000000000000000000000000000000000000"
    },
    {
      "label": "secondary",
      "auth_path": "/run/secrets/xai-secondary.json",
      "scope": "https://auth.x.ai::example-secondary",
      "priority": 1,
      "enabled": true,
      "expected_account_identity": "sha256:1111111111111111111111111111111111111111111111111111111111111111"
    }
  ]
}
```

Every enabled entry has one exact auth-file/scope selector, a unique safe label,
and an identity pin derived from the credential record's nonsecret account
identity. The request path never discovers records by scanning files or accepts
an account selection from client metadata. Invalid inventory, disabled records,
or a pin mismatch leave that record unavailable before provider I/O. When the
inventory variable is absent, the existing explicit one-file configuration
remains one legacy account lane without requiring added account fields or
ID-token verification. Existing account evidence is used when present; without
it, the lane identifies only the configured file/scope record, not the upstream
account. No bootstrap or metadata publication is required. That record-only
binding cannot detect account replacement within the same file and does not
qualify for same-account generation recovery after a `401`.

Each record receives a separate server-owned lane and rate-observation
identity. Fresh, unbound traffic can move to an untraversed record only after a
provider-returned `401`, `429`, or recognized quota failure. Same-account
generation reread remains the first `401` recovery path. Continuations,
`previous_response_id`, and other account-bound state remain pinned to their
original record and fail explicitly rather than switching accounts. Attempt
metadata distinguishes provider-call ordinal from account-traversal ordinal;
rate observations use inventory-derived account and scope identities and reject
inbound replacements.

### Managed xAI concrete-send accounting

Managed xAI request accounting is request-scoped and observational. A send is
recorded only after the exact target and request headers pass the managed-route
egress guard and immediately before the concrete HTTP transport send. The
counter is not a retry budget, does not authorize another candidate, and does
not accept account identity from inbound metadata. Connection-level retries
that construct a new concrete request are recorded as separate sends.

Managed xAI candidate attempt metadata may include:

- `xai_oauth_actual_send_count`: the number of concrete managed xAI sends
  produced by that candidate attempt.
- `xai_oauth_actual_send_ordinal`: the request-global ordinal of the last
  concrete send in the attempt, when at least one send occurred.
- `xai_oauth_provider_attempt_ordinal`: the same concrete-send ordinal used
  for provider-attempt accounting; it is distinct from
  `xai_oauth_account_traversal_ordinal`.
- `xai_oauth_actual_send_counter`: a bounded snapshot containing
  `actual_send_count`, `next_send_ordinal`, `last_send_ordinal`,
  `max_records`, and credential-free `records`.

Each bounded record contains only `ordinal`, the server-selected record's
`account_hash`/`lane_key`, a truncated `target_fingerprint`, and the
low-cardinality `route_family`. It never contains tokens, raw account IDs,
authorization headers, or raw target URLs. The record window is capped at 32
entries; the monotonic total and ordinals remain authoritative after older
records roll out of the window.

An attempt with zero concrete sends reports
`xai_oauth_actual_send_count=0`, omits send ordinals, and retains
`attempted_provider_call=false`. Local route, credential-readiness, validation,
or transport-construction failures before the guarded send do not advance the
counter. Managed Responses requests disable automatic redirects so a 3xx
response is rejected by the existing managed xAI redirect contract rather than
creating an unobserved credential-bearing follow-up send. Generic provider
requests keep their existing redirect behavior.

### Managed xAI direct continuation ownership

Direct managed xAI Responses traffic with `previous_response_id` or other
provider-owned continuation state may proceed only when server state proves
both the canonical session and the exact continuation/account association. A
durable session-owner record containing provider, route, and account
attributes is not sufficient: it does not bind the submitted response ID. If
that association is missing, conflicting, or otherwise unproven, LiteLLM
returns a structured non-failover `409` before primary inventory selection,
credential snapshot loading, or provider I/O.

This path does not trust inbound account metadata, create a response-to-account
store, strip the continuation identifier, or fall back to the configured
primary account. Alias and candidate dispatch may preserve a validated
server-bound account already attached to the current request; that binding is
not inferred from client metadata. Requests without provider-owned continuation
state use normal server-owned selection and remain unchanged.

## OAuth refresh deadline contract

Scheduled Grok OIDC, Codex OAuth, managed xAI OAuth, Kimi OAuth, and Nous
Portal OAuth refreshes use deadline-aware eligibility. The default
`300`-second eligibility/retry cadence is not the normal refresh authority.
Grok, managed xAI, and Nous retain their minimum-or-half-life threshold.

Codex normally refreshes when the remaining lifetime reaches the smaller of
the configured buffer and half the issued lifetime. For managed credentials
with known issue and expiry times, the sidecar also sets a deadline 24 hours
after issue. The earlier deadline wins because OpenAI can reject a token
before its advertised expiry. A ten-day token is due after one day. A
one-hour token with the default buffer is due with five minutes remaining.

Missing lifetime metadata uses the configured buffer and marks the estimate
degraded. Missing expiry makes the credential immediately eligible and
degraded. Inspection, locked execution and telemetry use the same effective
threshold. If a failed post-refresh inspection lacks expiry, the scheduler
retains the pre-inspection lifetime, threshold, source and degraded flag
and reports the failure separately. Each account keeps its own retry timer.

Development Compose defaults `AAWM_GROK_OIDC_FORCE_REFRESH=0` and
`AAWM_CODEX_OAUTH_FORCE_REFRESH=0`, so scheduled checks respect each
credential's refresh deadline.

Kimi Code uses the existing host Kimi CLI credential in place. It is not a
LiteLLM-owned second grant. A configured managed `kimi_code` route consumes the
same credential read-only; possessing the file or naming an alias does not
enable routing or transport by itself.

### Managed xAI failure classification and generation recovery

Managed xAI refresh reports only sanitized, stable error classes. The only
terminal classes are the exact JSON `error` values `invalid_grant` and
`refresh_token_reused` from an HTTP `400` token-endpoint response. They suppress
another token-endpoint attempt only while the stable file/scope
`credential_identity` remains the same and the nonsecret
`credential_generation` remains unchanged. Transport failures, timeouts, DNS
failures, retryable HTTP statuses, other HTTP failures, malformed responses,
and local refresh failures remain bounded and retryable. Provider response
bodies and descriptions are not retained in refresh summaries or observations.

A failed managed xAI refresh remains authoritative through later not-due
scheduler cycles and a passive local-file inspection of that same credential
generation. The passive inspection records local usability separately and
cannot manufacture a refresh or token-endpoint success timestamp. If it
observes a different `credential_generation`, the sidecar reinspects the local
file once before using that result. It only accepts the replacement when the
stable `credential_identity` still matches. Only a successful actual refresh or
a confirmed different usable generation clears failed-refresh state and
terminal suppression; an unusable or stale passive snapshot does not.

## Portable default paths

Refresh scripts with built-in auth-file defaults and the in-package xAI OAuth
helpers use **portable `~`-relative defaults** expanded with
`Path.expanduser()` at use sites. Grok OIDC requires the caller to provide its
credential path. Defaults must not hardcode a specific operator home directory.

| Credential | Auth file default | Lock file default |
| --- | --- | --- |
| Codex standalone one-file refresh primitive | `~/.codex/auth.json` | `~/.codex/auth.json.lock` |
| Managed xAI OAuth | `~/.litellm/xai/oauth-auth.json` | `~/.litellm/xai/oauth-auth.json.lock` |
| Grok OIDC | Caller-supplied configured path | same directory, `.lock` sibling when configured |
| Kimi Code CLI OAuth | `~/.kimi-code/credentials/kimi-code.json` | `~/.kimi-code/oauth/kimi-code` (native `proper-lockfile` creates the transient `kimi-code.lock` directory) |
| Nous Portal OAuth | `~/.hermes/auth.json` | `~/.hermes/auth.lock` (Hermes-native `Path.with_suffix(".lock")`; not `auth.json.lock`) |

Override paths with the normal env vars for the family in use (for example
`AAWM_CODEX_AUTH_FILE` / `AAWM_CODEX_LOCK_FILE` only for the standalone Codex
one-file primitive, `AAWM_XAI_OAUTH_AUTH_FILE` /
`LITELLM_XAI_OAUTH_AUTH_FILE`,
`AAWM_KIMI_OAUTH_AUTH_FILE` / `LITELLM_KIMI_OAUTH_AUTH_FILE`,
`AAWM_NOUS_OAUTH_AUTH_FILE` / `LITELLM_NOUS_OAUTH_AUTH_FILE`,
`LITELLM_XAI_GROK_AUTH_FILE`,
variants). Compose may bind the expanded host path into containers; the script
defaults themselves remain `~`-relative so other operators and hosts work
without patching source.

`LITELLM_CODEX_AUTH_FILE` is no longer a managed proxy enrollment surface.
Managed Codex proxy consumers require the explicit inventory below and do not
fall back to `~/.codex/auth.json`, directory scans, backup files, path globs, or
`api.openai.com`.

## xAI credential scope selection

Managed xAI and native Grok OIDC readers select the exact configured scope.
They never choose the first nested credential-like record. An unambiguous
legacy flat record remains supported only when the top-level object contains
the credential fields and no nested credential-like records. A multi-record
document with a missing configured scope fails closed before provider/token I/O
or refresh publication; migrate it by placing the intended record under the
configured scope key. Diagnostics identify the selection failure without
including credential contents.

Managed xAI request and sidecar consumers share one file/scope resolver. Every
supplied auth-file and scope value must agree before precedence selects a
source. The nonsecret `credential_identity` is derived only from the canonical
auth-file target and exact scope, so it remains stable when the token record is
rotated and does not disclose raw paths, tokens, or file metadata.
`credential_generation` is a separate nonsecret digest of the published file
generation and safe lifecycle metadata; it changes when the managed credential
record is replaced. A configuration conflict has no selected identity and
fails before credential or provider I/O.

### Managed xAI lifecycle states

Request readiness, refresh eligibility, and passive health use the same
side-effect-free lifecycle evaluator. It distinguishes `structurally_valid`,
`access_available`, `refresh_possible`, `expiry_available`, `refresh_due`,
`route_usable`, and `terminal_unrefreshable`, with named states for malformed,
access-unavailable, expiry-unavailable, expired, refresh-due, and fresh records.
The route-safety buffer and proactive refresh threshold are separate controls:
`refresh_due` does not by itself make a credential unusable for a request.
Refresh-only records cannot serve requests, access-only records become terminal
when due, and missing or malformed expiry remains degraded and eligible for
safe refresh rather than being treated as permanently fresh.

`AAWM_XAI_OAUTH_REFRESH_BUFFER_SECONDS` is the writer's proactive refresh
minimum. `LITELLM_XAI_OAUTH_REFRESH_BUFFER_SECONDS` is the consumer
route-safety buffer shared by request readiness and sidecar health/eligibility.
They are intentionally independent; helper calls without an explicit writer
buffer retain the compatibility fallback from the writer setting to the
consumer setting and then the 300-second default.

Managed xAI refresh writers derive the default lock from that same canonical
auth-file target, using its `.lock` sibling. This lets unrelated custom auth
files refresh concurrently while all aliases for one file share one advisory
lock. `AAWM_XAI_OAUTH_LOCK_FILE` and `--xai-oauth-lock-file` may be supplied
only as aliases of that canonical sibling; arbitrary lock paths, lock
symlinks, and auth-file collisions fail closed.

## Managed xAI egress boundary (XAI-035/XAI-041)

Managed `oa_xai/*` requests retain the `xai_oauth` credential family and the
`xai_oauth_api` route family through transport, output guards, and egress
telemetry. Native `xai/*`/Grok OIDC requests remain separate
(`xai_grok_oidc` and `grok_cli_chat_proxy`); neither family may be substituted
for the other.

The managed API base must be HTTPS on `api.x.ai`, with no URL credentials,
fragment, non-default port, or query string. The base may be the host root or
`/v1`; the final request target is restricted to
`/v1/chat/completions` or `/v1/responses`. Managed requests send the selected
access token only as `Authorization: Bearer ...`. Inbound authorization and
duplicate `api-key`/`x-api-key` headers are excluded from the managed request,
while `forward_headers=False` remains in force. The generic OpenAI/Azure header
assembler is unchanged for callers that require `api-key`.

Managed xAI transport disables automatic redirect following and rejects a
`3xx` response before any credential-bearing follow-up request. Egress
rejections preserve the managed/native family distinction in sanitized
telemetry; authorization values, access tokens, and full inbound headers are
never recorded.

## Codex ordered account inventory (OPENAI-001)

`LITELLM_CODEX_OAUTH_INVENTORY` is a versioned JSON object whose `accounts`
array explicitly enrolls each credential. Managed development Compose supplies
the same inventory to the proxy and provider-status sidecar:

| Label | Auth path | Independent lock path | Priority | Weight | Enabled | Models |
| --- | --- | --- | --- | --- | --- | --- |
| `account1` | `/home/zepfu/.codex/account1.auth.json` | `/home/zepfu/.codex/account1.auth.json.lock` | `10` (primary) | `1.0` | `AAWM_CODEX_OAUTH_ACCOUNT1_ENABLED` (default `true`) | `["*"]` |
| `account2` | `/home/zepfu/.codex/account2.auth.json` | `/home/zepfu/.codex/account2.auth.json.lock` | `20` (overflow) | `1.0` | `AAWM_CODEX_OAUTH_ACCOUNT2_ENABLED` (default `true`) | `["*"]` |

The December 28, 2026 import used these sources. Only the sidecar should
refresh each imported grant. The source copy can become stale after rotation.
Verify the pinned identity before any replacement.

| Label | Source host auth | Owner |
| --- | --- | --- |
| `account1` | Sopdet `~/.codex/auth.json` | `rdkick+openai@pm.me` |
| `account2` | Seshat `~/.codex/auth.json` | `rdkick+openai2@pm.me` |

The inventory orders accounts by numeric priority, then declaration order.
This puts `account1` before `account2`. The per-record `weight` does not
affect that order. Fresh requests can prefer another account under
[weekly quota balancing](#codex-multi-account-request-routing-openai-004-openai-029).
Labels are stable, non-secret operator names.
Configured labels differ from hashed upstream identities and must not be used
interchangeably.
Each record separately pins a 12-character lowercase SHA-256 prefix derived
from the raw upstream ChatGPT account ID. The required values are supplied
outside tracked configuration:

```bash
export AAWM_CODEX_OAUTH_ACCOUNT1_EXPECTED_HASH='<12 lowercase hex>'
export AAWM_CODEX_OAUTH_ACCOUNT2_EXPECTED_HASH='<12 lowercase hex>'
```

Generate each value from an operator-known raw account ID without echoing the
input:

```bash
./.venv/bin/python -c 'import getpass, hashlib; value=getpass.getpass("Raw ChatGPT account ID (hidden): ").strip(); assert value; print(hashlib.sha256(value.encode()).hexdigest()[:12])'
```

Do not put raw account IDs, token fields, credential contents, or invented hash
values in tracked config. Duplicate labels, auth paths, lock paths, or expected
account hashes fail closed. A file whose actual account identity no longer
matches its record's expected hash also fails closed without redefining the
label.

### Enrollment and removal

1. Publish each credential at its configured auth path as a regular file with
   mode `0600`; do not use a symlink.
2. Give each record its own sibling lock path. Never share a lock between
   records.
3. Generate the expected hash from the known upstream account ID using hidden
   input, then supply both required hash env values.
4. Render the Compose config and confirm both records, their order, paths,
   hashes, enable flags, and model eligibility before recreating consumers.
5. To stage removal, set only that record's `AAWM_CODEX_OAUTH_ACCOUNT*_ENABLED`
   value to `false` and redeploy. Remove the record from the explicit inventory
   before archiving its file. Unlisted files and backups are never enrolled.

### Restricting request routing to one account

`load_codex_oauth_inventory()` resolves each record's effective `enabled`
flag on every parse. Highest priority first:

1. Overlay JSON at `AAWM_CODEX_OAUTH_ACCOUNT_ENABLE_FILE` (default
   `/app/.analysis/runtime/codex_oauth_account_enable.json` in managed
   Compose). Object of `label -> boolean`, for example
   `{"account1": false, "account2": true}`. Missing file is a no-op.
2. Process env `AAWM_CODEX_OAUTH_ACCOUNT1_ENABLED` /
   `AAWM_CODEX_OAUTH_ACCOUNT2_ENABLED` (`1`/`true`/`yes`/`on` vs
   `0`/`false`/`no`/`off`). Unset/empty means no env override.
3. The inventory JSON `enabled` field from Compose interpolation.

On Thoth, alpha and dev share the persistent overlay selecting `account1`.
The retained production proxy sets `AAWM_CODEX_OAUTH_ACCOUNT2_ENABLED=false`
in its Compose override. These settings exclude `account2` from request
routing, including fallback. The separate maintenance sidecar still manages
both grants. Clearing the overlay restores the underlying alpha and dev
settings. The following commands inspect or change the overlay.

```bash
./.venv/bin/python scripts/set_codex_oauth_test_accounts.py --only account2
./.venv/bin/python scripts/set_codex_oauth_test_accounts.py --only account1
./.venv/bin/python scripts/set_codex_oauth_test_accounts.py --account1 on --account2 off
./.venv/bin/python scripts/set_codex_oauth_test_accounts.py --show
./.venv/bin/python scripts/set_codex_oauth_test_accounts.py --clear
```

A running proxy honors overlay/env changes on the next request's inventory
load. Async request and readiness paths parse the inventory JSON and overlay
off the event loop, then reuse that immutable snapshot for the rest of the
same request. An ordinary loader failure, including invalid UTF-8 or
unresolvable path expansion, is stored as a sanitized inventory error for
that request and is not reread by later affinity consumers. The failure does
not persist across requests. Changing only the Compose JSON interpolation
still requires a recreate.

The managed proxy mounts `/home/zepfu/.codex` read-only. The provider-status
sidecar mounts the same parent directory read-write so its lock and atomic
`os.replace` publication remain visible to readers. Keep directory mounts
rather than individual file mounts; bind-mounting one file can hide later
inode replacements. Any production proxy/sidecar deployment must preserve the
same read-only consumer and single-writer directory boundary.

### Rotation and rollback

- Normal token refresh stays under the record's own lock and publishes back to
  the same auth path. The stable label and expected account hash do not change.
- Enroll a dedicated ChatGPT sign-in grant for each inventory record. Sign in
  with a separate Codex home, validate the upstream account hash, then publish
  under the record's lock. The provider-status sidecar refreshes the enrolled
  grant. Native Codex sessions use their own login grant.
- For an intentional upstream identity replacement, disable that label first,
  publish the replacement to that label's path, update only its externally
  supplied expected hash, verify the rendered inventory, and then re-enable it.
- Roll back by restoring the prior same-label credential and its prior expected
  hash together. Never swap `account1` and `account2` files or hashes to recover
  from a failed rotation.
- An identity mismatch is a deployment or rotation error, not a reason to
  accept the new identity automatically.

The provider-status loop schedules refresh, passive health, reset-credit
detail polling, and live seven-day usage polling independently for every
enabled inventory record. In the managed two-account deployment, each due round
polls both enabled accounts for both components. Each label has separate timers
and its configured lock path. A failure for one record or one polling
component does not suppress another, and successful skipped/no-op refreshes
remain usable. Aggregate health is degraded while at least one record remains
usable and terminal when none do. Sidecar events and observations use only the
configured label and expected safe hash; they do not emit raw paths, account
IDs, or tokens.

For OPENAI-023, successful reset-credit results are distinct from quota-window
results; reset-credit success does not prove quota availability. Successful
payloads without `rate_limits` mean scheduled provider-exposed windows are
unavailable or unsupported, not that the credential is terminal. Routing fails
open and does not require a fixed five-hour or seven-day scheduled window;
response-derived OpenAI rate-limit telemetry remains the available quota signal
when scheduled polling lacks windows.

The live usage poll also stores paid-credit balance and restrictions separately
from reset-credit inventory. A current observation with usable paid credits
keeps the overall Codex account eligible when its weekly included allowance
reaches zero. A provider refusal still applies to the attempted account.
During alpha-only rollout, alpha reads the provider's usage endpoint when the
shared poll shows no weekly allowance and omits paid-credit fields. Alpha
caches that observation briefly and leaves credential refresh with the
sidecar.

When `LITELLM_CODEX_OAUTH_INVENTORY` is configured, all provider-status Codex
refresh, passive-health, and reset-credit/quota work uses only those inventory
records. The standalone `~/.codex/auth.json` and its lock remain a generic
single-file primitive for operation outside inventory mode; they are never a
managed-inventory fallback.

## Codex multi-account request routing (OPENAI-004, OPENAI-029)

Managed Codex OAuth request routing uses only the explicit ordered
`LITELLM_CODEX_OAUTH_INVENTORY`. New auto-agent selections expand each Codex
OAuth candidate template into one account lane per inventory record that is
enabled, model-eligible, and auth-healthy at load time.

For a fresh request, LiteLLM compares the eligible accounts' weekly quota
for the selected model family. If the spread reaches
`AAWM_CODEX_OAUTH_WEEKLY_BALANCE_THRESHOLD_PCT` (10 percentage points by
default), it selects the account with the most quota remaining. Inventory
order breaks ties and applies when the gap is smaller or the observations
are incomparable.

On direct Codex requests, a single validated `NEW_TASK` assignment can use
weekly balancing even when Codex puts its CFG-047 plaintext frame in
`encrypted_content`. LiteLLM recognizes the frame only for account ranking.
An existing account pin, a follow-up `MESSAGE`, opaque provider content or
other continuation state still prevents fresh selection. The original
request remains intact for ownership, retries and provider dispatch.

A fresh request may fail over only after an eligible account-scoped
failure, including definitive account
exhaustion (`usage_limit_reached`), an account-scoped rate limit,
candidate-unavailable, or a generic provider-returned `401` after provider
I/O. Each account is attempted at most once for those failover cases, and each
failed account receives only its own lane cooldown.

Cooldown publication runs through the host-globals bindings installed by
`cooldown_state.install()`. The shared `_publish_family_cooldown_memory`
helper must be included in that binding set so an account-scoped failure can
publish its cooldown before selecting an overflow account (OPENAI-073).

The required OpenAI continuation contract permits an established conversation
to move between eligible managed accounts in either direction when its current
account exhausts quota **or available capacity**. Capacity exhaustion alone is
sufficient; quota exhaustion is not an additional gate. Each provider send
must use the replacement account's matching token, account headers and
ownership, preserve provider/model and supported conversation/tool history,
avoid duplicate output or tool execution, and retain replacement-account
affinity on later turns. The binding is fixed per send, not for the lifetime
of the conversation.

Current implementation and acceptance must be distinguished from that
contract. `OPENAI-041` tracks the remaining binding and stock-client
migration acceptance; documentation does not establish that all four
direction/trigger combinations have passed. Current continuations are
owner-first and require replay-safe, fully client-carried, pre-commit state
and an eligible account-scoped failure before at most one planned overflow
move. Nonportable upstream-owned state remains pinned as described below.

Transient provider overload is distinct from an account exhausting available
capacity. The current OpenAI Responses capacity-retry path uses bounded
same-account retries with progressive waits and a request-wide deadline;
deadline exhaustion returns a retryable `503`. Paths using the legacy
transient policy retry once before returning a retryable pre-stream `503`.
These retry policies do not establish a quota-only account-migration rule or
prove that a transient overload is account exhaustion. Do not replay committed
output or executed tools to recover availability.

Raw OpenAI HTTP failures with `capacity_exhausted` or `server_is_overloaded`
in `error.code` or `error.type` use the same bounded capacity-retry policy.
Explicit quota, authentication, and terminal failures retain their existing
classification and take precedence over these capacity aliases.

Direct Codex account-failure routing also checks the request's replay commitment
before credential reload, ownership reset or overflow selection. If provider
execution is possible or response delivery has begun, it preserves the original
provider error and any account quota cooldown without attempting another send.
For example, a quota rejection remains a structured `429` with its reset hint;
it is not replaced by a replay-guard `409` from an attempted overflow send.

The configured `credential_affinity: interchangeable` pool keeps provider,
model, route, endpoint, and encrypted-state-format session affinity while
treating account label/hash/lane as per-attempt telemetry. Each account keeps
its independent credential, refresh state, lock, lane cooldown, and quota
telemetry. Confirmed exhaustion requires a fresh window with `exhausted=true`
and `remaining_pct <= 0`; stale, wrong-environment, malformed, expired-reset,
missing, or ambiguous quota evidence is not treated as confirmed exhaustion
and does not by itself remove an otherwise admissible account.

For managed OpenAI/Codex OAuth, a fresh request that receives a generic
provider-returned HTTP `401` after provider I/O advances to the next eligible
OAuth account without writing a process-local memory or Redis lane cooldown for
the failed lane. A `401` on a continuation or account-bound request remains
pinned to its recorded account and fails closed; it is not eligible for account
rotation.

When an operator disables the account that owns a direct Codex Responses
session, an interchangeable pool can resume it on an eligible enabled account.
LiteLLM verifies the saved label, identity hash and lane against the disabled
inventory entry before selecting a replacement. It skips the disabled
credential and records `account_disabled` as a local decision. Missing entries
and identity mismatches do not authorize a move.

The client must supply the complete replay-safe history, including any inline
reasoning and function calls. A signed account pin prevents this move. After
the replacement response completes, LiteLLM atomically updates the saved
owner if the original assignment still matches. Later turns use the new owner.

Nested `previous_response_id`, opaque `rs_*` references, and other
upstream-owned continuation state remain pinned to the recorded account even in
an interchangeable pool. Self-contained full adapter reasoning items with
local correlation IDs and no unresolved provider state are replay-safe.
Account-bound state, held or foreign ownership, incompatible
provider/model/route/state combinations, and post-commit retries also remain
pinned and fail closed. LiteLLM never drops required conversation state to
replay only the current delta.
Telemetry preserves guard-reset/rebind outcomes and second-selection failures
as their own events rather than relabeling them as inventory exhaustion. The
state itself is not persisted by the routing metadata: encrypted content,
prompts, credentials, and raw account identifiers are excluded. After the
first response byte, no account failover is planned.

Weekly balancing does not rotate accounts round-robin or move an
established conversation to equalize quota. A historical weekly poll can
inform ranking without extending a hard block.

When no account is admissible, the proxy returns a structured safe `429` that
may include skipped candidate metadata and terminal reset information built
only from configured labels, expected account hashes, lanes, and public quota
window fields.

Selected-account identity in request state, attempt records, and operator-facing
errors is limited to the stable label, expected hash, lane key, priority/weight,
failover ordinal, and related non-secret diagnostics. Raw ChatGPT account IDs,
tokens, credential paths, and secrets are never emitted. There is no
`api.openai.com` API-key fallback, `~/.codex/auth.json` enrollment, directory
scan, backup-file, or glob path for managed proxy Codex OAuth dispatch.

When `LITELLM_CODEX_OAUTH_INVENTORY` is configured, every otherwise-unclaimed
request with an explicit model to `/openai_passthrough/responses` uses that
account inventory regardless of whether model metadata recognizes the model.
Provider-specific xAI/Grok, Alibaba, Kimi, OpenRouter, and other claimed routes
are selected earlier and keep ownership. Model metadata describes capabilities
and pricing but is not credential admission. There is no `OPENAI_API_KEY`
fallback for those otherwise-unclaimed explicit Responses requests.

## Bounded alpha overload acceptance (OPENAI-087)

The request-local overload probe is disabled by default. It requires both
`AAWM_OPENAI_ALPHA_OVERLOAD_PROBE_ENABLED=1` and
`AAWM_LITELLM_ENVIRONMENT=litellm-alpha`, a fresh request, and the existing
CFG-004 admin authentication. A configured proxy master key is required;
without it, probe authorization returns `503 auth_unavailable`. Preserve this
guard. A temporary master key changes authentication for existing clients:
other bearer keys can return `400 no_db_connection` when no proxy database is
configured. Keep acceptance bounded and restore the original authentication
configuration and probe flag afterward.

The probe captures freshness once, before normal ownership admission, in its
immutable request control. Client continuations and prior held ownership are
rejected before reserving a provider call. Ownership created during the same
fresh request does not change that decision. The bound control survives removal
of the server-only header; disabled or unmarked requests create no probe state.

The server-only `x-aawm-openai-alpha-overload-probe-plan` header accepts these
fixed plans:

| Plan | Behavior |
| --- | --- |
| `overload` | One synthetic overload, followed by ordinary recovery eligibility |
| `overload,success` | One synthetic overload, then a real provider attempt |
| `overload,overload,overload` | Three synthetic overloads exhaust the normal call budget with no provider I/O; a fresh replay-safe native request returns retryable `409 aawm_session_owner_redispatch_required` |

Each synthetic response is HTTP 200 SSE containing `response.failed` with
`server_is_overloaded` and no output. It must pass through the normal
pre-output parser and request-scoped recovery coordinator after the normal
provider-call reservation. The probe does not add a retry owner or change
account selection, replay protection, deadlines, or call limits. A `success`
slot permits a real attempt; it does not guarantee provider success.

Under the normal three-call budget, `overload,success` reserves calls 1 and 2,
makes one actual provider send, and leaves one call available. Acceptance
requires nonempty recovered assistant output. The triple-overload plan reserves
calls 1, 2, and 3, makes no actual sends, and leaves no calls available.

The inner overload failure is retryable `503 server_is_overloaded`. The native
endpoint's existing outer owner converts exhausted, fresh replay-safe requests
to `409 aawm_session_owner_redispatch_required` with
`failure_phase=direct_openai_capacity_redispatch`; it asks the caller to
redispatch with a fresh ledger. Its `attempted_provider_call=true` describes
logical attempt consumption, not physical I/O. The synthetic receipts retain
`attempted_provider_call=false` and `provider_returned=false` for each injected
response. The inner `503` remains when caller redispatch is unavailable.

Acceptance must distinguish logical reservations, synthetic responses, actual
provider I/O, and the final delivered result. An ordinary successful request
alone does not prove overload recovery. Synthetic probes do not reproduce or
establish the cause of a historical upstream incident. Restore the enable flag
to `0` after bounded acceptance and verify the ordinary route.

## Shared atomic 0600 publication

All credential writers share the same private publish pipeline under
`litellm/secret_managers/`:

| Module | Responsibility |
| --- | --- |
| `credential_file_lock.py` | Nonblocking advisory `fcntl` flock; lock unavailability or contention fails closed |
| `credential_file_metadata.py` | Snapshot / resolve / apply uid, gid, mode |
| `credential_file_write.py` | Private temp create + atomic publish |
| `credential_error_sanitizer.py` | Secret-value redaction for error summaries |

Preferred one-shot write path is `write_and_publish_private_text()`:

1. Refuse if the final credential path is a symlink.
2. Create an exclusive same-directory temp with unpredictable name
   (`O_EXCL`, `O_NOFOLLOW` when available).
3. Create the temp with private mode at open time (**no umask window**); default
   mode is `0600`.
4. Apply ownership/mode metadata to the temp without following links.
5. Atomically `os.replace` the temp onto the final path.
6. Best-effort unlink the temp on any failure.

Group/other permission bits are always clamped back to private `0600`. A prior
file that was left group- or world-readable is corrected on the next successful
publish or metadata repair cycle rather than perpetuated.

Matching lock files sit beside the auth files. Writers acquire the advisory
lock with `LOCK_EX | LOCK_NB` and hold it for read/refresh/write, including
metadata repair on skipped refresh cycles where the script supports that
(Codex and Grok repair paths). Missing locking support, lock-file open failure,
or contention raises `CredentialFileLockError`; the writer performs no
unlocked credential mutation and does not wait indefinitely. The Codex,
managed xAI, and Grok refresh APIs catch that acquisition error at their
existing result boundary and return a sanitized failed refresh summary, so
sidecar and standalone callers retain the normal structured failure contract.

## Metadata env overrides

Publication preserves existing file ownership and private mode unless optional
env overrides are set. Each family uses the same shape:

| Purpose | Codex | Managed xAI | Grok OIDC | Kimi Code CLI | Nous Portal OAuth |
| --- | --- | --- | --- | --- | --- |
| UID | `AAWM_CODEX_AUTH_FILE_UID` | `AAWM_XAI_OAUTH_AUTH_FILE_UID` | `AAWM_GROK_OIDC_AUTH_FILE_UID` | `AAWM_KIMI_OAUTH_AUTH_FILE_UID` | `AAWM_NOUS_OAUTH_AUTH_FILE_UID` |
| GID | `AAWM_CODEX_AUTH_FILE_GID` | `AAWM_XAI_OAUTH_AUTH_FILE_GID` | `AAWM_GROK_OIDC_AUTH_FILE_GID` | `AAWM_KIMI_OAUTH_AUTH_FILE_GID` | `AAWM_NOUS_OAUTH_AUTH_FILE_GID` |
| Mode | `AAWM_CODEX_AUTH_FILE_MODE` | `AAWM_XAI_OAUTH_AUTH_FILE_MODE` | `AAWM_GROK_OIDC_AUTH_FILE_MODE` | `AAWM_KIMI_OAUTH_AUTH_FILE_MODE` | `AAWM_NOUS_OAUTH_AUTH_FILE_MODE` |

Rules:

- Values are optional non-negative integers (`0o600`-style literals accepted).
- Mode overrides that include group/other bits are rejected and fall back to
  `0600`.
- When overrides are unset, the writer snapshots the current file (via `lstat`)
  and re-applies that ownership/mode after refresh.
- Dev compose commonly sets host-user uid/gid and `0o600` so a previous
  container-owned `nobody:nogroup` credential is repaired on the next sidecar
  cycle without giving the LiteLLM container write access.

## Symlink refusal

Credential paths must be regular files, not symlinks. Shared helpers refuse
symlink targets at every sensitive step:

- snapshot (`lstat`, optional hard refuse)
- exclusive temp create (`O_NOFOLLOW` when available)
- metadata apply (`chown`/`chmod` without following links; `lchmod` preferred)
- final publish before and after `os.replace`

A symlink final path raises `CredentialPathIsSymlinkError` (for example
`Refusing symlink credential target: …`). Operators must point env vars at the
real credential file, not at a link that could redirect writes into an
unexpected location.

## Redacted errors (500 characters)

Refresh summaries, sidecar logs, and `provider_auth_observations` rows use
shared value redaction via `sanitize_credential_error_message()` with a default
**500-character** limit.

Behavior:

- Redacts secret *values* for known fields (`access_token`, `refresh_token`,
  `id_token`, `client_secret`, `key`, `agent_key`), not merely the field-name
  labels. `agent_key_id` is not a secret field.
- Handles bare `key=value` / `key: value`, quoted values, JSON forms, and
  query/form boundaries.
- Optionally redacts scoped `Authorization: Bearer …` credentials.
- Truncates the sanitized text to at most 500 characters (`...` suffix when
  truncated).

Rows and summaries must never include access tokens, refresh tokens, raw
auth-file contents, or raw auth-file path material beyond what operators already
configured.

## Kimi Code CLI credential ownership

Refresh tombstones that shared file only after an explicit refresh-token
revocation such as `invalid_grant`, and only when a bounded backoff and
authoritative reread still show the same credential generation. A peer
rotation wins and is left in place. Bare HTTP 401/403, `invalid_client`, and
policy failures are degraded authentication: they preserve the credential
bytes and do not publish a tombstone. Summaries redact token material.

The shared Kimi Code CLI credential and native lock target are:

```text
~/.kimi-code/credentials/kimi-code.json
~/.kimi-code/oauth/kimi-code
```

Use that same existing JSON in place. Do not copy it into a LiteLLM directory,
symlink it, or create another grant. The Kimi CLI's native `proper-lockfile`
lock for the `oauth/kimi-code` target is the transient sibling directory
`oauth/kimi-code.lock`; do not bind-mount that transient directory directly.

Dev compose has a strict writer/consumer split:

- `litellm-dev` bind-mounts only
  `~/.kimi-code/credentials/kimi-code.json` read-only. A configured Kimi Code
  request worker consumes that shared file and picks up later replacements on
  subsequent requests without a container restart.
- `provider-status-observations` receives read-write access only to
  `~/.kimi-code/credentials` and `~/.kimi-code/oauth`. The latter is required
  for the native `oauth/kimi-code` lock target and its `kimi-code.lock`
  directory; the sidecar does not receive the broader `~/.kimi-code` tree.
- The standalone sidecar CLI keeps scheduled Kimi refresh disabled unless
  `AAWM_KIMI_OAUTH_REFRESH_ENABLED=1` is set. Development Compose enables it
  by default and checks every 300 seconds because Kimi Code access tokens are
  short-lived. It refreshes the existing CLI grant in place under the native
  lock; it does not create or copy a credential. Override
  `AAWM_KIMI_OAUTH_AUTH_FILE`, `AAWM_KIMI_OAUTH_LOCK_FILE`, interval, timeout,
  or uid/gid/mode only when the deployment requires different host paths.

The compose contract controls credential ownership and hot-reload visibility;
it does not enable a Kimi route by itself. Managed-route behavior, exact model
IDs, and `/models` capability gating are documented in
[`moonshot.md`](my-website/docs/providers/moonshot.md#managed-kimi-code-oauth-aawm).
Before using a custom `KIMI_CODE_BASE_URL`, verify that the installed
Thoth client supports that endpoint with this exact default credential file.
A separate environment-scoped OAuth slot does not meet the shared-credential
contract. Keep the direct CLI on the official endpoint until that capability
is verified. Do not copy or symlink the credential or enroll another grant to
work around a client limitation.
Any production-equivalent deployment must preserve the same read-only worker
and single-writer sidecar contract, but production mutation remains a separate
operator-authorized rollout.

## Nous Portal OAuth credential ownership

The shared Hermes Nous Portal credential and Hermes-native lock are:

```text
~/.hermes/auth.json
~/.hermes/auth.lock
```

Hermes derives the lock with `Path.with_suffix(".lock")` on `auth.json`, so the
lock is `~/.hermes/auth.lock`, not `auth.json.lock`. Do not create a second lock
file. Stay in the Hermes file; do not copy the credential into a LiteLLM-owned
path.

This file is a **shared multi-provider store**. Automatic refresh must mutate
only `providers.nous` and the matching `credential_pool.nous` entry (prefer
`source == "device_code"`, else the sole oauth object). Preserve every other
`providers` / `credential_pool` entry, `active_provider`, and unrelated keys.
Do not `sort_keys` the whole payload.

The provider-status sidecar (`scripts/nous_oauth_refresh.py`) is the **sole
automatic writer**. LiteLLM proxies are read-only consumers. Refresh tokens are
**single-use**. After a token-endpoint `invalid_grant` or `refresh_token_reused`
response, the sidecar must not POST the same spent refresh token again. Later
cycles skip the helper until Hermes re-login atomically replaces the credential
(mtime/size/`obtained_at` identity changes). Never run Hermes CLI auto-refresh
against the same Thoth file while the sidecar owns refresh. Hermes CLI is
break-glass re-login only:

```text
hermes auth add nous
```

Run that command on Thoth only. Never copy the WSL Hermes file over the Thoth
file. The 2026-08-21 WSL-to-Thoth scoped bootstrap import is not refresh
acceptance.

Dev compose source (not a live apply):

- `litellm-dev` bind-mounts `/home/zepfu/.hermes` read-only and sets
  `LITELLM_NOUS_OAUTH_AUTH_FILE`.
- `provider-status-observations` bind-mounts the same directory writable and
  enables `AAWM_NOUS_OAUTH_REFRESH_ENABLED=1` with interval `300`, buffer `300`,
  force `0`, timeout `30`, uid/gid `1000`, and mode `0o600`.
- Directory mounts, not file mounts, so atomic `os.replace` is visible without
  a proxy restart.

Do not add Hermes to `docker-compose.wsl-grok-oidc.yml`. That unit is xAI/Grok
only.

## Historical credential records

Older deployment notes may mention Antigravity credential files or refresh
helpers. Those references are retained only to interpret historical records;
they do not describe a current LiteLLM route, package, credential, or
maintenance contract.

## No container restart required

Credential refresh is **file-based hot reload**:

- Writers replace the auth JSON (or token file) in place under lock.
- LiteLLM mounts the host credential directories **read-only** and re-reads them
  when selecting a candidate or building provider headers.
- Successful sidecar or manual refresh does **not** require restarting the
  LiteLLM proxy container, the provider-status sidecar, or the host CLI for the
  new token to become visible to subsequent requests.

Restart only when changing compose mounts, env path overrides, or process-level
configuration that is not re-read from disk. Token rotation alone is not a
restart event.

## Operator checklist

1. Keep defaults or env overrides on portable `~` / expanded host paths; avoid
   committing operator-specific absolute homes.
2. Confirm auth files are regular files (`ls -l`; no `l` symlink bit on the
   final path).
3. Confirm mode is private (`0600`) after refresh; set uid/gid/mode env overrides
   if a prior container UID owns the file.
4. Run the family refresh (sidecar cycle or manual script) and inspect the
   summary: `refreshed` / `skipped` / redacted `error_message` only.
5. Verify LiteLLM continues serving without restart once the file is updated.
6. For `--once`, require exit `0` for enabled Grok OIDC, every enabled Codex
   record, managed xAI OAuth refresh, and Nous Portal OAuth refresh. Optional
   telemetry degradation is reported separately and does not mask required
   refresh failures.

## Implementation map

The shared Codex OAuth reader rejects final symlinks, nonregular files
(including FIFOs without blocking), modes other than `0600`, oversized
payloads, and changes during a descriptor-backed read. Managed snapshots also
validate identity coherence and the configured account pin. Legacy file-only
health and refresh use the same file and parsing policy without an inventory
pin. The path-only legacy writer repairs metadata under its lock before
reading and can correct group/world-readable regular files to `0600`.
Inventory-managed refresh validates the strict snapshot before metadata
repair, so unsafe permissions fail that read. Read-only inspection and
managed snapshot loading never repair permissions.

The shared reader reports file and JSON validation failures as
`CodexOAuthCredentialError`. Refresh and passive-health summaries preserve
that typed name in `error_class`, including for missing or malformed files.
Managed identity-pin mismatches use `CodexOAuthIdentityMismatchError`.
Errors caught earlier by path, lock, or refresh checks retain their own types.

Snapshots hide secrets from `repr()` and recursively freeze token and auth
payloads. Refresh works on a mutable copy under the writer lock, validates the
response in memory, and verifies the published generation through the secure
reader. The bounded process cache reuses facts only after checking the opened
descriptor's identity, content metadata, mode, and ownership. Token expiry
does not change the cached facts; each consumer applies its own time policy.

Expiry accepts numeric or ISO timestamps, JWT `exp`, or persisted
issued/obtained/refreshed time plus `expires_in`. Lifetime precedence is
positive `expires_in`, three-segment JWT `exp - iat`, then persisted timestamp
difference. Routing retains its 60-second expiry margin; passive health marks
tokens expired at expiry. Missing expiry remains routable but is reported as
degraded by health and eligible by refresh.

Within one managed Codex request, the proxy reuses that selected snapshot for
account eligibility, selection, and dispatch headers. Request-local recovery
invalidates the pinned snapshot before its bounded locked re-read. Within one
sidecar task cycle, enabled Codex accounts reuse the selected snapshot for
eligibility, passive health, quota polls, and history/account collection.
Locked and post-refresh reads verify the generation before reuse or
replacement. Optional workers retain their originating cycle's snapshot set
until they finish, even when the scheduler starts another cycle. Failed loads
remain pinned for that cycle and are retried in the next cycle.

When OpenAI returns HTTP 401 with `token_expired`, `token_revoked` or
`token_invalidated`, the observing worker excludes that access token even
when its expiry is in the future. The proxy and the sidecar's usage and
reset-credit polls notify the running refresh scheduler through a private
Unix socket named `.codex-<account_hash>.sock` beside the account lock.
The proxy can use a read-only mount of that directory. Only the rejected
access token's SHA-256 fingerprint crosses the socket.

The sidecar compares the fingerprint with the current credential for that
account. A match makes the token due immediately under the normal retry
limits and file lock. A delayed report for a replaced token has no effect.
The proxy waits up to five seconds for the sidecar, then checks the file.
Each request may reload the same account once after dispatch. Account
identity and replay checks still apply. If the sidecar is unavailable,
the observing worker keeps excluding the rejected token, and a later
request can notify the sidecar again. Scheduled checks continue independently.

A direct Responses continuation can also switch accounts when the owner
account's token was already rejected before the generation request, provided
the client carries replay-safe history and the inventory allows account
interchange.

The validated inventory exposes
`codex_oauth_inventory_generation`: a full SHA-256 digest of its canonical
nonsecret configuration, including credential path topology. The proxy,
readiness status, and sidecar inventory events use this same identity. The
digest changes with meaningful inventory configuration and does not change with
credential rotation. A mismatch between two runtime identities is observable in
those outputs and does not route-block requests. Persisted Codex observations
and selected-account request metadata carry the generation. During rolling
deployment, compare the proxy readiness generation with the newest persisted
sidecar observation cycle; while they differ, readiness is degraded but
existing requests continue without an immediate inventory hard-stop. An
orchestrator may use the resulting readiness `503` to drain new traffic from
the worker, but the readiness check does not terminate request handlers or
cancel in-flight routing.

The sidecar also publishes one whole-inventory marker on each generic
observation cadence, independently of refresh eligibility and per-account
health polling. The marker uses the stable persistence identity
`provider=openai`, `auth_family=codex_oauth_inventory`,
`credential_scope=inventory`, and a null `auth_file_hash`; the generation is
metadata, not part of the identity. Its allowlisted metadata contains
`codex_oauth_inventory_generation`, `inventory_state`, `account_count`,
`enabled_account_count`, and `observation_cadence_seconds`. A valid inventory
with every account disabled still publishes its digest with an enabled count of
zero. Invalid or unconfigured inventory publishes no generation and remains
diagnostic; the inventory parser still rejects a literal empty `accounts`
array.

The proxy exposes the local generation in `aawm_alias_config` and reports the
comparison under `codex_oauth_inventory_generation` on `/health/readiness`.
`status=matched` / `health=healthy` means the current marker is fresh, valid,
and has the same generation. `status=mismatch` / `health=degraded` is emitted
only when a fresh valid marker differs from the local generation; that
confirmed mismatch returns HTTP `503`. Marker freshness is derived from the
published `observation_cadence_seconds` with a bounded two-cadence budget,
rather than credential expiry or refresh eligibility. Missing, malformed,
invalid, unconfigured, future-dated, stale, or temporarily unavailable marker
observations stay `status=unknown` and do not stop live routing. The reader
selects the current marker before validating it, so a newer unavailable marker
cannot fall back to an older matching generation. Older rows for retired
credential scopes or auth-file identities are not used as inventory authority.
A readiness `503` can cause an orchestrator to drain new traffic, while request
handlers and in-flight routing continue under their existing lifecycle.

Every Codex refresh, passive-health, and quota event carries
`codex_oauth_inventory_generation`; each aggregate event also carries
`codex_oauth_inventory_generation_status` (`valid`, `missing`, or `invalid`).
The `codex_oauth_inventory_observation` event is the authoritative sidecar
generation evidence and does not assert credential usability. When `--once`
emits `provider_status_sidecar_one_shot_status`, it prefers that marker and
falls back to aggregate generation evidence only when no marker was emitted;
this does not change the existing required-refresh exit policy. The following
fields summarize the selected evidence:

- `codex_oauth_inventory_generation`: the one valid generation, or `null` when
  none or more than one generation is available.
- `codex_oauth_inventory_generation_status`: `not_applicable`, `healthy`,
  `unknown`, or `degraded`.
- `codex_oauth_inventory_generation_reason`: the bounded reason, such as
  `codex_generation_valid`, `codex_generation_missing`, or
  `codex_generation_mismatch`.
- `codex_oauth_inventory_generations`: sorted distinct valid generations.
- `codex_oauth_inventory_generation_observation_count`: aggregate observations
  considered for this one-shot run.

The digest input contains only validated schema, routing, record, path, enable,
priority, weight, model, and expected-hash fields. It never contains account
IDs, access or refresh tokens, or credential-file contents. A null generation
on an unavailable candidate means that inventory identity could not be
validated; it is diagnostic metadata and does not authorize fallback routing.

| Area | Location |
| --- | --- |
| Shared lock | `litellm/secret_managers/credential_file_lock.py` |
| Shared metadata | `litellm/secret_managers/credential_file_metadata.py` |
| Shared atomic write | `litellm/secret_managers/credential_file_write.py` |
| Shared error sanitizer | `litellm/secret_managers/credential_error_sanitizer.py` |
| Codex ordered inventory | `litellm/secret_managers/codex_oauth_inventory.py` |
| Codex refresh | `scripts/codex_oauth_refresh.py` |
| Managed xAI refresh | `scripts/xai_oauth_refresh.py` |
| Grok OIDC refresh | `scripts/grok_oidc_refresh.py` |
| Managed Kimi Code refresh | `scripts/kimi_oauth_refresh.py` |
| Nous Portal OAuth refresh | `scripts/nous_oauth_refresh.py` |
| Sidecar loop | `scripts/run_provider_status_observations_loop.py` |
