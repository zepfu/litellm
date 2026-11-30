# Production Release Runbook

## MS-030/MS-031 release gates

For AAWM Moonshot changes, all managed traffic is OAuth-only through
`kimi_code/*`. Generic upstream `moonshot/*` API-key support is separate,
unchanged LiteLLM library functionality; it is not an AAWM route or fallback.
Release evidence must prove the single sanitized native contract descriptor is
consumed consistently by managed chat, both adapters, the raw gateway, and
usage polling. The descriptor governs the exact endpoint
`https://api.kimi.com/coding/v1`, native client name/version and `User-Agent`
header values, issued/expiry freshness, and its integrity digest.

Managed model allowlisting remains in existing `kimi_code` provider
metadata/config, outside the descriptor. Native request/correlation joins for
usage and chat are also runtime persistence behavior, not descriptor fields.
Caller-spoof rejection, no personal workstation/device/account/session
identity, service-owned `X-Msh-Device-*` values, atomic restart-free
replacement, and fail-closed missing/stale/hostile behavior remain release
requirements.

Run the complete gate on `litellm-dev` (`:4001`) first, including focused
contract, adapter, gateway, usage, log, and persistence checks. Dev evidence
authorizes consideration of promotion only; it does not authorize production
mutation. Production remains untouched until the operator separately approves
promotion, after which the exact proven build is validated again on `:4000`.

## MS-032 ownership boundary

MS-032 is owned by `aawm-infrastructure` as Thoth host maintenance. It is
separate from OAuth refresh and from LiteLLM request serving. Its Thoth
maintenance design must provide a non-root daily timer, an exclusive lock, a
bounded timeout, explicit success/degraded/failed outcomes, rollback, and
atomic publication. It must not mutate credentials and must not imply or
perform a LiteLLM restart. The item is paused and is not a prerequisite for
MS-030/MS-031; LiteLLM must not reimplement or resume it in this repository.

This runbook is the durable release process for moving the AAWM LiteLLM fork,
overlay wheels, model config, and acceptance harness into the production-style
container on `:4000`.

## Runtime Split

Use the target ports consistently:

- `:4001` is `litellm-dev` and is the development / pre-promotion validation
  runtime.
- `:4000` is `aawm-litellm` and is the production-style runtime.

The Anthropic adapter harness target profile must match the selected runtime:

- `--target dev` validates `http://127.0.0.1:4001/anthropic`, Docker container
  `litellm-dev`, and Langfuse trace environment `dev`.
- `--target prod` validates `http://127.0.0.1:4000/anthropic`, Docker container
  `aawm-litellm`, and Langfuse trace environment `prod`.

Do not validate prod with ad hoc URL overrides unless the override is part of a
one-off incident investigation. Normal release validation should use the named
target profile so port, container, and Langfuse environment checks stay tied
together.

## `litellm-dev` Direct-Rebuild Gate

On Thoth, alpha loads the persistent repository root at `:4011`. Dev serves
an image on `:4001`. For an alpha-to-dev release, record the selected clean
root commit and build its tracked files. The dev proxy config, prompt data,
shared OpenAI alias override and credential mounts come from persistent paths.
Dev uses its own database connection settings, Redis namespace and trace label.

Run the following in Bash from the root checkout. Use the same Compose inputs
for the candidate and cutover. The root `.env` supplies provider and Langfuse
keys, the infrastructure file supplies the Codex identity pins, and `.env.zai`
supplies the current Z.AI key. Later files take precedence. Shell exports
override file values. Use a shell clear of stale provider overrides.

```bash
set -euo pipefail
cd /home/zepfu/projects/litellm
test -z "$(git status --porcelain)"
rev=$(git rev-parse HEAD)
export LITELLM_DEV_IMAGE="litellm-litellm-dev:${rev:0:12}"
dc=(docker compose -p litellm --env-file .env
    --env-file /home/zepfu/projects/aawm-infrastructure/.env.thoth-litellm
    --env-file .env.zai -f docker-compose.dev.yml)
"${dc[@]}" config --quiet
(
  context=$(mktemp -d)
  trap 'rm -rf -- "$context"' EXIT
  git archive "$rev" | tar -x -C "$context"
  docker build -f "$context/Dockerfile.dev" \
    --label "org.opencontainers.image.revision=$rev" \
    -t "$LITELLM_DEV_IMAGE" "$context"
)
```

Record the old dev image ID, Compose revision and env-file paths for rollback.
Confirm each bind source exists with its expected type. Compare the provider
inputs with alpha and the previous dev container using presence or in-memory
equality only. Keep raw Compose renders, environment dumps and tokens out of
logs and release artifacts.

- Check the OpenRouter, direct OpenAI, NVIDIA, Cohere and Z.AI key mappings.
  Check both OpenRouter names. Keep Langfuse keys paired with the internal
  Langfuse host and the dev trace environment.
- Check the two pinned Codex account records and their enablement. Check
  Alibaba Token Plan (Qwen settings), Kimi (OAuth file and native descriptor),
  Nous (Hermes), Cursor, xAI OAuth, Grok CLI and Muse through their read-only
  mounts. The OpenCode auth file has independent Zen and Go entries.
- Record each missing input by provider and check whether the source runtime
  can load it. Restore any missing enrolled credential from its owner before
  cutover. Anthropic credentials come from the native caller. Direct Gemini
  uses a Gemini or Google key when enrolled.

Start a disposable copy on an unused loopback port. Isolate candidate routing
state and spool replay. The existing dev networks provide its dependencies.

```bash
candidate="litellm-dev-candidate-${rev:0:12}"
"${dc[@]}" run -d --no-deps --pull never --name "$candidate" \
  -p 127.0.0.1:14001:4001 \
  -e "AAWM_ALIAS_ROUTING_STATE_NAMESPACE=$candidate" \
  -e AAWM_SESSION_HISTORY_SPOOL_DIR=/tmp/dev-release-spool litellm-dev
test "$(docker inspect -f '{{.Image}}' "$candidate")" = \
  "$(docker image inspect -f '{{.Id}}' "$LITELLM_DEV_IMAGE")"
docker exec -e AAWM_SESSION_HISTORY_SPOOL_DIR=/tmp/credential-check \
  "$candidate" python /app/scripts/check_dev_release_credentials.py
```

Wait for `/health/readiness`. Read `/openai_passthrough/v1/models` and confirm
the initialized local alias catalog contains the selected alias. Send a short
`POST /openai_passthrough/v1/responses` to a non-Anthropic single-candidate alias,
such as `provider-kimi_code`. Verify a completed response with text and the
resolved native model. Scan
candidate logs for tracebacks, `NameError` and HTTP 500s. Check that the root
still names the reviewed revision and compare packaged application files
against it before cutover.

Retain the previous image under a local rollback tag. If live acceptance
fails, select that tag with the prior Compose configuration and env-file list,
recreate only dev, and verify its listeners. For cutover, prepare the dev VIP
as described below, then run the following command.

```bash
"${dc[@]}" up -d --no-deps --no-build --pull never litellm-dev
```

Verify image identity, credential inputs, the alias canary and startup logs on
live dev. Check liveliness and readiness at both `127.0.0.1:4001` and
`100.109.19.233:4001`. Activate the dev transport and verify its status.
After acceptance, tag the verified image as `litellm-litellm-dev:latest` for
ordinary Compose invocations, then remove the candidate and rollback tag.

## D1-622 `litellm-dev` Transport Binding

Use this sequence for the D1-622 service transport: install once, apply before every
`litellm-dev` direct rebuild, verify status, then rollback if needed.

- Install:
  - Keep existing `127.0.0.1:4001` bind.
  - Add explicit `100.109.19.233:4001:4001` in `docker-compose.dev.yml`.
  - Install `scripts/litellm-dev-transport.sh` and `scripts/litellm-dev-transport.service`.
  - Persisted install sequence (dev-only):
    - `sudo chmod +x /home/zepfu/projects/litellm/scripts/litellm-dev-transport.sh`
    - `sudo install -m 0644 /home/zepfu/projects/litellm/scripts/litellm-dev-transport.service /etc/systemd/system/litellm-dev-transport.service`
    - `sudo systemctl daemon-reload`
    - `sudo systemctl enable litellm-dev-transport.service`
    - `sudo systemctl start litellm-dev-transport.service`
    - `sudo /home/zepfu/projects/litellm/scripts/litellm-dev-transport.sh status`
  - Keep this strictly dev-scoped: no production service dependency or wrapper changes.
- Apply:
  1. `sudo /home/zepfu/projects/litellm/scripts/litellm-dev-transport.sh prepare`
  2. Recreate/restart dev proxy as part of the direct rebuild sequence.
  3. `sudo /home/zepfu/projects/litellm/scripts/litellm-dev-transport.sh activate`
- Status:
  - `sudo /home/zepfu/projects/litellm/scripts/litellm-dev-transport.sh status`
- Rollback:
  1. `sudo /home/zepfu/projects/litellm/scripts/litellm-dev-transport.sh rollback`
     (restores `svc:litellm-dev` as `tcp:4001 -> tcp://127.0.0.1:4001`)
     `svc:litellm-dev` and the `100.109.19.233` dummy VIP/NFT guard are intentionally retained so future `litellm-dev` recreates can still bind.
  2. Confirm VIP/NFT and service mapping state with `sudo /home/zepfu/projects/litellm/scripts/litellm-dev-transport.sh status`.

When a direct rebuild is needed, run `prepare` before the compose rebuild/recreate step
(to re-establish the dummy VIP and nft table if needed), then run `activate` only after the
VIP listener is actually accepting on `100.109.19.233:4001`.

## Anthropic Model Routing TOS Boundary

Release validation must determine Anthropic model traffic from the selected
upstream provider/model, not merely from an Anthropic-shaped request path.
Claude Code adapter cases may intentionally select non-Anthropic models, but
any selected Anthropic/Claude model must use an Anthropic-native route and
Anthropic-native provider credential.

Never use Codex/ChatGPT OAuth, `chatgpt.com/backend-api/codex/responses`, an
OpenAI/Codex adapter, or another provider's transport for an Anthropic/Claude
model. This applies to configured aliases, fallback and retry candidates,
cooldown recovery, focused probes, smoke tests, acceptance-harness cases, and
ad hoc release diagnostics.

If an Anthropic-native route or credential is unavailable, the affected check
must fail closed with an explicit error. Do not add or execute a cross-provider
Anthropic-model fallback to make a release gate pass. Treat such routing as a
potential terms-of-service violation.

## Preconditions

Before cutting or promoting a release:

- Confirm the LiteLLM working tree only contains intentional release changes.
  Do not stage unrelated local edits.
- Confirm `develop`, `main`, and the remote branches are intentionally
  converged before tagging. The image publisher requires fork image tags to
  point at current `main`.
- Confirm `litellm-dev` on `:4001` is healthy.
- Confirm `aawm-litellm` on `:4000` is the prod target being promoted.
- Confirm `.env` / production env files contain the provider credentials needed
  for the lanes being validated.
- Confirm prod error-log mirroring is enabled with a writable mount for this
  repo's `.analysis` directory and
  `LITELLM_AAWM_ERROR_LOG_ENABLED=1`,
  `LITELLM_AAWM_ERROR_LOG_ENV=prod`, and
  `LITELLM_AAWM_ERROR_LOG_DIR=/app/.analysis`.
- Confirm the session-history outage spool has a writable host bind mount at
  the path named by `AAWM_SESSION_HISTORY_SPOOL_DIR`, normally
  `/mnt/e/litellm/session_history`. Do not leave this as an unmounted
  in-container directory, because spooled retry datasets must survive container
  recreation.
- Confirm the complete canonical directory
  `litellm/proxy/aawm_alias_config/` is included in the production runtime and
  mounted read-only. Startup must discover and activate its complete immutable
  alias snapshot before readiness; invalid, duplicate, or partial config must
  fail readiness closed. Release validation must confirm the mounted inventory,
  active aliases and config hash, restart activation, and that no alias YAML
  files are present outside the mounted canonical directory.
- Confirm `PATCHES.md`, `TODO.md`, `WHEEL.md`, `TEST_HARNESS.md`, and the local
  `.analysis/completed*.md` ledger reflect the current release state when
  behavior changes. The completion ledger is intentionally not committed.

## Pre-Promotion Validation On Dev

Validate the change on `:4001` before touching prod.

1. Run focused dev cases for the changed area.

   ```bash
   ./.venv/bin/python -m dotenv run -- \
     ./.venv/bin/python scripts/local-ci/run_anthropic_adapter_acceptance.py \
       --target dev \
       --cases claude_adapter_gpt54 \
       --write-artifact /tmp/litellm-dev-focused.json
   ```

2. Run the default dev adapter harness after focused cases pass.

   ```bash
   ./.venv/bin/python -m dotenv run -- \
     ./.venv/bin/python scripts/local-ci/run_anthropic_adapter_acceptance.py \
       --target dev \
       --write-artifact /tmp/litellm-dev-harness.json
   ```

3. Inspect overlapping `litellm-dev` logs. Treat these as release blockers:

   ```bash
   docker logs --tail 500 litellm-dev
   ```

   Block on async task exceptions, ASGI exceptions, `KeyError: choices`, stale
   `Content-Length` / `h11` protocol failures, unhandled passthrough 429/5xx
   tracebacks, missing session-history rows, missing runtime/client identity,
   missing cost, missing reasoning attribution, or missing tool activity for
   cases that should emit it.

4. Before a prod cutover, run a production-style preflight against the exact
   image / installed wheel path on `:4001` when packaging, overlay wheels, model
   config, or callback behavior changed. This is the hardening step that catches
   dev-source versus prod-wheel drift before `:4000` is touched.

## Build And Publish The Fork Image

The base fork image answers: "which LiteLLM fork release are we running?"

1. Bump the fork version in `pyproject.toml` when core fork behavior changed.
2. Confirm `PATCHES.md` records the current patch number and release behavior.
3. Commit the release changes to `main`; keep `develop` converged.
4. Create an annotated fork image tag from current `main`.

   ```bash
   git tag -a v<upstream>-aawm.<n> -m "Release v<upstream>-aawm.<n>"
   git push origin main
   git push origin v<upstream>-aawm.<n>
   ```

5. Verify `.github/workflows/aawm-publish.yml` succeeds. It publishes
   `ghcr.io/zepfu/litellm:<upstream>-aawm.<n>` and updates `latest`.
6. If an artifact autobump moves `main` after the tag, cut a new image tag from
   the new `main` head. Do not force-move an already-published release tag.

## Overlay Artifacts

The overlay artifacts answer: "which AAWM non-core behavior set are we layering
on top?"

Main pushes auto-bump independently shipped artifacts when their inputs change:

- callback wheel: `cb-v*`
- control-plane wheel: `cp-v*`
- harness archive: `h-v*`
- model config archive: `cfg-v*`

Before rebuilding infrastructure, verify the GitHub Releases and assets exist.
Remote tags alone are not enough: the infrastructure Dockerfile selects the
latest non-draft GitHub Release assets, not the latest git tags. If an autobump
workflow creates tags but the release workflows do not publish assets, the
Docker build will silently keep resolving the previous released overlay.

```bash
gh release view cb-v<version> --repo zepfu/litellm
gh release view cp-v<version> --repo zepfu/litellm
gh release view cfg-v<version> --repo zepfu/litellm
gh release view h-v<version> --repo zepfu/litellm
```

If a tag exists but the release is missing, publish or rerun the artifact
release before building prod. After publishing a missing overlay asset, rebuild
with cache busting so Docker re-resolves the release API instead of reusing a
layer that installed stale artifacts.

GitHub-created artifact tags may not trigger the tag-based release workflows
because GitHub suppresses recursive workflow triggers from the workflow token.
If the autobump job creates `cb-v*`, `cp-v*`, `cfg-v*`, or `h-v*` tags but the
matching GitHub Releases are missing, build and upload the missing assets before
the infrastructure rebuild. Callback agent identity is single-source: edit only
modules under `litellm/integrations/aawm_agent_identity/`; hatch force-includes
that package into the wheel built from `.wheel-build/` (checkout
`agent_identity.py` is a thin loader).
Guard with
`./.venv/bin/python scripts/sync_aawm_agent_identity_to_wheel.py --check`
before publishing. Example recovery flow:

```bash
./.venv/bin/python -m build --wheel --outdir /tmp/aawm-cb-dist .wheel-build
./.venv/bin/python -m build --wheel --outdir /tmp/aawm-cp-dist .control-plane-wheel-build
./.venv/bin/python scripts/build_model_config_bundle.py --outdir /tmp/aawm-cfg-dist
./.venv/bin/python scripts/local-ci/build_harness_bundle.py --outdir /tmp/aawm-h-dist

gh release create cb-v<version> --repo zepfu/litellm \
  --title "aawm-litellm-callbacks v<version>" \
  --notes "AAWM LiteLLM callback wheel."
gh release upload cb-v<version> path/to/aawm_litellm_callbacks-<version>-py3-none-any.whl \
  --repo zepfu/litellm

gh release create cp-v<version> --repo zepfu/litellm \
  --title "aawm-litellm-control-plane v<version>" \
  --notes "AAWM LiteLLM Claude control-plane wheel."
gh release upload cp-v<version> path/to/aawm_litellm_control_plane-<version>-py3-none-any.whl \
  --repo zepfu/litellm

gh release create cfg-v<version> --repo zepfu/litellm \
  --title "litellm model config v<version>" \
  --notes "Standalone LiteLLM model pricing/capability config archive."
gh release upload cfg-v<version> path/to/litellm-model-config-<version>.tar.gz \
  --repo zepfu/litellm

gh release create h-v<version> --repo zepfu/litellm \
  --title "litellm local acceptance harness v<version>" \
  --notes "LiteLLM local acceptance harness archive."
gh release upload h-v<version> path/to/litellm-local-ci-harness-<version>.tar.gz \
  --repo zepfu/litellm
```

If the local `gh` package cannot upload assets from `/tmp`, copy the built
artifacts into a temporary workspace directory and upload from there. After
manual publication, verify the release assets again and move the matching
`*-latest` tag only when it is part of the intended release-line behavior.

Normal infrastructure rebuilds should pin the base fork image but float the
latest versioned callback, control-plane, harness, and model-config artifacts.
Pin overlay artifact versions only for incident response, rollback testing, or
when reproducing a historical build exactly.

## Promote Infrastructure

### D1-508 Production Alias-routing Redis Readiness

Before any production release that relies on durable alias-routing state:

- Configure a dedicated, reachable production alias-routing Redis endpoint
  using a DNS service name (for example `aawm-alias-routing-redis`) rather than
  hardcoded Docker bridge IPs.
- Set production state namespace explicitly to `aawm-routing-prod-v1` via
  `AAWM_ALIAS_ROUTING_STATE_NAMESPACE`.
- Keep the production namespace and routing network isolated from dev
  (`aawm-routing-dev-v1`); do not reuse the dev service or namespace.
- Point production to Redis with persistent storage and health/readiness
  dependencies so `aawm-litellm` starts alias-routing reads/writes only after
  Redis is reachable.
- Treat `AAWM_ALIAS_ROUTING_REDIS_*` settings as routing-state controls only.
  They do not enable response caching.
- Add post-release probes before production acceptance:
  - Confirm `:4000` readiness/health telemetry reports routing
    `state_source=durable_cache` and namespace `aawm-routing-prod-v1`.
  - Probe `aawm:alias-routing:aawm-routing-prod-v1:*` keyspace and check key
    TTLs against expected cooldown windows.
  - Run cross-environment namespace checks: production must not consume keys
    from `aawm-routing-dev-v1`, and dev validation should not consume keys
    from `aawm-routing-prod-v1`.

Promotion happens in `/home/zepfu/projects/aawm-infrastructure`.

1. Update the prod LiteLLM base image pin in the infrastructure files.

   Expected locations:

   - `Dockerfile.litellm`
   - `docker-compose.litellm.yml`

   When a release exposes new proxy-routed models or endpoints, also update the
   production LiteLLM config template in
   `/home/zepfu/projects/aawm-infrastructure/config/litellm-config.yaml.tmpl`.
   The fork image and model-config archive can contain the code and pricing, but
   prod will not expose the model until the compose-rendered config includes a
   `model_list` entry and the required upstream key is available in `.env`.
   The remaining Mahaf TAP embedding/rerank routes use the non-secret
   `AAWM_TAP_MODEL_HOST` environment value, defaulting to
   `mahaf.tailf1878c.ts.net`; their ports and route paths are fixed by the
   config template, with `/v1` on embeddings and no `/v1` suffix on the
   reranker. Other local services may retain their own host-gateway
   configuration. Do not route these TAP entries through a Docker bridge IP
   such as `172.20.0.1`.

   For the Thoth Nomic Code and Qwen3 Embedding routes, connect the backend
   containers to the proxy's existing private Docker network and use their
   stable container DNS names on port 8080. Preserve the loopback-only host
   publications. Network connections survive restart and reboot; reconnect
   after backend recreation. See [local embedding operations](docs/aawm-local-embeddings.md)
   for the exact container names and acceptance checks. Inspect the running
   proxy's actual configuration bind source before changing a template:
   Thoth's `aawm-litellm` currently loads repository-root
   `litellm-dev-config.yaml` at `/app/litellm-config.yaml`.

   SPECTER2 and both MedCPT encoders also run on Thoth, using private Docker
   DNS on container port 80. Their three model entries must retain those
   explicit endpoints rather than inheriting the Mahaf host setting. The local
   Qwen container remains stopped while TAP uses its OpenRouter route.

   Prod error-log mirroring also requires a writable mount from this repo's
   `.analysis` directory to the container path named by
   `LITELLM_AAWM_ERROR_LOG_DIR`, normally `/app/.analysis`.

2. Build the prod image.

   ```bash
   docker compose -f docker-compose.litellm.yml build --pull --no-cache litellm
   ```

   Inspect the built image before restarting prod:

   ```bash
   docker run --rm --entrypoint python3 aawm-litellm:latest -c \
     "import importlib.metadata as m; print(m.version('litellm')); print(m.version('aawm-litellm-callbacks')); print(m.version('aawm-litellm-control-plane'))"
   ```

   Direct OpenAI passthrough routes require `OPENAI_API_KEY` in the container
   environment. In AAWM infra, map it from `AAWM_OPENAI_API_KEY`; having only
   `AAWM_OPENAI_API_KEY` is not enough for `/openai_passthrough/*`.

   Native Grok OIDC routes require the same credential ownership split used in
   dev: the `aawm-litellm` container must read `/root/.grok/auth.json` or the
   configured `LITELLM_XAI_GROK_AUTH_FILE` from a read-only `.grok` mount, and
   the health/provider-status sidecar must be the scheduled writer for the host
   Grok CLI auth file. Do not configure prod LiteLLM to refresh, seed, copy, or
   write the Grok CLI credential directly. Keep managed `oa_xai/*`
   `LITELLM_XAI_OAUTH_AUTH_FILE` on LiteLLM-owned writable storage.
   The provider-status sidecar must also enable the ten-minute (600-second)
   Grok billing poll (`AAWM_GROK_BILLING_POLL_ENABLED=1` and
   `AAWM_GROK_BILLING_POLL_INTERVAL_SECONDS=600`) with the Grok CLI billing
   headers and the writable `.grok` mount. After sidecar recreation, verify the
   logs emit a `grok_billing_poll` event with `status_code=200` and
   `persisted=true`; the LiteLLM serving container does not emit this scheduled
   billing snapshot. The same provider-status sidecar must enable ten-minute
   (600-second) native Kimi usage polling with
   `AAWM_KIMI_USAGE_POLL_ENABLED=1`,
   `AAWM_KIMI_USAGE_POLL_INTERVAL_SECONDS=600`, and the existing writable
   Kimi credential mount used for OAuth maintenance. Do not copy or
   reauthorize the credential. After sidecar recreation, verify a sanitized
   `kimi_usage_poll` event reports `status_code=200`, `persisted=true`, and a
   positive `observation_count`.

   When model-config behavior changed, verify the built image has the expected
   metadata before restarting prod. For example:

   ```bash
   docker run --rm --entrypoint python3 aawm-litellm:latest -c \
     "import json,pathlib; p=pathlib.Path('/usr/lib/python3.13/site-packages/litellm/model_prices_and_context_window_backup.json'); d=json.loads(p.read_text()); keys=['openrouter/qwen/qwen3-embedding-8b','openrouter/cohere/rerank-4-pro','openrouter/google/gemini-embedding-2-preview','nvidia_nim/nvidia/rerank-qa-mistral-4b','nvidia_nim/nvidia/nv-embed-v1','local_embed/ncbi/MedCPT-Article-Encoder','local_embed/ncbi/MedCPT-Query-Encoder','local_embed/allenai/specter2_base','local_embed/nasa-impact/nasa-ibm-st.38m','local_embed/nasa-impact/nasa-smd-ibm-st-v2','local_embed/cambridgeltl/SapBERT-from-PubMedBERT-fulltext','local_embed/nomic-embed-code.Q8_0.gguf','local_rerank/BAAI/bge-reranker-v2-m3']; print({k:d.get(k) for k in keys})"
   ```

3. Start the prod container.

   ```bash
   docker compose -f docker-compose.litellm.yml up -d litellm
   ```

4. Confirm the complete canonical alias-config directory is present in the
   production runtime as a read-only mount, and that no alias YAML files are
   mounted elsewhere. Confirm startup activated the complete immutable
   snapshot by checking the active aliases and config hash, then restart the
   container and confirm the same inventory and snapshot activate before
   readiness. Invalid, duplicate, or partial config must leave readiness
   failed closed.

5. Confirm readiness and version on `:4000`.

   ```bash
   curl -sS http://127.0.0.1:4000/health/readiness
   curl -sS http://127.0.0.1:4000/health
   ```

6. Confirm the rendered runtime config includes any newly exposed models.

   ```bash
   docker exec aawm-litellm sh -lc \
     "grep -En 'openrouter/qwen/qwen3-embedding-8b|openrouter/cohere/rerank-4-pro|openrouter/google/gemini-embedding-2-preview|nvidia_nim/nvidia/rerank-qa-mistral-4b|nvidia_nim/nvidia/nv-embed-v1|local_embed/nomic-embed-code|local_embed/qwen3-embedding-8b|local_rerank/BAAI/bge-reranker-v2-m3' /app/litellm-config.yaml"
   ```

   For local TAP route promotions, also verify the rendered config includes the
   eight aliases and the configured `AAWM_TAP_MODEL_HOST` value. For local LLM
   route promotions, verify the rendered config includes the
   chat-only route and host-gateway API base:

   ```bash
   docker exec aawm-litellm sh -lc \
     "grep -En 'qwen3-heretic-gguf|qwen3-4b-heretic-q8|host.docker.internal:8093' /etc/litellm/config.yaml"
   ```

7. Inspect startup logs.

   ```bash
   docker logs --tail 500 aawm-litellm
   ```

8. Verify the Grok OIDC credential ownership split after prod restart.

   ```bash
   docker inspect aawm-litellm --format '{{json .Mounts}} {{json .Config.Env}}'
   ```

   The prod LiteLLM container must show a read-only `.grok` mount, must point
   `LITELLM_XAI_GROK_AUTH_FILE` at the mounted Grok CLI `auth.json`, and must
   not set legacy seed/copy variables such as `LITELLM_XAI_GROK_SEED_AUTH_FILE`
   or `LITELLM_XAI_GROK_AUTH_LOCK_FILE`. Verify the health/provider-status
   sidecar has the writable `.grok` mount plus `AAWM_GROK_OIDC_REFRESH_*`
   environment variables before running Grok Composer or Grok Build validation.

Do not use `:latest` as the prod base image pin. Production infrastructure
should pin an exact fork image such as `ghcr.io/zepfu/litellm:<upstream>-aawm.<n>`
or the current promoted prod line recorded in the local completion ledger. Do
not hard-code the promoted version in this runbook; use it as process
documentation and keep exact image, overlay, container, and artifact versions
in release evidence.
When artifact autobumps advance `main` after a candidate tag is cut, preserve
the stale tag and cut a new tag from the current `main` head. Do not force-move
published release tags.

## Prod Validation

Run focused prod checks first when a changed provider lane needs explicit
coverage.

```bash
./.venv/bin/python -m dotenv run -- \
  ./.venv/bin/python scripts/local-ci/run_anthropic_adapter_acceptance.py \
    --target prod \
    --cases claude_adapter_peeromega_fanout \
    --write-artifact /tmp/litellm-prod-focused.json
```

Do not run the default Anthropic adapter harness
(`run_anthropic_adapter_acceptance.py --target prod`) as part of routine
prod validation. Use one of the following instead based on the changed lane:

- For Anthropic-adjacent changes, run scoped adapter cases via `--cases` that
  specifically target the modified code path(s).
- For lanes not covered by the adapter suite, run small direct smokes that validate
  the changed path.

Acceptance requires:

- zero failures for all executed focused cases/smokes
- zero warnings unless a documented warning-only case was
  intentionally selected
- Langfuse traces under `environment=prod`
- session tags tied to the initiating parent session
- `public.session_history` rows with provider, model, cost, runtime identity,
  client identity, reasoning attribution, and provider-cache telemetry
- for prompt/CLI-overhead changes, populated `public.session_history`
  prompt-overhead columns plus a non-empty harness
  `summary.prompt_overhead_cost_share` report
- `public.session_history_tool_activity` rows for cases that invoke tools or
  dispatch child agents
- no overlapping prod log blockers

Always inspect overlapping prod logs after the harness:

```bash
docker logs --tail 1000 aawm-litellm
```

For provider lanes that are not covered by the default adapter suite, run a
small direct smoke before calling the cutover complete. For OpenRouter-hosted
embedding/rerank, verify both the proxy response and `public.session_history`
rows:

```bash
LITELLM_API_KEY="${LITELLM_API_KEY:-prod-openrouter-smoke}" \
./.venv/bin/python -c 'import json, os, time, urllib.request
base="http://127.0.0.1:4000"
session=f"prod-or-embed-rerank-{int(time.time())}"
api_key=os.environ["LITELLM_API_KEY"]
headers={"Authorization":f"Bearer {api_key}","Content-Type":"application/json","x-litellm-session-id":session,"x-aawm-tenant-id":"tenant-openrouter-prod-validation","x-litellm-end-user-id":"user-openrouter-prod-validation","x-litellm-agent-id":"prod-cutover-smoke","langfuse_trace_user_id":"user-openrouter-prod-validation"}
def post(path,payload):
    req=urllib.request.Request(base+path,data=json.dumps(payload).encode(),headers=headers,method="POST")
    with urllib.request.urlopen(req,timeout=90) as r:
        return json.loads(r.read().decode())
emb=post("/v1/embeddings",{"model":"openrouter/qwen/qwen3-embedding-8b","input":"AAWM prod cutover OpenRouter embedding smoke.","provider":{"order":["DeepInfra"],"allow_fallbacks":False}})
rerank=post("/rerank",{"model":"openrouter/cohere/rerank-4-pro","query":"Which document mentions AAWM prod cutover?","documents":["AAWM prod cutover validates OpenRouter rerank.","Unrelated document about weather."],"top_n":2,"return_documents":True})
print(json.dumps({"session":session,"embedding_dims":len(emb["data"][0]["embedding"]),"embedding_usage":emb.get("usage"),"rerank_results":len(rerank.get("results",[])),"rerank_meta":rerank.get("meta")},sort_keys=True))'
```

Then query `session_history` using the schema that exists in prod. Some
provider-specific values, such as OpenRouter rerank `usage_search_units`, may be
stored in `metadata` instead of dedicated columns:

```bash
docker exec aawm-postgres18 psql -U aawm -d aawm_tristore -Atqc \
  "select provider, model, call_type, tenant_id, input_tokens, output_tokens, total_tokens, response_cost_usd, litellm_environment, litellm_version, metadata from public.session_history where session_id = '<session-id>' order by start_time;"
```

For local embedding/rerank promotion, also smoke one local embedding and one
local rerank route through the proxy. This validates container access to the
host-local services plus `session_history` provider/cost attribution:

```bash
LITELLM_API_KEY="${LITELLM_API_KEY:-prod-local-embed-rerank-smoke}" \
./.venv/bin/python -c 'import json, os, time, urllib.request
base="http://127.0.0.1:4000"
session=f"prod-local-embed-rerank-{int(time.time())}"
api_key=os.environ["LITELLM_API_KEY"]
headers={"Authorization":f"Bearer {api_key}","Content-Type":"application/json","x-litellm-session-id":session,"x-aawm-tenant-id":"tenant-local-prod-validation","x-litellm-end-user-id":"user-local-prod-validation","x-litellm-agent-id":"prod-cutover-local-smoke","langfuse_trace_user_id":"user-local-prod-validation"}
def post(path,payload):
    req=urllib.request.Request(base+path,data=json.dumps(payload).encode(),headers=headers,method="POST")
    with urllib.request.urlopen(req,timeout=90) as r:
        return json.loads(r.read().decode())
emb=post("/v1/embeddings",{"model":"nomic-embed-code","input":"def add(a, b): return a + b"})
rerank=post("/rerank",{"model":"tei-reranker","query":"Which document mentions local proxy routing?","documents":["Call the local service port directly.","Call AAWM LiteLLM and let it route local services."],"top_n":2,"return_documents":True})
print(json.dumps({"session":session,"embedding_dims":len(emb["data"][0]["embedding"]),"embedding_usage":emb.get("usage"),"rerank_results":len(rerank.get("results",[])),"rerank_meta":rerank.get("meta")},sort_keys=True))'
```

For local LLM promotion, smoke the local chat route through the proxy. This
validates container access to the host-local llama.cpp service plus
`session_history` attribution for the LiteLLM-facing model alias:

```bash
LITELLM_API_KEY="${LITELLM_API_KEY:-prod-local-llm-smoke}" \
./.venv/bin/python -c 'import json, os, time, urllib.request
base="http://127.0.0.1:4000"
session=f"prod-local-llm-{int(time.time())}"
api_key=os.environ["LITELLM_API_KEY"]
headers={"Authorization":f"Bearer {api_key}","Content-Type":"application/json","x-litellm-session-id":session,"x-aawm-tenant-id":"tenant-local-prod-validation","x-litellm-end-user-id":"user-local-prod-validation","x-litellm-agent-id":"prod-cutover-local-llm-smoke","langfuse_trace_user_id":"user-local-prod-validation"}
req=urllib.request.Request(base+"/v1/chat/completions",data=json.dumps({"model":"qwen3-heretic-gguf","messages":[{"role":"user","content":"Reply with OK only."}],"max_tokens":4,"temperature":0}).encode(),headers=headers,method="POST")
with urllib.request.urlopen(req,timeout=90) as r:
    response=json.loads(r.read().decode())
print(json.dumps({"session":session,"model":response.get("model"),"content":response["choices"][0]["message"]["content"],"usage":response.get("usage")},sort_keys=True))'
```

For native passthrough changes, run the opt-in native shard in the existing
harness for the retained Claude and Codex CLI paths. Validate protected
Gemini/Vertex provider behavior through the retained provider tests, not this
harness.

```bash
./.venv/bin/python -m dotenv run -- \
  ./.venv/bin/python scripts/local-ci/run_anthropic_adapter_acceptance.py \
    --target prod \
    --cases native_anthropic_passthrough_claude,native_openai_passthrough_chat,native_openai_passthrough_responses,native_openai_passthrough_responses_codex \
    --write-artifact /tmp/litellm-prod-native.json
```

For `/anthropic` effort/cache changes, run the opt-in shards that are
default-excluded to keep the default suite stable:

```bash
./.venv/bin/python -m dotenv run -- \
  ./.venv/bin/python scripts/local-ci/run_anthropic_adapter_acceptance.py \
    --target prod \
    --cases claude_adapter_openai_output_config_effort,claude_adapter_openai_prompt_cache_two_pass \
    --write-artifact /tmp/litellm-prod-effort-cache-openai.json

./.venv/bin/python -m dotenv run -- \
  ./.venv/bin/python scripts/local-ci/run_anthropic_adapter_acceptance.py \
    --target prod \
    --cases claude_adapter_openrouter_output_config_effort_cache,claude_adapter_openrouter_output_config_max_effort,claude_adapter_openrouter_output_config_max_effort_cache,claude_adapter_openrouter_output_config_none_effort,claude_adapter_openrouter_output_config_none_effort_cache,claude_adapter_openrouter_no_effort_cache_control \
    --write-artifact /tmp/litellm-prod-effort-cache-openrouter.json
```

Harness cases should use generated per-run session ids unless a stable session
id is essential to the test. Static session ids can collide with older
`public.session_history` rows and produce false environment mismatches during
prod validation.

### Interpreting Expected Codex 5.3 Pressure

When OpenAI/Codex `gpt-5.3-codex-spark` is under account-level pressure, the
prod default harness can fail Codex-dependent cases such as
`claude_adapter_codex_tool_activity`, `claude_adapter_peeromega_fanout`, and
`claude_adapter_spark`. Classify this as upstream quota pressure only when the
command result and prod logs clearly show `usage_limit_reached` with a
`resets_at` timestamp from `https://chatgpt.com/backend-api/codex/responses`.
Convert that epoch to an exact UTC reset time and rerun after the reset.

When a release depends on Codex functionality, the Codex canary itself is an
explicit production gate:

- Run Codex acceptance only through the real ChatGPT Codex OAuth/OIDC route to
  `chatgpt.com/backend-api/codex/responses` via the normal
  `native_openai_passthrough_responses_codex` lane in the existing native
  passthrough harness.
- Do not use OpenAI API-key-backed egress as a Codex test or fallback for
  Codex acceptance. API-key OpenAI traffic, if separately enabled for other
  lanes, is treated as a distinct route and cannot satisfy Codex acceptance
  criteria.
- If the OIDC/OAuth route is not available (missing tokens, missing managed auth
  mount, refresh failure, or provider-status health signal), the Codex gate must
  fail closed or be explicitly marked blocked. Do not substitute an
  OpenAI API-key probe to move the release forward.
- Acceptance evidence for Codex must identify the OAuth/OIDC Codex route
  explicitly (for example, endpoint host/path and auth mode) and must not
  include secrets. Keep evidence redacted to identifiers such as trace id,
  session id, case list, and non-sensitive log fields.

Do not silently ignore other harness failures. Non-Codex cases should still
pass, warning-only canaries should remain warning-only, and the post-harness log
scan should not contain unrelated ASGI/task/`Content-Length`/`h11`/database
pressure blockers. The expected Codex quota path commonly appears in logs as:

```text
pass_through_endpoint(): Exception occured - 429: ... "type":"usage_limit_reached" ... "resets_at":<epoch>
```

If a release changes model pricing, run any `public.session_history` cost
repair from the repo backfill script so it uses the same bundled/promoted model
cost map as the container. The repair script defaults
`LITELLM_LOCAL_MODEL_COST_MAP=True`; only override that when intentionally
testing against a different cost-map source.

If a release changes `public.session_history` schema or derived telemetry
columns, run the matching backfill after the prod restart against the exact
target database and record the database name in evidence. For latency and
response-gap fields:

```bash
./.venv/bin/python scripts/backfill_session_history_latency.py \
  --apply \
  --expected-database aawm_tristore
```

For response-gap validation, query recent multi-row sessions and confirm
non-overlapping rows store
`current COALESCE(start_time, created_at) - previous end_time` in milliseconds;
first rows, missing previous `end_time`, and overlapping/concurrent rows should
remain `NULL`.

## Optional Provider Lanes

These cases remain available but are not part of the default promotion suite
unless explicitly requested:

- OpenRouter GPT-OSS edge models:
  `claude_adapter_gpt_oss_20b`, `claude_adapter_gpt_oss_120b`
- NVIDIA opt-in checks:
  `claude_adapter_nvidia_deepseek_v32`, `claude_adapter_nvidia_glm47`,
  `claude_adapter_nvidia_minimax_m27`

When selected, `claude_adapter_gpt_oss_120b` may soft-fail only for the exact
OpenRouter provider-unavailable signature:

- HTTP `503`
- `provider=OpenInference`
- `raw=no healthy upstream`

Other timeouts, command failures, adapter exceptions, traceback patterns, cost
gaps, and session-history gaps remain hard failures.

## Release Findings

2026-04-28 aawm.37 / `cb-v0.0.12` / `cp-v0.0.6` / `h-v0.0.21` prod cutover notes:

- Callback behavior in prod comes from the overlay wheel, not only the in-repo
  `litellm/integrations` import path. When fixing callback behavior, edit the
  canonical modules under `litellm/integrations/aawm_agent_identity/` (hatch
  force-includes the package into the published callback wheel; do not maintain
  a full second copy under `.wheel-build/`), publish the callback wheel, rebuild
  the infrastructure
  image, and verify installed package versions inside the built/running
  container before relying on prod harness evidence.
- GitHub release workflows require the tagged commit to be reachable from
  `main`. Tags created from `develop` can publish git refs but fail asset
  publication at the "tagged commit is on main" gate; fast-forward `main` first
  or rerun the release workflow after convergence.
- After restart, use `/health/readiness`, container package-version inspection,
  and focused/default harness artifacts as the release gates. Full `/health`
  can include unrelated upstream model health failures and should not be the
  only promotion signal.
- If focused prod validation reports missing child trace names, inspect the
  stale inbound `langfuse_trace_name: claude-code.orchestrator` header overwrite
  path before reworking the `/anthropic` child metadata merge. The proven fix is
  to rewrite stale `claude-code*` Langfuse trace-name headers to the child
  `metadata.trace_name` while preserving unrelated explicit trace names.
- Do not call a release clean when default prod harness fails only in a large
  fanout timeout. Record the exact timed-out case, artifact, stdout/stderr,
  Langfuse trace count, and next isolation plan in `TODO.md`; rerun a focused
  per-child or narrower fanout case before broad retesting.
- OpenRouter free lanes can produce successful Claude CLI exits with empty
  `result`, zero usage, and no tool activity. Keep those warning-only unless the
  harness is deliberately tightened, and do not let those warnings mask a hard
  default-suite failure. If an OpenRouter focused child proof times out before
  any Langfuse trace exists, classify it as provider/model no-response or
  latency until additional transcript capture proves an adapter bug.
- Ling is retired from active fanout and focused prod checks because the old
  OpenRouter free alias now returns `404`. Future OpenRouter fanout gates should
  use a currently available replacement model, record per-child completion
  state, and hard-fail zero-token successful OpenRouter responses.

## Finalization

After prod validation passes:

- Commit and push LiteLLM release/docs/version updates to `main` and `develop`.
- Commit and push the infrastructure image pin update to the infrastructure
  repo's `main` and `develop` branches.
- Update the local `.analysis/completed*.md` ledger with the promoted image
  version, overlay artifact versions, harness artifact path, focused cases,
  default prod harness result, and any warning-only opt-in outcomes.
- Keep unresolved follow-up hardening in `TODO.md`; move completed promotion
  evidence out of `TODO.md` and into the local completion ledger.
- Check durable process docs for stale "current version" wording before closing
  the release. Reusable runbooks should describe how to discover the current
  image, overlay, and harness versions instead of pinning a specific release
  line in prose.

## Rollback

If prod validation fails after promotion:

1. Revert the infrastructure image pin to the last known-good fork image.
2. Rebuild and restart `aawm-litellm`.
3. Confirm readiness on `:4000`.
4. Run a focused smoke case and inspect prod logs.
5. Record the failed image, failing cases, logs, and rollback result in
   `TODO.md` and the local completion ledger.

Do not force-move published release tags for rollback. Cut a new fixed release
or repin infrastructure to a previous known-good image.
