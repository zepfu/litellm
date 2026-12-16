import Tabs from '@theme/Tabs';
import TabItem from '@theme/TabItem';

# Model Management
Add new models + Get model info without restarting proxy.

## In Config.yaml 

```yaml
model_list:
  - model_name: text-davinci-003
    litellm_params: 
      model: "text-completion-openai/text-davinci-003"
    model_info: 
      metadata: "here's additional metadata on the model" # returned via GET /model/info
```

## Get Model Information - `/model/info`

Retrieve detailed information about each model listed in the `/model/info` endpoint, including descriptions from the `config.yaml` file, and additional model info (e.g. max tokens, cost per input token, etc.) pulled from the model_info you set and the [litellm model cost map](https://github.com/BerriAI/litellm/blob/main/model_prices_and_context_window.json). Sensitive details like API keys are excluded for security purposes.


## AAWM OpenAI catalog

The canonical and bundled cost maps include `gpt-6.2-astra`, `gpt-6.2-sol`,
`gpt-6-astra`, `gpt-6-sol`, `gpt-6.1-sol`, `gpt-6.1-terra`, and `gpt-6-luna`
at standard synchronous
OpenAI API list prices. Batch, Flex, Fast, Ultrafast, regional, and
subscription pricing are separate and excluded from this reference valuation.

Per 1M tokens, the entries use input/cache-read/cache-write-30m/
cache-write-12h/output:

- `gpt-6.2-astra`: $8/$0.40/$10/$20/$40
- `gpt-6.2-sol`: $2/$0.10/$2.50/$5/$10
- `gpt-6-astra`: $10/$1/$12.50/$25/$50
- `gpt-6-sol`: $2/$0.20/$2.50/$5/$10
- `gpt-6.1-sol`: $2/$0.10/$2.50/$5/$10
- `gpt-6.1-terra`: $1/$0.05/$1.25/$2.50/$5
- `gpt-6-luna`: $0.10/$0.01/$0.125/$0.25/$0.50

GPT-6.2 Astra and Sol accept up to 922K input tokens and 128K output tokens
in a 1,050K context window. Both support Responses, streaming, image input
and function calling; reasoning effort `none` is rejected.

For prompt input above 272K tokens, the corresponding full-request tariffs
are GPT-6.2 Astra $16/$0.80/$20/$40/$60,
GPT-6.2 Sol $4/$0.20/$5/$10/$15,
GPT-6 Astra $20/$2/$25/$50/$75, GPT-6 Sol $4/$0.40/$5/$10/$15, GPT-6.1 Sol
$4/$0.20/$5/$10/$15, GPT-6.1 Terra $2/$0.10/$2.50/$5/$7.50, and Luna
$0.20/$0.02/$0.25/$0.50/$0.75. The retained `gpt-5.6-terra` entry uses
$2/$0.20/$2.50/$5/$12 at the base tier and
$4/$0.40/$5/$10/$18 above 272K. Cache-write prices use the published
30-minute and 12-hour fields; unpublished cache-write prices remain absent.

Sources: [OpenAI pricing](https://developers.openai.com/api/docs/pricing),
[GPT-6.2 Astra](https://developers.openai.com/api/docs/models/gpt-6.2-astra),
[GPT-6.2 Sol](https://developers.openai.com/api/docs/models/gpt-6.2-sol),
[GPT-6 Astra](https://developers.openai.com/api/docs/models/gpt-6-astra),
[GPT-6 Sol](https://developers.openai.com/api/docs/models/gpt-6-sol),
[GPT-6.1 Sol](https://developers.openai.com/api/docs/models/gpt-6.1-sol),
[GPT-6.1 Terra](https://developers.openai.com/api/docs/models/gpt-6.1-terra),
[GPT-6 Luna](https://developers.openai.com/api/docs/models/gpt-6-luna), and
[GPT-5.6 Terra](https://developers.openai.com/api/docs/models/gpt-5.6-terra).

The user-level Codex model catalog includes GPT-6.1 Sol, Terra, and Luna
alongside the retained GPT-5.6 entries, with `max` available for Sol, Terra,
and Luna.
`ultra` is exposed only for Sol: it is a Codex product intelligence mode that
combines maximum reasoning with proactive subagent delegation, not an API
`reasoning.effort` value sent by LiteLLM.

Config-driven alias routing uses:

- `sota-openai`: `gpt-6.3-astra` (priority 100) with `reasoning_effort: high`
- `sota-xai`: `xai/grok-4.7` via native xAI OIDC (priority 100), then
  `oa_xai/grok-4.7` via managed xAI OAuth (priority 90). Cursor Agent
  `cursor_agent/cursor-grok-4.7-high` stays on `sota-cursor`.
- Managed `sota-xai` has no candidate-level reasoning override: caller
  `reasoning.effort=xhigh` is sent unchanged to `oa_xai/grok-4.7`. Request
  metadata records the requested/native effort as `xhigh` and the
  provider-native field/provider; the route rollup is
  `grok-4.7(sota-xai):xhigh`. The managed candidate is last after native
  xAI OIDC; the two xAI routes remain distinct.
- `sota`: selects the producer-family `sota-*` alias from TUI origin, defaulting to `sota-openai`.
- Grok 4.6 (`xai/grok-4.6`, `oa_xai/grok-4.6`): 500k context; created 1785974400 (2026-08-06T00:00:00Z), owned by xAI, no aliases, source `https://docs.x.ai/developers/models/grok-4.6`, verified 2026-08-12; input $2/M, output $6/M, cached input $0.50/M, image input $2/M image tokens; above 200k whole-request input tokens, input/cache/output are $4/$1/$12 per million; managed-route session history records this as a reference rate with invoice cost unknown
- Grok 4.7 (`xai/grok-4.7`, `oa_xai/grok-4.7`): 500k context;
  created 1790035200 (2026-09-22T00:00:00Z), owned by xAI, no aliases,
  source `https://docs.x.ai/developers/models/grok-4.7`, verified 2026-09-22;
  input $2/M, output $6/M, cached input $0.50/M, image input $2/M image
  tokens. At or above 200k whole-request input tokens, input/cache/output
  are $4/$1/$12 per million. Managed-route session history records this as
  a reference rate with invoice cost unknown. Grok 4.7 always returns
  Responses `reasoning.encrypted_content` even when not requested.
- Cursor Agent Composer 2.5 standard (`cursor_agent/composer-2.5`): CLI slug `composer-2.5`, not Fast and not xAI `grok-composer-2.5-fast`; public list $0.50/$0.20/$2.50 per million input/cache-read/output, reference-only with invoice cost unknown
- Cursor Grok 4.7 (`cursor_agent/cursor-grok-4.7-high`): CLI slug `cursor-grok-4.7-high`, distinct from `oa_xai/grok-4.6` and `xai/grok-4.6`; standard 256K context is $2/$0.50/$6 per million input/cache-read/output, and the documented 500K long-context tier is $4/$1/$12; reference-only with invoice cost unknown, with no cache-write price published and no temporary launch discount baked in
- `sota-alibaba`: `alibaba_token_plan/qwen3.8-max` → `alibaba_token_plan/qwen3.7-max`
- `sota-zai`: `zai_coding_plan/glm-5.4` (priority 110), then
  `zai_coding_plan/glm-5.3` (105) and last-resort
  `alibaba_token_plan/glm-5.3` (priority 100)
- `sota-meta` uses native Muse Code `muse-wonder-1.0-contributor`.
- `provider-openai`: egress-validation order `gpt-6-luna` (priority 100) →
  `gpt-6.1-terra` (priority 90) → `gpt-6.1-sol` (priority 80) → `gpt-6-astra`
  (priority 0), all with `reasoning_effort: low`
- `basic` uses `basic-other` (110), then low-effort `gpt-6-luna` (0).
- `basic-other`: Cohere (170), Nous (160), OpenRouter (150), Z.AI
  `glm-5.3-flash` (140, excluded Monday–Friday `14:00-18:00 UTC+8`), then
  Alibaba `deepseek-v4.1-flash-1214` (130, `22:00-08:00 UTC+8`).
- `work` uses `work-other` (110), then medium-effort `gpt-6.2-sol` (0).
- `work-other`: `sota-zai` (120, excluded Monday–Friday `14:00-18:00 UTC+8`,
  with an `alibaba_token_plan` provider schedule of `23:00-09:00 UTC+8`),
  Alibaba `deepseek-v4.1-flash-1214` (115, max effort, `22:00-08:00 UTC+8`),
  `sota-deepseek` (110, `22:00-08:00 UTC+8`), `sota-moonshot` (90), then
  `sota-xai` (80). GLM leaves stay owned by `sota-zai`. Direct `sota-zai`
  stays always selectable.
- `expert`: `expert-other` (priority 110) → OpenAI/Codex `gpt-6.3-astra`
  (`codex_responses`, priority 0) with authoritative `reasoning_effort: high`
- `expert-other`: during `22:00-08:00 UTC+8`, Alibaba
  `alibaba_token_plan/qwen3.8-max` (100) is admitted before native xAI
  `xai/grok-4.7` (0). The alpha override moves discounted `qwen3.8-max` to
  110 and adds stable `alibaba_token_plan/qwen4-max` (100, max effort) in
  the same window.
- `auto-review` uses `auto-review-other` (100), then low-effort
  `gpt-6-luna` (90).
- `auto-review-other` uses Z.AI `glm-5.3-flash` (110, excluded Monday–Friday
  `14:00-18:00 UTC+8`), then Alibaba `deepseek-v4.1-flash-1214` (100,
  `22:00-08:00 UTC+8`), both at low effort.

Config-driven AAWM aliases and candidates come only from the compiled YAML
snapshot. Missing or failed config fails closed; there is no built-in candidate
table and no startup or no-snapshot fallback. Every configured YAML alias is an
ordinary exact-name route with no public/internal routing distinction.
Each concrete candidate must name a route family allowed for its provider after
inheritance from document, alias, and candidate settings. This check applies to
ordinary aliases, alias references, and TUI targets before a snapshot can be
built or published. A provider without route-family vocabulary, or an
incompatible pairing, is rejected before activation; provider-pinned aliases
retain their stricter closed-candidate rules.

Non-Codex-native `GET /openai_passthrough/v1/models` lists compiled YAML
aliases. That local catalog GET registers the AAWM access-log
replacement so leftover uvicorn `GET /openai_passthrough/v1/models`
lines are suppressed. Usage is `POST /openai_passthrough/v1/responses`. Generic
`/v1/chat/completions` is not an alias ingress. The public name is `sota-zai`.
Non-Codex-native GET also lists served concrete provider ids with
mode/context/cost from the bundled cost map or `aawm_reference_pricing`.
Provenance is explicit and is not invoice cost. Cursor Grok is distinct from
`oa_xai/grok-4.6`. Usage remains `POST /openai_passthrough/v1/responses`.
omp should point at this passthrough (sibling client config; not committed here).

### Codex reasoning effort follows the resolved model

For native OpenAI Codex Responses traffic, LiteLLM reconciles a recognized
reasoning effort after alias or adapter resolution and before provider egress.
The supported order is `none`, `minimal`, `low`, `medium`, `high`, `xhigh`,
then `max`.

The mapping is capability-driven and downward-only. A direct concrete-model
`gpt-5.3-codex-spark` request with `reasoning.effort=max` becomes `xhigh`,
while GPT-5.6 Sol, Terra, and Luna retain `max` because their model entries
advertise `supports_max_reasoning_effort=true`. Alias fallback attempts
recalculate from the original request, so a later candidate with a higher
ceiling can retain the original effort.

### Candidate-level reasoning policy

An alias YAML candidate may optionally set an authoritative reasoning effort:

```yaml
candidates:
  - model: gpt-6-luna
    reasoning_effort: low
```

Accepted values are `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, and
`max`. A configured candidate value replaces reasoning supplied by the caller
or TUI. If `reasoning_effort` is omitted, the candidate preserves the caller's
original intent. Provider/model translation or clamping follows the existing
capability policy and does not bypass provider constraints.

Each failover candidate reevaluates this policy from the original caller
intent, rather than reusing a previous candidate's transformed request.
Request and configuration sources are recorded in audit and route metadata
without including secrets.

LiteLLM does not guess for unknown effort strings, unknown model ceilings, or
providers without an explicit compatible capability contract. Those requests
retain provider-native validation. A deterministic invalid-effort HTTP 400 is
not retried as an alias capacity failure.

Operators can inspect `reasoning_effort_requested`,
`reasoning_effort_native_value`, `reasoning_effort_supported_ceiling`,
`reasoning_effort_resolved_model`, `reasoning_effort_resolved_provider`,
`reasoning_effort_mapping_reason`, and the alias candidate attempt in request
metadata and session history. Downward mappings also carry clamp metadata and
`reasoning-effort-map:<requested>-to-<emitted>` tags.

:::warning Anthropic models require Anthropic-native egress
Determine this boundary from the selected upstream provider/model, not from the
client wire format. Claude Code may send Anthropic-shaped requests to
non-Anthropic alias candidates through supported adapters, but a selected
Anthropic/Claude model must use an Anthropic-native route and provider
credential.

Never route an Anthropic/Claude model through Codex/ChatGPT OAuth,
`chatgpt.com/backend-api/codex/responses`, an OpenAI/Codex adapter, or another
provider's transport. This includes alias fallback, retries, cooldown recovery,
probes, smoke tests, acceptance harnesses, and manual diagnostics. If the
Anthropic-native route is unavailable, fail closed instead of rerouting; treat
cross-provider Anthropic-model egress as a potential terms-of-service
violation.
:::

:::tip Sync Model Data
Keep your model pricing data up to date by [syncing models from GitHub](sync_models_github.md).
:::

<Tabs
  defaultValue="curl"
  values={[
    { label: 'cURL', value: 'curl', },
  ]}>
  <TabItem value="curl">

```bash
curl -X GET "http://0.0.0.0:4000/model/info" \
     -H "accept: application/json" \
```
  </TabItem>
</Tabs>

## Add a New Model

Add a new model to the proxy via the `/model/new` API, to add models without restarting the proxy.


:::info Database required
`/model/new` persists deployments to the LiteLLM proxy database. The proxy must start with `DATABASE_URL` set so Prisma initializes successfully, and `store_model_in_db` must be enabled. Config-file-only or DB-less proxy deployments should not use dynamic model-management writes; use `model_list` in your config instead.
:::

<Tabs>
<TabItem value="API">

```bash
curl -X POST "http://0.0.0.0:4000/model/new" \
    -H "accept: application/json" \
    -H "Content-Type: application/json" \
    -d '{ "model_name": "azure-gpt-turbo", "litellm_params": {"model": "azure/gpt-3.5-turbo", "api_key": "os.environ/AZURE_API_KEY", "api_base": "my-azure-api-base"} }'
```
</TabItem>
<TabItem value="Yaml">

```yaml
model_list:
  - model_name: gpt-3.5-turbo ### RECEIVED MODEL NAME ### `openai.chat.completions.create(model="gpt-3.5-turbo",...)`
    litellm_params: # all params accepted by litellm.completion() - https://github.com/BerriAI/litellm/blob/9b46ec05b02d36d6e4fb5c32321e51e7f56e4a6e/litellm/types/router.py#L297
      model: azure/gpt-turbo-small-eu ### MODEL NAME sent to `litellm.completion()` ###
      api_base: https://my-endpoint-europe-berri-992.openai.azure.com/
      api_key: "os.environ/AZURE_API_KEY_EU" # does os.getenv("AZURE_API_KEY_EU")
      rpm: 6      # [OPTIONAL] Rate limit for this deployment: in requests per minute (rpm)
    model_info: 
      my_custom_key: my_custom_value # additional model metadata
```

</TabItem>
</Tabs>


### Model Parameters Structure

When adding a new model, your JSON payload should conform to the following structure:

- `model_name`: The name of the new model (required).
- `litellm_params`: A dictionary containing parameters specific to the Litellm setup (required).
- `model_info`: An optional dictionary to provide additional information about the model.

Here's an example of how to structure your `ModelParams`:

```json
{
  "model_name": "my_awesome_model",
  "litellm_params": {
    "some_parameter": "some_value",
    "another_parameter": "another_value"
  },
  "model_info": {
    "author": "Your Name",
    "version": "1.0",
    "description": "A brief description of the model."
  }
}
```
---

Keep in mind that as both endpoints are in [BETA], you may need to visit the associated GitHub issues linked in the API descriptions to check for updates or provide feedback:

- Get Model Information: [Issue #933](https://github.com/BerriAI/litellm/issues/933)
- Add a New Model: [Issue #964](https://github.com/BerriAI/litellm/issues/964)

Feedback on the beta endpoints is valuable and helps improve the API for all users.


## Add Additional Model Information 

If you want the ability to add a display name, description, and labels for models, just use `model_info:` 

```yaml
model_list:
  - model_name: "gpt-4"
    litellm_params:
      model: "gpt-4"
      api_key: "os.environ/OPENAI_API_KEY"
    model_info: # 👈 KEY CHANGE
      my_custom_key: "my_custom_value"
```

### Usage

1. Add additional information to model 

```yaml
model_list:
  - model_name: "gpt-4"
    litellm_params:
      model: "gpt-4"
      api_key: "os.environ/OPENAI_API_KEY"
    model_info: # 👈 KEY CHANGE
      my_custom_key: "my_custom_value"
```

2. Call with `/model/info` 

Use a key with access to the model `gpt-4`.

```bash
curl -L -X GET 'http://0.0.0.0:4000/v1/model/info' \
-H 'Authorization: Bearer LITELLM_KEY' \
```

3. **Expected Response**

Returned `model_info = Your custom model_info + (if exists) LITELLM MODEL INFO`


[**How LiteLLM Model Info is found**](https://github.com/BerriAI/litellm/blob/9b46ec05b02d36d6e4fb5c32321e51e7f56e4a6e/litellm/proxy/proxy_server.py#L7460) 

[Tell us how this can be improved!](https://github.com/BerriAI/litellm/issues)

```bash
{
    "data": [
        {
            "model_name": "gpt-4",
            "litellm_params": {
                "model": "gpt-4"
            },
            "model_info": {
                "id": "e889baacd17f591cce4c63639275ba5e8dc60765d6c553e6ee5a504b19e50ddc",
                "db_model": false,
                "my_custom_key": "my_custom_value", # 👈 CUSTOM INFO
                "key": "gpt-4", # 👈 KEY in LiteLLM MODEL INFO/COST MAP - https://github.com/BerriAI/litellm/blob/main/model_prices_and_context_window.json
                "max_tokens": 4096,
                "max_input_tokens": 8192,
                "max_output_tokens": 4096,
                "input_cost_per_token": 3e-05,
                "input_cost_per_character": null,
                "input_cost_per_token_above_128k_tokens": null,
                "output_cost_per_token": 6e-05,
                "output_cost_per_character": null,
                "output_cost_per_token_above_128k_tokens": null,
                "output_cost_per_character_above_128k_tokens": null,
                "output_vector_size": null,
                "litellm_provider": "openai",
                "mode": "chat"
            }
        },
    ]
}
```

## Direct Anthropic routes and provider credentials

For **direct Anthropic** model routes (for example `anthropic/claude-sonnet-4-6` or
`/anthropic/v1/messages`), LiteLLM must send a **real Anthropic provider credential**
to the upstream API. Acceptable sources include:

- the deployment `api_key` in `model_list` / stored model params
- `litellm.anthropic_key` (or equivalent library setting)
- the `ANTHROPIC_API_KEY` environment variable
- a valid Anthropic OAuth bearer token (when configured for that route)

**LiteLLM proxy authentication is not a provider credential.** Headers such as
`Authorization: Bearer <litellm-proxy-key>` or `x-litellm-api-key` authenticate
the client to the LiteLLM gateway only. They must not be promoted or reused as
Anthropic `api_key` / `x-api-key` for upstream calls.

**BYOK `x-api-key` promotion** applies only on **direct Anthropic** routes when
provider-header forwarding is enabled. Use `forward_llm_provider_auth_headers: true`
in general settings, or model-group forwarding via `forward_client_headers_to_llm_api`
for `anthropic/*` in model group settings. In that case, a
client-supplied Anthropic `x-api-key` that was **not** used for LiteLLM proxy auth
may be promoted to `api_key` for the upstream request. Proxy-only keys and
non-Anthropic routes do not use this path.

## Managed Codex OAuth account failover

Fresh managed Codex OAuth dispatches first retain the existing alias choice,
including its model, provider, route, reasoning configuration, priority and
distribution policy. Account balancing then operates only on inventory variants
of that exact template. Direct requests use the same account policy.

Comparison uses each eligible account's latest available `codex_quota_poll`
weekly observation in the configured shared observation scope and requested
quota family. Overall and Spark windows are independent. Each window must have
a valid remaining percentage, a nonfuture observation timestamp, consistent
seven-day duration, and a reset timestamp within the observed window. A shared
poll with 100% weekly quota remaining allows up to 60 extra seconds for the
sidecar's requests, since it timestamps the observation before sending them.
Observation age, `stale` status, and a reset that has since passed do not prevent
ranking. Original age, status, and reset metadata remain visible; historical
quota is not relabeled fresh. Accounts need not reset together. Duplicate
model/quota-key rows use the newest logical window; a newer malformed or
missing-value observation does not restore an older usable comparison.

When the pool's highest minus lowest remaining percentage is at least
`AAWM_CODEX_OAUTH_WEEKLY_BALANCE_THRESHOLD_PCT` (default `10`), choose the
highest remaining account and report `weekly_quota_balanced`. Equal maxima and
smaller pool spreads retain inventory priority/declaration order and report
`weekly_quota_priority_tie`. Thus priority-ordered values `85, 90, 10` select
`90`, while `85, 90` select `85`. If any eligible account lacks comparable
evidence, retain inventory order and report `weekly_quota_observation_fallback`.
Unknown model scope also falls back; request counts and account weights are
not consumption measurements.

Five-hour and weekly exhaustion, credential eligibility, model support, and
request-local exclusions remain hard gates. Missing comparison evidence does
not clear these gates. A zero observation imposes a hard quota exclusion only
while its status is `fresh`, its age is within the configured poll interval
(default 600 seconds), and its reset has not passed. A missing reset still
allows an otherwise fresh confirmed zero to block; old zero values can guide
ranking but cannot prolong that block. Cooldown-only last-resort selection
records its bypass without also reporting the winner as skipped. Account-bound
continuations retain ownership; ordinary continuations bypass fresh balancing.
Only existing server-authorized replay permits fresh reselection.
Parent-session or diagnostic metadata cannot establish ownership of a genuinely
fresh request.

Managed Codex OAuth direct Responses requests preserve canonical session
ownership and allow at most one replay-safe account move. The guard validates
that the original durable owner still owns the session before clearing the
request-local lease. When the move is eligible and interchangeable, second
selection is not pinned to the account that was just exhausted. Requests with
genuine account-bound state remain non-portable. Request bodies and metadata
cannot establish or change this ownership; it comes only from the proxy's
authenticated session-owner state.

Attempt telemetry records actual upstream provider sends separately from
selection and guard rejection outcomes. Guard rejections retain the exact
failed predicate for diagnosis. Each attempt retains its own `quota_balancing`
and outer-choice snapshot: account eligibility, observation scope, family, age,
reset, unusable-evidence reason, threshold, gap and selected account. Client
diagnostics redact account identity by named fields; no credentials enter the
comparison record.

After a failed fresh request, a released request-local reservation may still
carry an `UNOWNED_RESERVED` or `RESERVATION_RENEWED` decision. Replay-safe
failover can clear that released state only after the same portability checks.
This is distinct from a live `COMPATIBLE_OWNER`, which represents durable
session ownership and must be validated as an owner before any account move.

If no alternate is available after a planned failover, telemetry identifies the
second-selection failure. This is distinct from an owner-bound rejection of a
non-portable continuation.
