import json
from pathlib import Path
from typing import Any, Dict

import pytest

import litellm
from litellm.integrations import aawm_agent_identity


ROOT = Path(__file__).resolve().parents[3]
CANONICAL_CATALOG = ROOT / "model_prices_and_context_window.json"
BUNDLED_CATALOG = ROOT / "litellm/bundled_model_prices_and_context_window_fallback.json"
NORTH_MINI_CODE_MODEL = "cohere/north-mini-code-1-0"


def _load_catalog() -> Dict[str, Any]:
    return json.loads(CANONICAL_CATALOG.read_text(encoding="utf-8"))


@pytest.fixture
def catalog(monkeypatch: pytest.MonkeyPatch) -> Dict[str, Any]:
    value = _load_catalog()
    monkeypatch.setattr(
        aawm_agent_identity,
        "_load_bundled_model_cost_map",
        lambda: value,
    )
    return value


def test_should_keep_reference_pricing_catalogs_equal_and_gate_unverified_routes():
    canonical = json.loads(CANONICAL_CATALOG.read_text(encoding="utf-8"))
    bundled = json.loads(BUNDLED_CATALOG.read_text(encoding="utf-8"))

    assert canonical == bundled
    assert "alibaba_token_plan/deepseek-v4.1-flash-1017" not in canonical
    assert "kimi_code/kimi-k3.1-pro" not in canonical
    qwen38_max = canonical["alibaba_token_plan/qwen3.8-max"][
        "provider_specific_entry"
    ]["alibaba_token_plan"]["aawm_reference_pricing"]
    assert qwen38_max["status"] == "priced"
    assert qwen38_max["actual_invoice_cost_known"] is False
    assert qwen38_max["cache_mode"] == "provider_cache_read_write"
    assert qwen38_max["rates"] == {
        "input_usd_per_million_tokens": 2.0,
        "implicit_cache_read_usd_per_million_tokens": 0.25,
        "explicit_cache_read_usd_per_million_tokens": 0.17,
        "explicit_cache_write_usd_per_million_tokens": 2.5,
        "output_usd_per_million_tokens": 6.0,
    }
    assert (
        canonical["alibaba_token_plan/qwen3.8-flash"]["provider_specific_entry"][
            "alibaba_token_plan"
        ]["aawm_reference_pricing"]["status"]
        == "priced"
    )
    assert "alibaba_token_plan/deepseek-v4-pro-0813" not in canonical
    assert (
        canonical["openrouter/owl-alpha"]["provider_specific_entry"]["openrouter"][
            "aawm_reference_pricing"
        ]["unpriced_reason"]
        == "no_verified_longcat_alias_or_redirect"
    )
    assert "input_cost_per_token" not in canonical["openrouter/owl-alpha"]
    assert "output_cost_per_token" not in canonical["openrouter/owl-alpha"]
    assert (
        canonical["opencode/big-pickle"]["provider_specific_entry"]["opencode_zen"][
            "aawm_reference_pricing"
        ]["unpriced_reason"]
        == "no_verified_zai_mapping"
    )
    assert (
        canonical["opencode/deepseek-v4-flash-free"]["provider_specific_entry"][
            "opencode_zen"
        ]["aawm_reference_pricing"]["unpriced_reason"]
        == "no_exact_paid_flash_equivalence"
    )


def test_should_resolve_kimi_k3_1_pro_subscription_reference_with_cache_write_metadata(
    catalog,
):
    contract = catalog["kimi_code/k3.1-pro"]["provider_specific_entry"][
        "kimi_code"
    ]["aawm_reference_pricing"]

    assert contract["actual_invoice_cost_known"] is False
    assert contract["kind"] == "provider_subscription_reference"
    assert contract["billing_mode"] == "kimi_code_subscription"
    assert contract["cache_mode"] == "provider_cache_read_write"
    assert contract["rates"] == {
        "input_usd_per_million_tokens": 2.0,
        "cache_read_usd_per_million_tokens": 0.2,
        "cache_write_usd_per_million_tokens": 2.0,
        "cache_write_1h_usd_per_million_tokens": 4.0,
        "output_usd_per_million_tokens": 10.0,
    }

    result = aawm_agent_identity.resolve_aawm_reference_pricing(
        provider="kimi_code",
        model="k3.1-pro",
        prompt_tokens=1_000_000,
        completion_tokens=1_000_000,
        usage_obj={
            "cache_read_input_tokens": 400_000,
            "cache_write_input_tokens": 600_000,
        },
    )

    assert result is not None
    assert result["reference_cost_status"] == "priced"
    assert result["reference_cost_kind"] == "provider_subscription_reference"
    assert result["reference_cost_cache_read_kind"] is None
    assert result["reference_cost_cache_write_input_tokens"] == 600_000
    assert result["reference_cost_cache_write_usd"] == pytest.approx(1.2)
    assert result["reference_cost_total_usd"] == pytest.approx(11.28)


@pytest.mark.parametrize(
    ("model", "expected_reference"),
    [("glm-5.3", 5.344), ("glm-5.3-flash", 0.602)],
)
def test_should_persist_zai_coding_plan_payg_reference_as_estimate(
    catalog, model, expected_reference
):
    route_model = f"zai_coding_plan/{model}"
    record = aawm_agent_identity._build_session_history_record(
        kwargs={
            "litellm_call_id": "zai-reference-test",
            "model": route_model,
            "custom_llm_provider": "zai_coding_plan",
            "call_type": "acompletion",
            "response_cost": 0.0,
            "litellm_params": {"metadata": {"session_id": "zai-reference-session"}},
        },
        result={
            "id": "zai-usage",
            "model": route_model,
            "usage": {
                "prompt_tokens": 1_000_000,
                "completion_tokens": 1_000_000,
                "prompt_tokens_details": {"cached_tokens": 400_000},
            },
        },
        start_time="2026-11-21T03:00:00Z",
        end_time="2026-11-21T03:00:01Z",
        allow_runtime_identity=False,
    )

    assert record is not None
    assert record["response_cost_usd"] is None
    result = record["metadata"]
    assert result["reference_cost_status"] == "priced"
    assert result["actual_invoice_cost_known"] is False
    assert result["reference_cost_model"] == route_model
    assert result["reference_cost_basis_provider"] == "zai"
    assert result["reference_cost_basis_model"] == model
    assert result["reference_cost_total_usd"] == pytest.approx(expected_reference)


def test_should_keep_recovered_zai_coding_plan_invoice_cost_unknown():
    record = aawm_agent_identity._build_session_history_record_from_langfuse_trace_observation(
        {"id": "zai-trace", "sessionId": "zai-reference-session"},
        {
            "id": "zai-generation",
            "type": "GENERATION",
            "model": "zai_coding_plan/glm-5.3",
            "metadata": {"custom_llm_provider": "zai_coding_plan"},
            "usageDetails": {"input": 100, "output": 20},
            "costDetails": {"total": 0.0},
        },
    )

    assert record is not None
    assert record["provider"] == "zai_coding_plan"
    assert record["response_cost_usd"] is None


def test_should_resolve_direct_cohere_north_mini_code_rpm_and_catalog_parity(
    monkeypatch: pytest.MonkeyPatch,
):
    canonical = json.loads(CANONICAL_CATALOG.read_text(encoding="utf-8"))
    bundled = json.loads(BUNDLED_CATALOG.read_text(encoding="utf-8"))
    monkeypatch.setattr(litellm, "model_cost", canonical)

    direct_entry = canonical[NORTH_MINI_CODE_MODEL]
    assert direct_entry == bundled[NORTH_MINI_CODE_MODEL]
    assert direct_entry["litellm_provider"] == "cohere"
    assert direct_entry["rpm"] == 20
    assert direct_entry["provider_specific_entry"]["cohere"][
        "aawm_reference_pricing"
    ]["status"] == "priced"
    assert "input_cost_per_token" not in direct_entry
    assert "output_cost_per_token" not in direct_entry

    model_info = litellm.get_model_info(NORTH_MINI_CODE_MODEL)
    assert model_info["litellm_provider"] == "cohere"
    assert model_info["rpm"] == 20
    assert canonical["openrouter/cohere/north-mini-code:free"][
        "litellm_provider"
    ] == "openrouter"


def test_should_fail_closed_on_exact_provider_key_mismatch(catalog):
    assert (
        aawm_agent_identity.resolve_aawm_reference_pricing(
            provider="deepseek",
            model="openrouter/deepseek/deepseek-v4-flash:free",
            prompt_tokens=10,
            completion_tokens=2,
            usage_obj={},
        )
        is None
    )


def test_should_distinguish_qwen4_stable_tariff_from_preview_baseline(catalog):
    stable_reference = aawm_agent_identity.resolve_aawm_reference_pricing(
        provider="alibaba_token_plan",
        model="qwen4-max",
        prompt_tokens=100_000,
        completion_tokens=1_000,
        usage_obj={"cache_read_input_tokens": 0},
    )
    assert stable_reference["actual_invoice_cost_known"] is False
    assert stable_reference["reference_cost_kind"] == "provider_catalog_reference_tariff"
    assert stable_reference["reference_cost_basis_model"] == "qwen4-max"
    assert stable_reference["reference_cost_equivalence_status"] == "direct_reference"
    assert stable_reference["reference_cost_total_usd"] == pytest.approx(0.1545)

    result = aawm_agent_identity.resolve_aawm_reference_pricing(
        provider="alibaba_token_plan",
        model="qwen4-max-preview",
        prompt_tokens=100_000,
        completion_tokens=1_000,
        usage_obj={"cache_read_input_tokens": 0},
    )
    assert result["reference_cost_total_usd"] == pytest.approx(0.1545)
    assert result["actual_invoice_cost_known"] is False
    assert result["reference_cost_basis_model"] == "qwen4-max"
    assert result["reference_cost_equivalence_status"] == "production_model_baseline"

    implicit_cache = aawm_agent_identity.resolve_aawm_reference_pricing(
        provider="alibaba_token_plan",
        model="qwen4-max-preview",
        prompt_tokens=1_000,
        completion_tokens=10,
        usage_obj={
            "cache_read_input_tokens": 200,
            "cache_read_kind": "implicit",
            "cache_creation_input_tokens": 100,
        },
    )
    assert implicit_cache["reference_cost_status"] == "priced"
    assert implicit_cache["reference_cost_cache_read_kind"] == "implicit"
    assert implicit_cache["reference_cost_cache_write_input_tokens"] == 100
    assert implicit_cache["reference_cost_cache_write_usd"] == pytest.approx(
        100 * 1.875 / 1_000_000
    )
    assert implicit_cache["reference_cost_total_usd"] == pytest.approx(
        (700 * 1.5 + 200 * 0.075 + 100 * 1.875 + 10 * 4.5) / 1_000_000
    )

    unknown_cache_kind = aawm_agent_identity.resolve_aawm_reference_pricing(
        provider="alibaba_token_plan",
        model="qwen4-max-preview",
        prompt_tokens=100,
        completion_tokens=10,
        usage_obj={"cache_read_input_tokens": 50},
    )
    assert unknown_cache_kind["reference_cost_status"] == "unpriced"
    assert unknown_cache_kind["reference_cost_unpriced_reason"] == (
        "cache_read_kind_unknown"
    )
    assert "reference_cost_total_usd" not in unknown_cache_kind


def test_should_price_alibaba_qwen36_at_the_256k_boundary(catalog):
    contract = catalog["alibaba_token_plan/qwen3.6-flash"][
        "provider_specific_entry"
    ]["alibaba_token_plan"]["aawm_reference_pricing"]
    base_tier = aawm_agent_identity.resolve_aawm_reference_pricing(
        provider="alibaba_token_plan",
        model="qwen3.6-flash",
        prompt_tokens=256_000,
        completion_tokens=100_000,
        usage_obj={"cache_read_input_tokens": 0},
    )
    high_tier = aawm_agent_identity.resolve_aawm_reference_pricing(
        provider="alibaba_token_plan",
        model="qwen3.6-flash",
        prompt_tokens=256_001,
        completion_tokens=1,
        usage_obj={"cache_read_input_tokens": 0},
    )

    assert base_tier is not None
    assert high_tier is not None
    assert contract["billing_mode"] == "alibaba_token_plan_subscription"
    assert contract["actual_invoice_cost_known"] is False
    assert contract["cache_mode"] == "provider_cache_read_write"
    assert contract["source"] == {
        "kind": "official_provider_direct_list_rate_catalog",
        "label": "Alibaba Cloud Model Studio international direct list rates",
        "urls": [
            "https://www.alibabacloud.com/help/en/model-studio/model-pricing"
        ],
        "version": "2026-11-04",
        "verified_on": "2026-11-04",
    }
    assert base_tier["reference_cost_model"] == "alibaba_token_plan/qwen3.6-flash"
    assert base_tier["reference_cost_rate_schedule"]["meter"] == "input_tokens"
    assert base_tier["reference_cost_total_usd"] == pytest.approx(
        (256_000 * 0.25 + 100_000 * 1.50) / 1_000_000
    )
    assert high_tier["reference_cost_total_usd"] == pytest.approx(
        (256_001 * 1.0 + 1 * 4.0) / 1_000_000
    )


def test_should_price_cursor_grok_47_at_the_256k_and_500k_boundaries(catalog):
    base_tier = aawm_agent_identity.resolve_aawm_reference_pricing(
        provider="cursor_agent",
        model="cursor-grok-4.7-high",
        prompt_tokens=256_000,
        completion_tokens=1_000,
        usage_obj={"cache_read_input_tokens": 0},
    )
    long_context_tier_at_boundary = aawm_agent_identity.resolve_aawm_reference_pricing(
        provider="cursor_agent",
        model="cursor-grok-4.7-high",
        prompt_tokens=256_001,
        completion_tokens=1_000,
        usage_obj={"cache_read_input_tokens": 0},
    )
    long_context_tier = aawm_agent_identity.resolve_aawm_reference_pricing(
        provider="cursor_agent",
        model="cursor-grok-4.7-high",
        prompt_tokens=500_000,
        completion_tokens=1_000,
        usage_obj={"cache_read_input_tokens": 0},
    )
    over_context_limit = aawm_agent_identity.resolve_aawm_reference_pricing(
        provider="cursor_agent",
        model="cursor-grok-4.7-high",
        prompt_tokens=500_001,
        completion_tokens=1_000,
        usage_obj={"cache_read_input_tokens": 0},
    )

    assert base_tier is not None
    assert long_context_tier_at_boundary is not None
    assert long_context_tier is not None
    assert over_context_limit is not None
    assert base_tier["reference_cost_total_usd"] == pytest.approx(
        (256_000 * 2.0 + 1_000 * 6.0) / 1_000_000
    )
    assert long_context_tier_at_boundary["reference_cost_total_usd"] == pytest.approx(
        (256_001 * 4.0 + 1_000 * 12.0) / 1_000_000
    )
    assert long_context_tier["reference_cost_total_usd"] == pytest.approx(
        (500_000 * 4.0 + 1_000 * 12.0) / 1_000_000
    )
    assert over_context_limit["reference_cost_status"] == "unpriced"
    assert (
        over_context_limit["reference_cost_unpriced_reason"]
        == "rate_schedule_no_match"
    )
def test_should_price_alibaba_qwen38_cache_kinds_and_writes(catalog):
    implicit = aawm_agent_identity.resolve_aawm_reference_pricing(
        provider="alibaba_token_plan",
        model="qwen3.8-max",
        prompt_tokens=1_000,
        completion_tokens=100,
        usage_obj={
            "cache_read_input_tokens": 200,
            "cache_read_kind": "implicit",
            "cache_write_input_tokens": 100,
        },
    )
    explicit = aawm_agent_identity.resolve_aawm_reference_pricing(
        provider="alibaba_token_plan",
        model="qwen3.8-max",
        prompt_tokens=1_000,
        completion_tokens=100,
        usage_obj={
            "cache_read_input_tokens": 200,
            "cache_read_kind": "explicit",
            "cache_write_input_tokens": 100,
        },
    )
    unknown_kind = aawm_agent_identity.resolve_aawm_reference_pricing(
        provider="alibaba_token_plan",
        model="qwen3.8-max",
        prompt_tokens=1_000,
        completion_tokens=100,
        usage_obj={"cache_read_input_tokens": 200},
    )

    assert implicit is not None
    assert implicit["reference_cost_total_usd"] == pytest.approx(
        (700 * 2.0 + 200 * 0.25 + 100 * 2.50 + 100 * 6.0) / 1_000_000
    )
    assert implicit["reference_cost_cache_read_kind"] == "implicit"
    assert implicit["reference_cost_cache_write_input_tokens"] == 100
    assert implicit["reference_cost_cache_write_usd"] == pytest.approx(
        100 * 2.50 / 1_000_000
    )
    assert explicit is not None
    assert explicit["reference_cost_total_usd"] == pytest.approx(
        (700 * 2.0 + 200 * 0.17 + 100 * 2.50 + 100 * 6.0) / 1_000_000
    )
    assert unknown_kind is not None
    assert unknown_kind["reference_cost_status"] == "unpriced"
    assert unknown_kind["reference_cost_unpriced_reason"] == "cache_read_kind_unknown"


def test_should_price_alibaba_implicit_cache_reference_without_cache_kind(catalog):
    result = aawm_agent_identity.resolve_aawm_reference_pricing(
        provider="alibaba_token_plan",
        model="deepseek-v4.1-flash",
        prompt_tokens=1_000,
        completion_tokens=200,
        usage_obj={"cache_read_input_tokens": 100},
    )

    assert result is not None
    assert result["reference_cost_status"] == "priced"
    assert result["reference_cost_total_usd"] == pytest.approx(
        (900 * 0.30 + 100 * 0.006 + 200 * 1.20) / 1_000_000
    )
    assert result["reference_cost_cache_read_kind"] is None




def test_should_price_dated_deepseek_flash_1214_at_the_standard_cache_rate(catalog):
    result = aawm_agent_identity.resolve_aawm_reference_pricing(
        provider="alibaba_token_plan",
        model="deepseek-v4.1-flash-1214",
        prompt_tokens=1_000,
        completion_tokens=200,
        usage_obj={"cache_read_input_tokens": 100},
    )

    assert result is not None
    assert result["reference_cost_model"] == (
        "alibaba_token_plan/deepseek-v4.1-flash-1214"
    )
    assert result["reference_cost_status"] == "priced"
    assert result["reference_cost_total_usd"] == pytest.approx(
        (900 * 0.30 + 100 * 0.006 + 200 * 1.20) / 1_000_000
    )
    assert result["reference_cost_cache_read_kind"] is None


def test_should_price_direct_deepseek_with_cache_and_mark_unknown_cache_unpriced(
    catalog,
):
    priced = aawm_agent_identity.resolve_aawm_reference_pricing(
        provider="deepseek",
        model="deepseek-v4-flash",
        prompt_tokens=1_000,
        completion_tokens=200,
        usage_obj={"cache_read_input_tokens": 100},
    )
    unknown_cache = aawm_agent_identity.resolve_aawm_reference_pricing(
        provider="deepseek",
        model="deepseek-v4-flash",
        prompt_tokens=1_000,
        completion_tokens=200,
        usage_obj={},
    )

    assert priced is not None
    assert priced["reference_cost_model"] == "deepseek/deepseek-v4-flash"
    assert priced["reference_cost_total_usd"] == pytest.approx(
        (900 * 0.14 + 100 * 0.0028 + 200 * 0.28) / 1_000_000
    )
    assert unknown_cache is not None
    assert unknown_cache["reference_cost_status"] == "unpriced"
    assert unknown_cache["reference_cost_unpriced_reason"] == "cache_token_count_unknown"


@pytest.mark.parametrize(
    (
        "prompt_tokens",
        "cached_input_tokens",
        "completion_tokens",
        "expected_uncached_input_usd",
        "expected_cached_input_usd",
        "expected_output_usd",
    ),
    (
        (1_000, 1_000, 0, 0.0, 1_000 * 0.003625 / 1_000_000, 0.0),
        (1_000, 0, 0, 1_000 * 0.435 / 1_000_000, 0.0, 0.0),
        (
            1_000,
            400,
            0,
            600 * 0.435 / 1_000_000,
            400 * 0.003625 / 1_000_000,
            0.0,
        ),
        (0, 0, 200, 0.0, 0.0, 200 * 0.87 / 1_000_000),
    ),
)
def test_should_price_direct_deepseek_v4_pro_components(
    catalog,
    prompt_tokens,
    cached_input_tokens,
    completion_tokens,
    expected_uncached_input_usd,
    expected_cached_input_usd,
    expected_output_usd,
):
    contract = catalog["deepseek/deepseek-v4-pro"]["provider_specific_entry"][
        "deepseek"
    ]["aawm_reference_pricing"]
    result = aawm_agent_identity.resolve_aawm_reference_pricing(
        provider="deepseek",
        model="deepseek-v4-pro",
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        usage_obj={"cache_read_input_tokens": cached_input_tokens},
    )

    assert contract["rates"] == {
        "input_usd_per_million_tokens": 0.435,
        "cache_read_usd_per_million_tokens": 0.003625,
        "output_usd_per_million_tokens": 0.87,
    }
    assert result is not None
    assert result["reference_cost_status"] == "priced"
    assert result["actual_invoice_cost_known"] is False
    assert result["billing_mode"] == "deepseek_direct_provider"
    assert result["reference_cost_model"] == "deepseek/deepseek-v4-pro"
    assert result["reference_cost_basis_provider"] == "deepseek"
    assert result["reference_cost_basis_model"] == "deepseek/deepseek-v4-pro"
    assert result["reference_cost_source_kind"] == "official_provider_catalog"
    assert result["reference_cost_source_label"] == "DeepSeek API pricing"
    assert result["reference_cost_uncached_input_usd"] == pytest.approx(
        expected_uncached_input_usd
    )
    assert result["reference_cost_cached_input_usd"] == pytest.approx(
        expected_cached_input_usd
    )
    assert result["reference_cost_output_usd"] == pytest.approx(expected_output_usd)
    assert result["reference_cost_total_usd"] == pytest.approx(
        expected_uncached_input_usd
        + expected_cached_input_usd
        + expected_output_usd
    )


def test_should_require_exact_equivalence_for_rates_from_model(monkeypatch):
    direct_rates = {
        "input_cost_per_token": 0.000001,
        "output_cost_per_token": 0.000002,
    }
    synthetic_catalog = {
        "deepseek/deepseek-v4-flash": direct_rates,
        "openrouter/example": {
            "provider_specific_entry": {
                "openrouter": {
                    "aawm_reference_pricing": {
                        "schema_version": 1,
                        "status": "priced",
                        "kind": "hosted_reference",
                        "billing_mode": "hosted",
                        "actual_invoice_cost_known": False,
                        "currency": "USD",
                        "rates_from_model": {
                            "provider": "deepseek",
                            "model": "deepseek-v4-flash",
                        },
                        "cache_mode": "none",
                        "equivalence_status": "not_exact",
                        "source": {},
                    }
                }
            }
        },
    }
    monkeypatch.setattr(
        aawm_agent_identity,
        "_load_bundled_model_cost_map",
        lambda: synthetic_catalog,
    )

    result = aawm_agent_identity.resolve_aawm_reference_pricing(
        provider="openrouter",
        model="example",
        prompt_tokens=10,
        completion_tokens=2,
        usage_obj={},
    )

    assert result is not None
    assert result["reference_cost_status"] == "unpriced"
    assert (
        result["reference_cost_unpriced_reason"]
        == "rates_from_model_requires_exact_equivalence"
    )


def test_should_preserve_reference_total_as_metadata_only(catalog):
    contract = catalog["openrouter/cohere/north-mini-code:free"][
        "provider_specific_entry"
    ]["openrouter"]["aawm_reference_pricing"]
    result = aawm_agent_identity.resolve_aawm_reference_pricing(
        provider="openrouter",
        model="cohere/north-mini-code:free",
        prompt_tokens=1_000,
        completion_tokens=200,
        usage_obj={},
    )

    assert result is not None
    assert contract["cache_mode"] == "none"
    assert "cache_read_usd_per_million_tokens" not in contract["rates"]
    assert result["reference_cost_total_usd"] == pytest.approx(
        (1_000 * 0.2 + 200 * 0.8) / 1_000_000
    )
    assert result["actual_invoice_cost_known"] is False
    assert result["reference_cost_model"] == "openrouter/cohere/north-mini-code:free"
    assert result["reference_cost_basis_model"] == "cohere/north-mini-code-1-0"
    assert (
        result["reference_cost_source_kind"]
        == "third_party_hosted_catalog_consensus"
    )
    assert (
        result["reference_cost_source_label"]
        == "NanoGPT and Routeway hosted-model catalogs"
    )


@pytest.mark.parametrize("reported_cost", [0.0, 0.123])
def test_should_keep_provider_reported_cost_authoritative(catalog, reported_cost):
    kwargs = {
        "litellm_call_id": "call-reference-cost-provider-wins",
        "model": "cohere/north-mini-code:free",
        "custom_llm_provider": "openrouter",
        "call_type": "completion",
        "response_cost": 0.456,
        "litellm_params": {
            "metadata": {
                "session_id": "session-reference-cost-provider-wins",
            }
        },
        "standard_logging_object": {
            "metadata": {},
            "request_tags": [],
        },
        "passthrough_logging_payload": {
            "request_body": {"messages": []},
        },
    }
    record = aawm_agent_identity._build_session_history_record(
        kwargs=kwargs,
        result={
            "model": "cohere/north-mini-code:free",
            "usage": {
                "prompt_tokens": 1_000,
                "completion_tokens": 200,
                "total_tokens": 1_200,
                "cost": reported_cost,
            },
            "choices": [{"message": {"role": "assistant", "content": "ok"}}],
        },
        start_time="2026-08-12T12:00:00Z",
        end_time="2026-08-12T12:00:01Z",
        allow_runtime_identity=False,
    )

    assert record is not None
    assert record["response_cost_usd"] == pytest.approx(reported_cost)
    assert record["metadata"]["reference_cost_total_usd"] == pytest.approx(
        (1_000 * 0.2 + 200 * 0.8) / 1_000_000
    )
