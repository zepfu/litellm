"""Discovery entry for the Token Plan subscription interval and refresh path.

pytest-classifier and pytest-testable look for ``tests/test_<stem>.py``.
The shipped cases stay in the provider-status observation module. This module
calls those same functions.
"""

from tests.test_scripts import test_record_provider_status_observations as shipped


def test_alibaba_subscription_usable_only_inside_active_interval() -> None:
    shipped.test_alibaba_subscription_usable_only_inside_active_interval()


def test_alibaba_subscription_clock_skew_fails_closed_outside_120_seconds() -> None:
    shipped.test_alibaba_subscription_clock_skew_fails_closed_outside_120_seconds()


def test_alibaba_subscription_parser_rejects_missing_period_bound() -> None:
    for field_name in ("startTime", "endTime"):
        shipped.test_alibaba_subscription_parser_rejects_missing_period_bound(field_name)


def test_alibaba_subscription_refresh_due_follows_active_interval() -> None:
    shipped.test_alibaba_subscription_refresh_due_follows_active_interval()


def test_alibaba_subscription_fetch_failure_retains_active_last_good(monkeypatch) -> None:
    shipped.test_alibaba_subscription_fetch_failure_retains_active_last_good(monkeypatch)


def test_alibaba_subscription_parse_failure_retains_active_last_good(monkeypatch) -> None:
    shipped.test_alibaba_subscription_parse_failure_retains_active_last_good(monkeypatch)


def test_alibaba_subscription_success_replaces_cache_when_in_interval(monkeypatch) -> None:
    shipped.test_alibaba_subscription_success_replaces_cache_when_in_interval(monkeypatch)


def test_alibaba_subscription_prolonged_failure_stays_stale_not_fresh(monkeypatch) -> None:
    shipped.test_alibaba_subscription_prolonged_failure_stays_stale_not_fresh(monkeypatch)


def test_alibaba_quota_poll_records_retained_active_subscription(monkeypatch) -> None:
    shipped.test_alibaba_quota_poll_records_retained_active_subscription(monkeypatch)


def test_alibaba_quota_poll_expired_last_good_is_not_retained(monkeypatch) -> None:
    shipped.test_alibaba_quota_poll_expired_last_good_is_not_retained(monkeypatch)


def test_run_due_sidecar_tasks_retains_active_subscription_on_refresh_failure(monkeypatch) -> None:
    shipped.test_run_due_sidecar_tasks_retains_active_subscription_on_refresh_failure(monkeypatch)


def test_run_due_sidecar_tasks_clears_expired_subscription_on_refresh_failure(monkeypatch) -> None:
    shipped.test_run_due_sidecar_tasks_clears_expired_subscription_on_refresh_failure(monkeypatch)
