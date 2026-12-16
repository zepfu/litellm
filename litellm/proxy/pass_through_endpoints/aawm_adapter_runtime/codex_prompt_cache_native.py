"""Native response projection and idempotent attempt sealing (D1-802).

This module owns the native-response half of the Codex OAuth prompt-cache
diagnostic.  It projects evidence that a caller has *already decoded* into
the closed ``codex_prompt_cache_v1`` attempt envelope, and seals exactly one
first-terminal-wins entry per reservation ordinal.

Guarantees:

- Observation never changes transport behaviour.  Nothing here re-reads a
  stream, retrieves a response by ID, or performs a provider call.
- Every public function is non-raising.  A projection or sealing fault is
  contained and degrades to "no evidence", never to a failed response.
- Only allowlisted, bounded, serialization-safe fields are emitted: no raw
  headers, events, response bodies, free text, fingerprints, credentials,
  account dictionaries, or turn-state values.
- Synthetic/local terminals, ``[DONE]``, downstream delivery, finalizers,
  and enqueue/commit cannot manufacture or replace native evidence: the
  native observation time is captured once at first recognition and is
  never rewritten by a later terminal path.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, Protocol

from starlette.requests import Request

from litellm.integrations.aawm_session_history.pc16_cache_accounting import (
    mark_pc16_server_sealed_attempt,
)
from litellm.proxy.pass_through_endpoints.aawm_codex_prompt_cache import (
    PROVIDER_DIAGNOSTIC_VALUES,
)

CODEX_PROMPT_CACHE_METADATA_KEY = "codex_prompt_cache_v1"
CODEX_PROMPT_CACHE_SUPPORTED_VERSION = 1

NativeUsageState = Literal["absent", "reported", "invalid"]
NativeTerminalOutcome = Literal[
    "completed",
    "failed",
    "incomplete",
    "cancelled",
    "disconnected",
    "pre_send_aborted",
    "synthetic",
    "dispatch_exception",
]
NativeProviderDiagnostic = str

_TERMINAL_OUTCOMES = frozenset(
    {
        "completed",
        "failed",
        "incomplete",
        "cancelled",
        "disconnected",
        "pre_send_aborted",
        "synthetic",
        "dispatch_exception",
    }
)
_NEVER_DISPATCHED_OUTCOMES = frozenset({"synthetic", "pre_send_aborted"})

# Closed provider-diagnostic vocabulary.  Only values accepted by *both* the
# session-history write validator and the cache-drops reader are emitted; an
# unknown native code yields ``None`` rather than an open-vocabulary value.
_DIAGNOSTIC_BY_NATIVE_CODE: dict[str, NativeProviderDiagnostic] = {
    "rate_limit_exceeded": "rate_limit_exceeded",
    "rate_limited": "rate_limit_exceeded",
    "too_many_requests": "rate_limit_exceeded",
    "server_error": "server_error",
    "server_overloaded": "server_error",
    "context_length_exceeded": "context_length_exceeded",
}

_INPUT_TOKENS_PATH = "response.usage.input_tokens"
_CACHED_TOKENS_PATH = "response.usage.input_tokens_details.cached_tokens"
_PROMPT_CACHED_TOKENS_PATH = "response.usage.prompt_tokens_details.cached_tokens"
_USAGE_PATHS = frozenset({_INPUT_TOKENS_PATH, _CACHED_TOKENS_PATH, _PROMPT_CACHED_TOKENS_PATH})
_UPSTREAM_REQUEST_ID_HEADERS = ("x-request-id", "x-oai-request-id")
_UPSTREAM_REQUEST_ID_SOURCES = frozenset(_UPSTREAM_REQUEST_ID_HEADERS)

_SEALED_ATTEMPTS_STATE_KEY = "_aawm_codex_prompt_cache_sealed_attempts"
_MAX_ID_LENGTH = 128


class PromptCacheAttemptContextProtocol(Protocol):
    """Structural view of the transport-owned frozen attempt context.

    The transport module owns the real dataclass; this protocol keeps the
    dependency type-isolated so a missing transport module degrades to "no
    sealing" without an import failure.
    """

    @property
    def logical_request_id(self) -> str: ...

    @property
    def followup_started_at_utc(self) -> str: ...

    @property
    def history_litellm_call_id(self) -> str: ...

    @property
    def ordinal(self) -> int: ...

    @property
    def dispatch_state(self) -> str: ...

    @property
    def dispatched_at_utc(self) -> str | None: ...

    def to_safe_mapping(self) -> Mapping[str, Any]: ...


@dataclass(frozen=True)
class NativeUsage:
    """Presence-bearing token usage: absent, reported (zero stays zero), or invalid."""

    state: NativeUsageState
    value: int | None
    source: str | None

    def to_dict(self) -> dict[str, Any]:
        return {"state": self.state, "value": self.value, "source": self.source}


@dataclass(frozen=True)
class NativeResponseProjection:
    """Closed allowlist projection of one native response.

    ``native_terminal_observed_at_utc`` is captured when the native terminal
    is first recognized and is never replaced afterwards.
    """

    upstream_request_id: str | None = None
    upstream_request_id_source: str | None = None
    provider_response_id: str | None = None
    native_terminal_observed_at_utc: str | None = None
    input_tokens: NativeUsage = NativeUsage("absent", None, None)
    cached_tokens: NativeUsage = NativeUsage("absent", None, None)
    provider_diagnostic: str | None = None

    def to_attempt_fields(self) -> dict[str, Any]:
        return {
            "upstream_request_id": self.upstream_request_id,
            "upstream_request_id_source": self.upstream_request_id_source,
            "provider_response_id": self.provider_response_id,
            "native_terminal_observed_at_utc": self.native_terminal_observed_at_utc,
            "input_tokens": self.input_tokens.to_dict(),
            "cached_tokens": self.cached_tokens.to_dict(),
            "provider_diagnostic": self.provider_diagnostic,
        }


_EMPTY_PROJECTION = NativeResponseProjection()


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _is_utc_timestamp(value: Any) -> bool:
    """True for the RFC3339 ``Z`` timestamps the history validator accepts."""

    if not isinstance(value, str):
        return False
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return False
    return parsed.tzinfo is not None and parsed.utcoffset() == timedelta(0)


def _safe_id(value: Any) -> str | None:
    """Accept only bounded, identifier-shaped, validator-safe values."""

    if not isinstance(value, str):
        return None
    candidate = value.strip()
    if not candidate or len(candidate) > _MAX_ID_LENGTH:
        return None
    for ch in candidate:
        # ASCII only, matching the history validator's ``_SAFE_ID_RE``;
        # ``str.isalnum`` would admit Unicode the validator rejects.
        if not (("a" <= ch <= "z") or ("A" <= ch <= "Z") or ("0" <= ch <= "9") or ch in "._:-"):
            return None
    return candidate


def _usage_at_path(payload: Any, path: str) -> NativeUsage | None:
    """Project one closed usage path; ``None`` means the path is absent."""

    if not isinstance(payload, Mapping):
        return None
    cursor: Any = payload
    for part in path.split("."):
        if not isinstance(cursor, Mapping) or part not in cursor:
            return None
        cursor = cursor[part]
    if isinstance(cursor, bool) or not isinstance(cursor, int) or cursor < 0:
        return NativeUsage(state="invalid", value=None, source=path)
    return NativeUsage(state="reported", value=int(cursor), source=path)


def _usage(payload: Any, *paths: str) -> NativeUsage:
    for path in paths:
        projected = _usage_at_path(payload, path)
        if projected is not None:
            return projected
    return NativeUsage(state="absent", value=None, source=None)


def _native_response_payload(decoded_payload: Any) -> Any:
    """Return the payload that ``response.*`` usage paths are rooted at.

    A native Responses event nests the response object under ``response``;
    the closed usage source paths (``response.usage.input_tokens``) are
    rooted at the *event*, so the walk starts at the event and the paths
    resolve naturally.  A buffered JSON body is the response object itself,
    so the same paths are re-rooted by walking from a synthetic envelope.
    """

    if not isinstance(decoded_payload, Mapping):
        return None
    nested = decoded_payload.get("response")
    if isinstance(nested, Mapping):
        return decoded_payload
    return {"response": decoded_payload}


def _diagnostic(error: Any) -> str | None:
    """Map a closed native error code onto the shared diagnostic vocabulary.

    Only codes both downstream validators accept are emitted; anything else
    is ``None``.
    """

    code = error.get("code") if isinstance(error, Mapping) else None
    if not isinstance(code, str):
        return None
    normalized = _DIAGNOSTIC_BY_NATIVE_CODE.get(code, code)
    return normalized if normalized in PROVIDER_DIAGNOSTIC_VALUES else None


def _upstream_request_id(upstream_response: Any) -> tuple[str | None, str | None]:
    headers = getattr(upstream_response, "headers", None)
    getter = getattr(headers, "get", None)
    if not callable(getter):
        return None, None
    for header_name in _UPSTREAM_REQUEST_ID_HEADERS:
        try:
            raw_value = getter(header_name)
        except Exception:  # noqa: BLE001
            raw_value = None
        candidate = _safe_id(raw_value)
        if candidate is not None:
            return candidate, header_name
    return None, None


def project_native_response(
    *,
    upstream_response: Any = None,
    decoded_payload: Any = None,
    observed_at_utc: str | None = None,
) -> NativeResponseProjection:
    """Project already-decoded native evidence into the closed allowlist.

    ``upstream_response`` supplies the allowlisted request-ID headers and
    ``decoded_payload`` an already-decoded buffered JSON body or native
    terminal event.  Neither is re-read.  Never raises.
    """

    try:
        request_id, request_id_source = _upstream_request_id(upstream_response)
        response_payload = _native_response_payload(decoded_payload)
        # ``response_payload`` is the object the closed usage paths are rooted
        # at (the event for a native terminal, an envelope for buffered JSON).
        response_object = response_payload.get("response") if isinstance(response_payload, Mapping) else None
        if not isinstance(response_object, Mapping):
            response_object = None
        error_object = response_object.get("error") if isinstance(response_object, Mapping) else None
        if not isinstance(error_object, Mapping):
            error_object = response_payload.get("error") if isinstance(response_payload, Mapping) else None
        return NativeResponseProjection(
            upstream_request_id=request_id,
            upstream_request_id_source=request_id_source,
            provider_response_id=_safe_id(response_object.get("id") if isinstance(response_object, Mapping) else None),
            native_terminal_observed_at_utc=observed_at_utc,
            input_tokens=_usage(response_payload, _INPUT_TOKENS_PATH),
            cached_tokens=_usage(
                response_payload,
                _CACHED_TOKENS_PATH,
                _PROMPT_CACHED_TOKENS_PATH,
            ),
            provider_diagnostic=_diagnostic(error_object),
        )
    except Exception:  # noqa: BLE001
        return replace(_EMPTY_PROJECTION, native_terminal_observed_at_utc=observed_at_utc)


def _outcome_from_disposition(disposition: Any) -> str | None:
    value = getattr(disposition, "value", disposition)
    if isinstance(value, str) and value in _TERMINAL_OUTCOMES:
        return value
    return None


def _request_state(request: Request) -> Any:
    return getattr(request, "state", None)


def _sealed_attempts(request: Request) -> dict[int, dict[str, Any]]:
    """Return the request-local sealed-attempt store, creating it if needed."""

    state = _request_state(request)
    if state is None:
        return {}
    store = getattr(state, _SEALED_ATTEMPTS_STATE_KEY, None)
    if not isinstance(store, dict):
        store = {}
        setattr(state, _SEALED_ATTEMPTS_STATE_KEY, store)
    return store


def _attempt_context(request: Request, ordinal: int) -> Mapping[str, Any] | None:
    """Lazily read the transport-owned attempt context; never raises."""

    try:
        from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
            codex_prompt_cache_transport as transport,
        )

        accessor = getattr(transport, "get_prompt_cache_attempt", None)
        if not callable(accessor):
            return None
        context = accessor(request, ordinal)
        to_safe_mapping = getattr(context, "to_safe_mapping", None)
        if callable(to_safe_mapping):
            mapping = to_safe_mapping()
            return mapping if isinstance(mapping, Mapping) else None
        return None
    except Exception:  # noqa: BLE001
        return None


def _retry_parent(context: Mapping[str, Any]) -> dict[str, Any] | None:
    parent = context.get("retry_parent")
    if parent is None:
        parent = context.get("parent")
    if not isinstance(parent, Mapping):
        return None
    # The transport emits the persisted reference shape
    # ``{litellm_call_id, ordinal}`` (``to_reference_mapping``); accept the
    # attribute name too so a direct dataclass view resolves identically.
    call_id = _safe_id(parent.get("litellm_call_id"))
    if call_id is None:
        call_id = _safe_id(parent.get("history_litellm_call_id"))
    ordinal = parent.get("ordinal")
    if call_id is None or not isinstance(ordinal, int) or isinstance(ordinal, bool) or ordinal < 1:
        return None
    return {"litellm_call_id": call_id, "ordinal": ordinal}


def _build_attempt(
    *,
    ordinal: int,
    context: Mapping[str, Any],
    terminal_outcome: str,
    dispatched_at_utc: str | None,
    projection: NativeResponseProjection | None,
) -> dict[str, Any]:
    fields = projection.to_attempt_fields() if projection is not None else _EMPTY_PROJECTION.to_attempt_fields()
    comparison = context.get("comparison")
    raw_turn_state = context.get("turn_state")
    turn_state = raw_turn_state if isinstance(raw_turn_state, Mapping) else {}
    final_header_present = turn_state.get("final_header_present") is True
    return {
        "ordinal": ordinal,
        "litellm_call_id": context.get("history_litellm_call_id"),
        "retry_parent": _retry_parent(context),
        "state": "sealed",
        "terminal_outcome": terminal_outcome,
        "followup_started_at_utc": context.get("followup_started_at_utc"),
        "dispatched_at_utc": dispatched_at_utc,
        "account_label": context.get("account_label"),
        "account_hash": context.get("account_hash"),
        "model": context.get("model"),
        "is_follow_up": context.get("is_follow_up") is True,
        "turn_state_stages": {
            "received": turn_state.get("received") == "received",
            "verified": turn_state.get("verified") == "verified",
            "final_header_present": final_header_present,
            "forwarded": final_header_present and dispatched_at_utc is not None,
        },
        **fields,
        "comparison": dict(comparison) if isinstance(comparison, Mapping) else None,
        "promotion_ticket": context.get("promotion_ticket"),
    }


def seal_prompt_cache_attempt(
    *,
    request: Request,
    ordinal: int,
    disposition: Any = None,
    terminal_outcome: str | None = None,
    projection: NativeResponseProjection | None = None,
) -> dict[str, Any] | None:
    """Seal one first-terminal-wins attempt for ``ordinal``.

    Returns the sealed entry; a duplicate call returns the already-sealed
    entry unchanged, so no later terminal path can replace native evidence
    or the captured observation time.  Returns ``None`` when the ordinal has
    no transport attempt context (off the native route), or on any fault.
    """

    try:
        if not isinstance(ordinal, int) or isinstance(ordinal, bool):
            return None
        store = _sealed_attempts(request)
        if ordinal in store:
            return store[ordinal]
        if _logical_namespace(request) is None:
            # No resolvable logical scope: the namespace would be rejected by
            # the history validator, so nothing is sealed.
            return None
        context = _attempt_context(request, ordinal)
        if context is None:
            return None
        outcome = terminal_outcome or _outcome_from_disposition(disposition)
        dispatch_state = context.get("dispatch_state")
        dispatched_at = context.get("dispatched_at_utc")
        # The transport fact wins over the caller's guess: an explicitly
        # never-dispatched attempt seals as that outcome regardless of the
        # terminal path that reached the sealer.
        if dispatch_state in _NEVER_DISPATCHED_OUTCOMES:
            outcome = dispatch_state
            dispatched_at = None
        if outcome not in _TERMINAL_OUTCOMES:
            return None
        never_dispatched = outcome in _NEVER_DISPATCHED_OUTCOMES
        if never_dispatched != (dispatched_at is None):
            return None
        if outcome == "dispatch_exception" and dispatched_at is None:
            return None
        if dispatched_at is not None and not _is_utc_timestamp(dispatched_at):
            # A malformed dispatch time would be rejected by the history
            # validator and strip the whole namespace; fail closed instead.
            return None
        if never_dispatched:
            # A synthetic or pre-send-aborted attempt never reached the
            # provider, so no native evidence can exist for it.  Discard any
            # stray projection rather than refusing to seal: the validator
            # forbids a native observation time on an undispatched attempt,
            # and a terminal outcome still needs its sealed entry.
            projection = None
            _merge_pending_projection(
                request,
                ordinal=ordinal,
                projection=None,
                consume=True,
            )
        merged_projection = _merge_pending_projection(
            request,
            ordinal=ordinal,
            projection=projection,
            consume=False,
        )
        if (
            merged_projection is not None
            and merged_projection.native_terminal_observed_at_utc is not None
            and dispatched_at is None
        ):
            # Native evidence cannot precede dispatch; refuse to seal rather
            # than persist an impossible record.
            return None
        _merge_pending_projection(
            request,
            ordinal=ordinal,
            projection=None,
            consume=True,
        )
        entry = _build_attempt(
            ordinal=ordinal,
            context=context,
            terminal_outcome=str(outcome),
            dispatched_at_utc=dispatched_at if isinstance(dispatched_at, str) else None,
            projection=merged_projection,
        )
        # Process-local mark. Caller JSON cannot copy the token object.
        mark_pc16_server_sealed_attempt(entry)
        store[ordinal] = entry
        return entry
    except Exception:  # noqa: BLE001
        return None


def _merge_pending_projection(
    request: Request,
    *,
    ordinal: int,
    projection: NativeResponseProjection | None,
    consume: bool,
) -> NativeResponseProjection | None:
    """Merge header/body evidence captured at earlier seams for ``ordinal``.

    The wire-trace projection (passed in) carries the native terminal
    observation time; pending header evidence supplies the request ID the
    wire seam cannot see.  First observation wins for each field.
    """

    pending = _pending_projection(request, ordinal=ordinal, consume=consume)
    if pending is None:
        return projection
    if projection is None:
        return pending
    return replace(
        projection,
        upstream_request_id=(pending.upstream_request_id or projection.upstream_request_id),
        upstream_request_id_source=(pending.upstream_request_id_source or projection.upstream_request_id_source),
        provider_response_id=(pending.provider_response_id or projection.provider_response_id),
        input_tokens=(
            pending.input_tokens
            if projection.input_tokens.state == "absent" and pending.input_tokens.state != "absent"
            else projection.input_tokens
        ),
        cached_tokens=(
            pending.cached_tokens
            if projection.cached_tokens.state == "absent" and pending.cached_tokens.state != "absent"
            else projection.cached_tokens
        ),
        provider_diagnostic=(pending.provider_diagnostic or projection.provider_diagnostic),
    )


def _pending_projection(
    request: Request,
    *,
    ordinal: int,
    consume: bool,
) -> NativeResponseProjection | None:
    store = _pending_store(request)
    pending = store.get(ordinal)
    if consume:
        store.pop(ordinal, None)
    if not isinstance(pending, dict):
        return None
    headers = pending.get("headers")
    body: NativeResponseProjection | None = pending.get("body")
    request_id = getattr(headers, "request_id", None)
    request_id_source = getattr(headers, "request_id_source", None)
    if body is None:
        return NativeResponseProjection(
            upstream_request_id=request_id,
            upstream_request_id_source=request_id_source,
        )
    return replace(
        body,
        upstream_request_id=request_id or body.upstream_request_id,
        upstream_request_id_source=(request_id_source or body.upstream_request_id_source),
    )


def publish_prompt_cache_attempts(
    *,
    request: Request,
    metadata: Any,
    litellm_call_id: str,
) -> None:
    """Merge sealed attempts into ``metadata.codex_prompt_cache_v1``.

    Never raises and never mutates an existing namespace's foreign keys:
    sealed attempts are merged per ordinal.  The attempt ``litellm_call_id``
    must equal the owning row's call ID for the history validator, so only
    attempts whose call ID matches are published.
    """

    try:
        if not isinstance(metadata, dict):
            return
        store = _sealed_attempts(request)
        if not store:
            return
        logical_namespace = _logical_namespace(request)
        if logical_namespace is None:
            # Without a resolvable logical scope the history validator would
            # reject and strip the whole namespace; fail closed instead.
            return
        owning_call_id = _safe_id(litellm_call_id)
        if owning_call_id is None:
            return
        attempts = {}
        for ordinal, entry in sorted(store.items()):
            if not isinstance(entry, dict) or entry.get("litellm_call_id") != owning_call_id:
                continue
            # A copy drops the process token. Mark the published dict again.
            # Durable validation removes that token before JSON or the database.
            published = {key: value for key, value in entry.items() if key != "_pc16_attempt_token"}
            mark_pc16_server_sealed_attempt(published)
            attempts[str(ordinal)] = published
        if not attempts:
            return
        namespace = metadata.get(CODEX_PROMPT_CACHE_METADATA_KEY)
        client_attempts = namespace.get("attempts") if isinstance(namespace, dict) else None
        # Client logical_request_id, canonical_session_id, and other namespace
        # fields must not replace the server logical scope or its retry bindings.
        namespace = {
            **logical_namespace,
            "attempts": client_attempts if isinstance(client_attempts, dict) else {},
        }
        metadata[CODEX_PROMPT_CACHE_METADATA_KEY] = namespace
        existing_attempts = namespace.get("attempts")
        if not isinstance(existing_attempts, dict):
            existing_attempts = {}
        existing_attempts.update(attempts)
        namespace["attempts"] = existing_attempts
    except Exception:  # noqa: BLE001
        return


def _logical_namespace(request: Request) -> dict[str, Any] | None:
    """Return the frozen logical namespace fields, or ``None`` when unresolvable.

    The history validator requires ``canonical_session_id``; an
    unauthenticated or sessionless route cannot form a valid namespace, so
    publication fails closed rather than emitting one persistence would
    strip.
    """

    try:
        from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
            codex_prompt_cache_transport as transport,
        )

        getter = getattr(transport, "get_logical_prompt_cache_context", None)
        if not callable(getter):
            return None
        context = getter(request)
        if context is None:
            return None
        to_namespace = getattr(context, "to_namespace_mapping", None)
        namespace = to_namespace() if callable(to_namespace) else None
        if not isinstance(namespace, Mapping):
            return None
        namespace = dict(namespace)
        namespace.pop("attempts", None)
        namespace.pop("conflicts", None)
        if not namespace.get("canonical_session_id"):
            return None
        return namespace
    except Exception:  # noqa: BLE001
        return None


def _pending_store(request: Request) -> dict[int, dict[str, Any]]:
    """Request-local pending native evidence captured before sealing."""

    state = _request_state(request)
    if state is None:
        return {}
    store = getattr(state, _PENDING_EVIDENCE_STATE_KEY, None)
    if not isinstance(store, dict):
        store = {}
        setattr(state, _PENDING_EVIDENCE_STATE_KEY, store)
    return store


_PENDING_EVIDENCE_STATE_KEY = "_aawm_codex_prompt_cache_pending_evidence"


def record_native_response_headers(
    request: Request,
    *,
    response: Any,
    ordinal: int,
) -> None:
    """Capture allowlisted upstream request IDs at the response-return seam.

    Headers are projected once per ordinal.  The captured projection is
    merged with any body evidence already captured for the same ordinal so
    the sealed entry carries both.  Never raises.
    """

    try:
        if not isinstance(ordinal, int) or isinstance(ordinal, bool):
            return
        store = _pending_store(request)
        request_id, request_id_source = _upstream_request_id(response)
        headers = _ResponseHeaderCarrier(request_id=request_id, request_id_source=request_id_source)
        existing = store.get(ordinal)
        if isinstance(existing, dict):
            existing["headers"] = headers
            return
        store[ordinal] = {"headers": headers, "body": None}
    except Exception:  # noqa: BLE001
        return


@dataclass(frozen=True)
class _ResponseHeaderCarrier:
    request_id: str | None
    request_id_source: str | None


def record_native_response_body(
    request: Request,
    *,
    decoded_payload: Any,
    ordinal: int | None = None,
    observed_at_utc: str | None = None,
) -> None:
    """Capture native body evidence (ID, usage, diagnostic) before discard/rewrite.

    ``ordinal`` defaults to the current reservation ordinal on request state.
    The native observation time is captured once and never replaced.  Never
    raises.
    """

    try:
        if ordinal is None:
            state = _request_state(request)
            ordinal = getattr(state, "aawm_openai_send_ledger_ordinal", None)
        if not isinstance(ordinal, int) or isinstance(ordinal, bool):
            return
        if ordinal in _sealed_attempts(request):
            # First-terminal-wins: once sealed, a later observation (delayed
            # delivery, a re-read, a finalizer) can never attach new evidence.
            return
        store = _pending_store(request)
        existing = store.get(ordinal)
        if not isinstance(existing, dict):
            existing = {"headers": None, "body": None}
        if existing.get("body") is not None:
            # First observation wins; never replace captured native evidence.
            return
        observed_at = observed_at_utc or _utc_now()
        projection = project_native_response(
            decoded_payload=decoded_payload,
            observed_at_utc=observed_at,
        )
        existing["body"] = projection
        store[ordinal] = existing
    except Exception:  # noqa: BLE001
        return


def take_native_response_projection(
    request: Request,
    *,
    ordinal: int,
) -> NativeResponseProjection | None:
    """Merge captured header and body evidence for ``ordinal`` into one projection.

    Consumes the pending evidence so a later terminal path cannot replace
    it.  Never raises.
    """

    try:
        if not isinstance(ordinal, int) or isinstance(ordinal, bool):
            return None
        store = _pending_store(request)
        pending = store.pop(ordinal, None)
        if not isinstance(pending, dict):
            return None
        headers = pending.get("headers")
        body: NativeResponseProjection | None = pending.get("body")
        request_id = getattr(headers, "request_id", None)
        request_id_source = getattr(headers, "request_id_source", None)
        if body is None:
            return NativeResponseProjection(
                upstream_request_id=request_id,
                upstream_request_id_source=request_id_source,
            )
        return replace(
            body,
            upstream_request_id=request_id or body.upstream_request_id,
            upstream_request_id_source=(request_id_source or body.upstream_request_id_source),
        )
    except Exception:  # noqa: BLE001
        return None
