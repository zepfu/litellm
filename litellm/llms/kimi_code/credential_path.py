"""Canonical managed Kimi Code credential-path resolution.

Egress, OAuth refresh, and status polling share this function. It reads the
environment on every call and performs no file I/O.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

DEFAULT_KIMI_CREDENTIAL_PATH = "~/.kimi-code/credentials/kimi-code.json"
AAWM_KIMI_OAUTH_AUTH_FILE_ENV = "AAWM_KIMI_OAUTH_AUTH_FILE"
LITELLM_KIMI_OAUTH_AUTH_FILE_ENV = "LITELLM_KIMI_OAUTH_AUTH_FILE"
KIMI_CREDENTIAL_PATH_ENV_NAMES = (
    AAWM_KIMI_OAUTH_AUTH_FILE_ENV,
    LITELLM_KIMI_OAUTH_AUTH_FILE_ENV,
)
SOURCE_DEFAULT = "default"
SOURCE_EXPLICIT = "explicit"


class KimiCredentialPathConflict(ValueError):
    """Configured Kimi credential paths disagree.

    The message names the disagreeing sources only. It never includes a
    credential path or credential file contents.
    """


@dataclass(frozen=True)
class ResolvedKimiCredentialPath:
    """Expanded path and the allow-listed source that selected it."""

    path: str
    source: str


def _clean_path_value(value: Any) -> Optional[str]:
    if isinstance(value, os.PathLike):
        value = os.fspath(value)
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def _expanded_path(value: str) -> str:
    return str(Path(value).expanduser())


def resolve_kimi_credential_path(
    explicit: str | os.PathLike[str] | None = None,
    environ: Mapping[str, Any] | None = None,
) -> ResolvedKimiCredentialPath:
    """Resolve one expanded Kimi credential path before any credential I/O.

    ``AAWM_KIMI_OAUTH_AUTH_FILE`` is canonical. ``LITELLM_KIMI_OAUTH_AUTH_FILE``
    selects the same path when it is the only variable set. Both may be set
    when ``expanduser`` yields one path. With neither variable set, an
    explicit caller path selects that file and the portable default is used
    only when the caller also omits a path. An explicit path that differs
    from a configured env path raises ``KimiCredentialPathConflict`` with no
    file access.

    ``environ`` is read on every call. Passing ``None`` uses ``os.environ``.
    """

    values = os.environ if environ is None else environ
    default_path = _expanded_path(DEFAULT_KIMI_CREDENTIAL_PATH)

    configured: list[tuple[str, str]] = []
    for env_name in KIMI_CREDENTIAL_PATH_ENV_NAMES:
        cleaned = _clean_path_value(values.get(env_name))
        if cleaned is not None:
            configured.append((env_name, _expanded_path(cleaned)))

    if not configured:
        selected_path = default_path
        selected_source = SOURCE_DEFAULT
    else:
        selected_source, selected_path = configured[0]
        for source, path in configured[1:]:
            if path != selected_path:
                raise KimiCredentialPathConflict(
                    "Conflicting Kimi credential path configuration from "
                    f"{selected_source} and {source}."
                )

    explicit_value = _clean_path_value(explicit)
    if explicit_value is not None:
        explicit_path = _expanded_path(explicit_value)
        if configured and explicit_path != selected_path:
            raise KimiCredentialPathConflict(
                "Conflicting Kimi credential path configuration from "
                f"{selected_source} and {SOURCE_EXPLICIT}."
            )
        if not configured:
            selected_path = explicit_path
            selected_source = SOURCE_EXPLICIT

    logger.debug("Resolved Kimi credential path from source %s.", selected_source)
    return ResolvedKimiCredentialPath(path=selected_path, source=selected_source)
