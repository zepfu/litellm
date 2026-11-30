"""Discovery entry for the Responses Lite catalog normalizer.

pytest-classifier and pytest-testable look for ``tests/test_<stem>.py``.
The shipped cases stay at the mirrored path. This module calls those same
functions, including the ``declaration`` fixture they close over.
"""

import pytest

from tests.test_litellm.proxy.pass_through_endpoints import (
    test_codex_collaboration_dispatch as shipped,
)


@pytest.fixture
def declaration():
    return {
        "type": "additional_tools",
        "role": "developer",
        "tools": [
            {
                "type": "namespace",
                "name": "collaboration",
                "tools": [
                    {
                        "type": "function",
                        "name": "spawn_agent",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "task_name": {"type": "string"},
                                "message": {"type": "string", "encrypted": True},
                            },
                            "required": ["task_name", "message"],
                        },
                    }
                ],
            }
        ],
    }


def test_should_keep_execution_tools_after_single_collaboration_tool_update(declaration):
    shipped.test_should_keep_execution_tools_after_single_collaboration_tool_update(declaration)


def test_should_keep_execution_tools_after_stripped_metadata_tool_update(declaration):
    shipped.test_should_keep_execution_tools_after_stripped_metadata_tool_update(declaration)


def test_should_apply_stock_catalog_withdrawals_before_later_declarations(declaration):
    shipped.test_should_apply_stock_catalog_withdrawals_before_later_declarations(declaration)


def test_should_apply_stripped_metadata_withdrawals_before_later_declarations(declaration):
    shipped.test_should_apply_stripped_metadata_withdrawals_before_later_declarations(declaration)


def test_should_normalize_latest_accumulated_declaration(declaration):
    shipped.test_should_normalize_latest_accumulated_declaration(declaration)


def test_should_replace_catalog_when_developer_text_is_not_a_catalog_notice(declaration):
    shipped.test_should_replace_catalog_when_developer_text_is_not_a_catalog_notice(declaration)


def test_should_use_current_standard_tools_after_forking_responses_lite(declaration):
    shipped.test_should_use_current_standard_tools_after_forking_responses_lite(declaration)
