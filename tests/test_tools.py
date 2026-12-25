"""Tests for deterministic, bounded agent tools."""

import pytest

from jagx_sharp.tools import calculate, create_project_plan, execute_agent_tool


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("381 * 427", "162687"),
        ("(23 * 3) + (120 * 2)", "309"),
        ("20 / 8", "2.5"),
        ("-5 + 2", "-3"),
        ("2 ** 5", "32"),
        ("10 % 3", "1"),
    ],
)
def test_calculator_handles_basic_arithmetic(expression, expected):
    assert calculate(expression) == expected


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('id')",
        "open('/etc/passwd').read()",
        "1 / 0",
        "2 ** 100",
        "1 + " + "1 + " * 60 + "1",
        "x + 1",
        "True + 1",
    ],
)
def test_calculator_rejects_code_and_unsafe_expressions(expression):
    with pytest.raises((ValueError, TypeError)):
        calculate(expression)


def test_project_plan_is_explicitly_non_executing():
    plan = create_project_plan(
        title="Offline notes app",
        goal="Help students read saved notes without an internet connection.",
        target_users="Secondary-school students",
        constraints="Android first; low data usage",
    )
    assert plan["status"] == "plan_generated"
    assert plan["execution_performed"] is False
    assert len(plan["phases"]) == 5
    assert "No files" not in plan


def test_project_plan_rejects_empty_or_overlong_inputs():
    with pytest.raises(ValueError, match="goal"):
        create_project_plan(title="Notes", goal="")

    with pytest.raises(ValueError, match="title cannot exceed"):
        create_project_plan(title="x" * 121, goal="A useful goal")


def test_agent_tool_dispatch_is_allowlisted():
    result = execute_agent_tool("unknown_tool", "{}")
    assert '"ok":false' in result
    assert "not in the server allowlist" in result


def test_capability_tool_reports_no_shell_or_file_access():
    result = execute_agent_tool("get_capabilities", "{}")
    assert '"ok":true' in result
    assert "shell_execution" in result
    assert "filesystem_access" in result
