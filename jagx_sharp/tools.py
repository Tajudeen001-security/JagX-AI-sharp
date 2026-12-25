"""Strictly allowlisted tools for JagX AI Sharp's bounded agent mode.

These tools do not access files, networks, shells, credentials, accounts, or devices.
They are deterministic helpers that return data to the model for a final response.
"""

from __future__ import annotations

import ast
import json
import operator
from decimal import Decimal, DecimalException, localcontext
from typing import Any


MAX_EXPRESSION_LENGTH = 200
MAX_AST_NODES = 50
MAX_AST_DEPTH = 16
MAX_ABSOLUTE_RESULT = Decimal("1e50")
MAX_AGENT_TOOL_CALLS = 3
MAX_AGENT_ROUNDS = 4


def _decimal(value: ast.Constant) -> Decimal:
    if isinstance(value.value, bool) or not isinstance(value.value, (int, float)):
        raise ValueError("Only numeric literals are allowed.")
    if isinstance(value.value, float):
        return Decimal(str(value.value))
    return Decimal(value.value)


def _evaluate_node(node: ast.AST, depth: int = 0) -> Decimal:
    if depth > MAX_AST_DEPTH:
        raise ValueError("Expression is too deeply nested.")

    if isinstance(node, ast.Expression):
        return _evaluate_node(node.body, depth + 1)
    if isinstance(node, ast.Constant):
        return _decimal(node)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _evaluate_node(node.operand, depth + 1)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp):
        left = _evaluate_node(node.left, depth + 1)
        right = _evaluate_node(node.right, depth + 1)
        operations = {
            ast.Add: operator.add,
            ast.Sub: operator.sub,
            ast.Mult: operator.mul,
            ast.Div: operator.truediv,
            ast.FloorDiv: operator.floordiv,
            ast.Mod: operator.mod,
        }
        operation = operations.get(type(node.op))
        if operation:
            return operation(left, right)
        if isinstance(node.op, ast.Pow):
            if right != right.to_integral_value() or abs(right) > 12:
                raise ValueError("Exponents must be whole numbers between -12 and 12.")
            if abs(left) > 1_000_000:
                raise ValueError("Base is too large for exponentiation.")
            return left ** int(right)
    raise ValueError("Only numbers, parentheses, and + - * / // % ** are allowed.")


def calculate(expression: str) -> str:
    """Evaluate a small arithmetic expression without eval or external access."""
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("Provide a non-empty arithmetic expression.")
    expression = expression.strip()
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise ValueError(f"Expression cannot exceed {MAX_EXPRESSION_LENGTH} characters.")

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError("Expression is not valid arithmetic.") from exc

    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_AST_NODES:
        raise ValueError("Expression is too complex.")

    try:
        with localcontext() as context:
            context.prec = 28
            result = _evaluate_node(tree)
    except (DecimalException, OverflowError, ZeroDivisionError) as exc:
        raise ValueError("Expression could not be calculated (check division and number size).") from exc

    if not result.is_finite() or abs(result) > MAX_ABSOLUTE_RESULT:
        raise ValueError("Result is outside the permitted calculation range.")

    rendered = format(result.normalize(), "f")
    if "." in rendered:
        rendered = rendered.rstrip("0").rstrip(".")
    return rendered or "0"


def create_project_plan(
    title: str,
    goal: str,
    target_users: str = "Not specified",
    constraints: str = "Not specified",
) -> dict[str, Any]:
    """Create a deterministic, non-executing project-plan scaffold."""
    values = {
        "title": title,
        "goal": goal,
        "target_users": target_users,
        "constraints": constraints,
    }
    limits = {"title": 120, "goal": 1000, "target_users": 300, "constraints": 500}
    for key, value in values.items():
        if not isinstance(value, str) or not value.strip():
            if key in {"target_users", "constraints"}:
                values[key] = "Not specified"
                continue
            raise ValueError(f"{key} must be a non-empty string.")
        if len(value) > limits[key]:
            raise ValueError(f"{key} cannot exceed {limits[key]} characters.")
        values[key] = value.strip()

    return {
        "status": "plan_generated",
        "execution_performed": False,
        "title": values["title"],
        "goal": values["goal"],
        "target_users": values["target_users"],
        "constraints": values["constraints"],
        "phases": [
            {
                "phase": "1. Discover and define",
                "deliverables": [
                    "User and stakeholder needs",
                    "Functional and non-functional requirements",
                    "Scope, assumptions, dependencies, and risk register",
                    "Measurable acceptance criteria",
                ],
            },
            {
                "phase": "2. Design",
                "deliverables": [
                    "System architecture and component boundaries",
                    "Data, security, privacy, and accessibility design",
                    "Prototype and interface specification",
                ],
            },
            {
                "phase": "3. Build a minimum useful version",
                "deliverables": [
                    "Small end-to-end vertical slice",
                    "Input validation, error handling, and observability",
                    "Unit and integration tests",
                ],
            },
            {
                "phase": "4. Verify",
                "deliverables": [
                    "Functional, security, performance, and usability tests",
                    "Acceptance review against the original requirements",
                    "Known limitations and rollback plan",
                ],
            },
            {
                "phase": "5. Release and improve",
                "deliverables": [
                    "Staged release and monitoring plan",
                    "User feedback and incident process",
                    "Prioritized improvement backlog",
                ],
            },
        ],
        "next_action": "Review requirements and acceptance criteria with the intended users.",
    }


def agent_tool_schemas() -> list[dict[str, Any]]:
    """The complete allowlist exposed to the model."""
    return [
        {
            "type": "function",
            "name": "calculator",
            "description": (
                "Calculate a basic arithmetic expression using numbers, parentheses, and "
                "+ - * / // % **. Does not execute Python or call external services."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "A short arithmetic expression, for example (381 * 427).",
                    }
                },
                "required": ["expression"],
                "additionalProperties": False,
            },
            "strict": True,
        },
        {
            "type": "function",
            "name": "project_plan",
            "description": (
                "Generate a structured, non-executing project-plan scaffold. It does not create "
                "files, deploy software, or change any system."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "goal": {"type": "string"},
                    "target_users": {"type": "string"},
                    "constraints": {"type": "string"},
                },
                "required": ["title", "goal"],
                "additionalProperties": False,
            },
            "strict": True,
        },
        {
            "type": "function",
            "name": "get_capabilities",
            "description": "Return the exact allowlisted agent-tool capabilities and limitations.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
            "strict": True,
        },
    ]


def execute_agent_tool(name: str, arguments: str) -> str:
    """Execute one approved deterministic tool; return JSON output or a safe error."""
    try:
        parsed = json.loads(arguments)
    except (TypeError, json.JSONDecodeError):
        return json.dumps({"ok": False, "error": "Tool arguments must be valid JSON."})

    if not isinstance(parsed, dict):
        return json.dumps({"ok": False, "error": "Tool arguments must be a JSON object."})

    try:
        if name == "calculator":
            if set(parsed) != {"expression"}:
                raise ValueError("calculator accepts only the expression argument.")
            result = calculate(parsed["expression"])
            payload: dict[str, Any] = {
                "ok": True,
                "tool": "calculator",
                "expression": parsed["expression"],
                "result": result,
            }
        elif name == "project_plan":
            extra = set(parsed) - {"title", "goal", "target_users", "constraints"}
            if extra or not {"title", "goal"}.issubset(parsed):
                raise ValueError("project_plan requires title and goal; other fields are optional.")
            payload = {"ok": True, "tool": "project_plan", **create_project_plan(**parsed)}
        elif name == "get_capabilities":
            if parsed:
                raise ValueError("get_capabilities takes no arguments.")
            payload = {
                "ok": True,
                "tool": "get_capabilities",
                "available_tools": ["calculator", "project_plan", "get_capabilities"],
                "not_available": [
                    "filesystem_access",
                    "shell_execution",
                    "web_browsing",
                    "deployment",
                    "account_or_payment_actions",
                    "device_or_robot_control",
                ],
            }
        else:
            payload = {
                "ok": False,
                "error": "Tool is not in the server allowlist.",
                "tool": name[:80],
            }
    except (ValueError, TypeError, DecimalException, OverflowError, ZeroDivisionError) as exc:
        payload = {"ok": False, "tool": name[:80], "error": str(exc)[:300]}

    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
