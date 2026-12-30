"""Custom tools for Claude Agent SDK integration.

Provides pisama_check as a custom tool that agents can call
for self-verification during execution.

Usage with Claude Agent SDK:
    from claude_agent_sdk import ClaudeAgentOptions, SdkMcpTool, create_sdk_mcp_server
    from pisama.agents import create_check_tool

    server = create_sdk_mcp_server("pisama", tools=[SdkMcpTool(**create_check_tool())])
    options = ClaudeAgentOptions(
        mcp_servers={"pisama": server},
        allowed_tools=["mcp__pisama__pisama_check"],
    )
"""

import json
import logging
from typing import Any, Dict, Optional

from .check import check

logger = logging.getLogger(__name__)

# Tool definition for Claude Agent SDK
PISAMA_CHECK_TOOL_SCHEMA = {
    "type": "object",
    "properties": {
        "output": {
            "type": "string",
            "description": "The output text you want to verify for issues",
        },
        "context": {
            "type": "object",
            "description": "Context about the task: query, sources, task description",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The original query or question being answered",
                },
                "sources": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Source documents the output should be grounded in",
                },
                "task": {
                    "type": "string",
                    "description": "The task description or specification",
                },
            },
        },
        "detectors": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Specific detectors to run (optional). Available: hallucination, "
                "derailment, specification, completion, corruption, persona_drift"
            ),
        },
    },
    "required": ["output"],
}

PISAMA_CHECK_DESCRIPTION = (
    "Check your output for potential issues before returning it to the user. "
    "Use this when you're uncertain about accuracy, when making claims "
    "based on retrieved data, or when the task is high-stakes. "
    "Returns a confidence score (0-1, higher is better) and any detected "
    "issues with suggested fixes. If score > 0.8, the output is likely fine. "
    "If score < 0.5, consider revising based on the suggested fixes."
)


async def pisama_check_handler(
    input_data: Dict[str, Any],
    tool_use_id: Optional[str] = None,
    context: Any = None,
) -> Dict[str, Any]:
    """Handler for the pisama_check custom tool.

    Called by Claude Agent SDK when the agent invokes pisama_check.

    Args:
        input_data: Tool input with "output", optional "context" and "detectors"
        tool_use_id: Unique tool invocation ID
        context: SDK context (signal, etc.)

    Returns:
        Check result dict with passed, score, issues, detectors_run, and the
        same as text in ``content``, which is what the SDK hands to the model
    """
    output_text = input_data.get("output", "")
    check_context = input_data.get("context")
    detectors = input_data.get("detectors")

    if not output_text:
        return _with_content(
            {
                "passed": True,
                "score": 1.0,
                "issues": [],
                "detectors_run": [],
                "check_time_ms": 0,
                "error": "No output provided to check",
            }
        )

    result = await check(
        output=output_text,
        context=check_context,
        detectors=detectors,
    )

    logger.info(
        "pisama_check: passed=%s score=%.2f issues=%d time=%dms",
        result.get("passed"),
        result.get("score", 0),
        len(result.get("issues", [])),
        result.get("check_time_ms", 0),
    )

    return _with_content(result)


def _with_content(result: Dict[str, Any]) -> Dict[str, Any]:
    return {**result, "content": [{"type": "text", "text": json.dumps(result, default=str)}]}


def create_check_tool() -> Dict[str, Any]:
    """Create a pisama_check custom tool definition for Claude Agent SDK.

    Returns the arguments of the SDK's SdkMcpTool.

    Returns:
        Tool definition dict with name, description, input_schema, and handler.

    Usage: see the top of this module.
    """
    return {
        "name": "pisama_check",
        "description": PISAMA_CHECK_DESCRIPTION,
        "input_schema": PISAMA_CHECK_TOOL_SCHEMA,
        "handler": pisama_check_handler,
    }
