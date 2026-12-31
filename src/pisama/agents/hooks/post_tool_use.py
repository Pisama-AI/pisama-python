"""PostToolUse hook implementation."""

import logging
from typing import Any, Optional

from ..._safe import quietly
from ..bridge import DetectionBridge, get_bridge
from ..types import HookContext, HookInput

logger = logging.getLogger(__name__)


def _recovery_output(message: Optional[str], input_data: HookInput) -> dict[str, Any]:
    """Show guidance to the user (``systemMessage``) and the model (``additionalContext``)."""
    if not message:
        return {}
    return {
        "hookSpecificOutput": {
            "hookEventName": input_data.get("hook_event_name", "PostToolUse"),
            "additionalContext": message,
        },
        "systemMessage": message,
    }


async def post_tool_use_hook(
    input_data: HookInput,
    tool_use_id: Optional[str],
    context: HookContext,
) -> dict[str, Any]:
    """PostToolUse hook for failure capture and recovery.

    Register it for PostToolUseFailure too: the SDK reports a tool that failed there, and
    not in PostToolUse. The hook is called after each tool execution and can:
    - Capture trace data for analysis
    - Give the model recovery guidance via additionalContext

    Args:
        input_data: Contains tool_name, tool_input, tool_response, session_id
        tool_use_id: Unique identifier for this tool invocation
        context: Hook context with signal

    Returns:
        Hook output dict with recovery message if needed

    Example:
        from pisama.agents.hooks import post_tool_use_hook

        # Register with Claude Agent SDK
        options = ClaudeAgentOptions(
            hooks={
                "PostToolUse": [HookMatcher(hooks=[post_tool_use_hook])],
                "PostToolUseFailure": [HookMatcher(hooks=[post_tool_use_hook])],
            }
        )
    """
    if not tool_use_id:
        logger.debug("PostToolUse called without tool_use_id, skipping")
        return {}

    try:
        result = await get_bridge().analyze_post_tool(input_data, tool_use_id)

        return _recovery_output(result.system_message, input_data)

    except Exception as e:
        logger.error(f"PostToolUse hook error: {e}", exc_info=True)
        return {}


class PostToolUseHook:
    """Class-based PostToolUse hook with configuration.

    Use this when you need more control over the hook behavior,
    such as custom bridge configuration or disabling recovery messages.

    Example:
        from pisama.agents.hooks import PostToolUseHook
        from pisama.agents import DetectionBridge

        # Create hook with custom bridge
        hook = PostToolUseHook(bridge=my_bridge, inject_recovery=True)

        # Register with agent
        options = ClaudeAgentOptions(hooks={"PostToolUse": [HookMatcher(hooks=[hook])]})
    """

    def __init__(
        self,
        bridge: Optional[DetectionBridge] = None,
        inject_recovery: bool = True,
    ) -> None:
        """Initialize the hook.

        Args:
            bridge: Custom detection bridge (defaults to global)
            inject_recovery: If True, inject recovery messages on issues
        """
        self.bridge = bridge or quietly(get_bridge)
        self.inject_recovery = inject_recovery

    async def __call__(
        self,
        input_data: HookInput,
        tool_use_id: Optional[str],
        context: HookContext,
    ) -> dict[str, Any]:
        """Handle PostToolUse event.

        Args:
            input_data: Hook input data
            tool_use_id: Tool use identifier
            context: Hook context

        Returns:
            Hook output dict
        """
        if not tool_use_id:
            return {}

        try:
            result = await (self.bridge or get_bridge()).analyze_post_tool(input_data, tool_use_id)

            message = result.system_message if self.inject_recovery else None
            return _recovery_output(message, input_data)
        except Exception as e:
            logger.error(f"PostToolUse error: {e}")
            return {}
