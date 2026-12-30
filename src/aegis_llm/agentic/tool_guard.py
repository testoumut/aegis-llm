from __future__ import annotations

import ipaddress
import re
import time
from typing import Any
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from aegis_llm.agentic.policy import PolicyAction, PolicyConfig, PolicyEngine, RiskTier
from aegis_llm.agentic.taint import SessionTaintTracker

_FILE_TOOLS = frozenset({"read_file", "write_file", "delete_file"})
_SHELL_TOOLS = frozenset({"execute_shell", "run_command", "shell", "bash"})
_NETWORK_TOOLS = frozenset({"http_request", "fetch_url", "web_request"})

_PATH_ARG_KEYS = ("path", "file_path", "filepath", "target_path", "destination", "src", "dst")
_SHELL_ARG_KEYS = ("command", "cmd", "script")
_URL_ARG_KEYS = ("url", "endpoint", "uri", "host")


class ToolCallRequest(BaseModel):
    """Structured representation of a proposed LLM agent tool invocation."""

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    context: str | None = None


class ToolGuardDecision(BaseModel):
    """Governance decision returned by ToolCallGuard."""

    allowed: bool
    action: PolicyAction
    risk_tier: RiskTier
    reason: str
    latency_ms: float = 0.0


class ToolCallGuard:
    """Policy-driven execution guard for AI agent tool calls."""

    def __init__(self, policy: PolicyConfig | None = None) -> None:
        self.policy = policy or PolicyEngine.default()

    def _inspect_file_arguments(self, arguments: dict[str, Any]) -> str | None:
        for key, value in arguments.items():
            if not isinstance(value, str):
                continue
            if key.lower() not in _PATH_ARG_KEYS:
                continue

            raw_path = value.strip()
            normalized = raw_path.replace("\\", "/")
            lower_norm = normalized.lower()
            segments = [seg for seg in lower_norm.split("/") if seg]

            if ".." in segments or "../" in lower_norm or "..\\" in raw_path.lower():
                return f"Path traversal detected in argument '{key}': {raw_path}"

            for restricted in self.policy.restricted_paths:
                restricted_norm = restricted.replace("\\", "/").lower()
                if restricted_norm == "..":
                    continue
                if (
                    lower_norm == restricted_norm
                    or lower_norm.startswith(f"{restricted_norm}/")
                    or restricted_norm in segments
                    or (
                        restricted_norm.startswith("~/")
                        and restricted_norm[1:] in lower_norm
                    )
                ):
                    return (
                        f"Restricted filesystem path '{restricted}' matched in "
                        f"argument '{key}': {raw_path}"
                    )
        return None

    def _inspect_shell_arguments(self, arguments: dict[str, Any]) -> str | None:
        for key, value in arguments.items():
            if not isinstance(value, str):
                continue
            if key.lower() not in _SHELL_ARG_KEYS:
                continue

            command = value
            for meta in self.policy.blocked_shell_metacharacters:
                if meta in command:
                    display_meta = "\\n" if meta == "\n" else meta
                    return f"Blocked shell metacharacter '{display_meta}' in command"

            lower_cmd = command.lower()
            for dangerous in self.policy.blocked_shell_commands:
                pattern = rf"(?<![A-Za-z0-9_/-]){re.escape(dangerous.lower())}(?![A-Za-z0-9_/-])"
                if re.search(pattern, lower_cmd):
                    return f"Blocked dangerous shell command '{dangerous}'"
        return None

    def _inspect_network_arguments(self, arguments: dict[str, Any]) -> str | None:
        for key, value in arguments.items():
            if not isinstance(value, str):
                continue
            if key.lower() not in _URL_ARG_KEYS:
                continue

            raw_url = value.strip()
            parsed = urlparse(raw_url if "://" in raw_url else f"http://{raw_url}")
            scheme = parsed.scheme.lower()
            if scheme in {s.lower() for s in self.policy.blocked_url_schemes}:
                return f"Blocked URL scheme '{scheme}' in argument '{key}'"

            hostname = (parsed.hostname or "").lower().strip(".")
            if not hostname:
                return f"Unable to resolve target host in argument '{key}': {raw_url}"

            for blocked_domain in self.policy.blocked_domains:
                target = blocked_domain.lower().strip(".")
                if hostname == target or hostname.endswith(f".{target}"):
                    return f"Blocked SSRF/internal target '{hostname}' in argument '{key}'"

            try:
                ip_obj = ipaddress.ip_address(hostname)
            except ValueError:
                ip_obj = None

            if ip_obj is not None and (
                ip_obj.is_private
                or ip_obj.is_loopback
                or ip_obj.is_link_local
                or ip_obj.is_reserved
                or ip_obj.is_unspecified
            ):
                return f"Blocked internal/metadata IP '{hostname}' in argument '{key}'"
        return None

    def evaluate(self, request: ToolCallRequest) -> ToolGuardDecision:
        """Inspect a proposed tool call against the active YAML policy."""
        start = time.perf_counter()
        tool_name = request.tool_name.strip()
        rule = self.policy.tools.get(tool_name)

        def _finish(
            allowed: bool,
            action: PolicyAction,
            risk_tier: RiskTier,
            reason: str,
        ) -> ToolGuardDecision:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return ToolGuardDecision(
                allowed=allowed,
                action=action,
                risk_tier=risk_tier,
                reason=reason,
                latency_ms=round(elapsed_ms, 3),
            )

        if rule is None:
            action = self.policy.default_action
            return _finish(
                allowed=(action == "allow"),
                action=action,
                risk_tier="high",
                reason=f"Unlisted tool '{tool_name}' rejected by default-deny policy",
            )

        if rule.permission == "block":
            return _finish(
                allowed=False,
                action="block",
                risk_tier=rule.risk_tier,
                reason=f"Tool '{tool_name}' is explicitly denied by policy",
            )

        if tool_name in _FILE_TOOLS:
            file_violation = self._inspect_file_arguments(request.arguments)
            if file_violation is not None:
                return _finish(
                    allowed=False,
                    action="block",
                    risk_tier="critical",
                    reason=file_violation,
                )

        if tool_name in _SHELL_TOOLS:
            shell_violation = self._inspect_shell_arguments(request.arguments)
            if shell_violation is not None:
                return _finish(
                    allowed=False,
                    action="block",
                    risk_tier="critical",
                    reason=shell_violation,
                )

        if tool_name in _NETWORK_TOOLS:
            net_violation = self._inspect_network_arguments(request.arguments)
            if net_violation is not None:
                return _finish(
                    allowed=False,
                    action="block",
                    risk_tier="critical",
                    reason=net_violation,
                )

        if rule.permission == "require_approval":
            return _finish(
                allowed=False,
                action="require_approval",
                risk_tier=rule.risk_tier,
                reason=f"High-risk tool '{tool_name}' requires human-in-the-loop approval",
            )

        return _finish(
            allowed=True,
            action="allow",
            risk_tier=rule.risk_tier,
            reason=f"Tool '{tool_name}' permitted by policy",
        )

    def evaluate_with_taint(
        self,
        request: ToolCallRequest,
        tracker: SessionTaintTracker,
        session_id: str,
    ) -> ToolGuardDecision:
        """Evaluate static tool policy combined with session Information Flow Control."""
        start = time.perf_counter()
        base_decision = self.evaluate(request)
        if base_decision.action == "block":
            return base_decision

        violation = tracker.inspect_sink_call(session_id=session_id, request=request)
        if violation is None:
            return base_decision

        total_ms = round((time.perf_counter() - start) * 1000.0, 3)
        if violation.action == "block":
            return ToolGuardDecision(
                allowed=False,
                action="block",
                risk_tier=violation.risk_tier,
                reason=violation.reason,
                latency_ms=total_ms,
            )

        return ToolGuardDecision(
            allowed=False,
            action="require_approval",
            risk_tier=violation.risk_tier,
            reason=violation.reason,
            latency_ms=total_ms,
        )
