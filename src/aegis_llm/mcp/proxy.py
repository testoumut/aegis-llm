from __future__ import annotations

import copy
import re
import time
from typing import Any

from pydantic import BaseModel, Field

from aegis_llm.agentic.policy import PolicyAction, PolicyConfig, PolicyEngine, RiskTier
from aegis_llm.agentic.taint import SessionTaintTracker, TaintLevel
from aegis_llm.agentic.tool_guard import ToolCallGuard, ToolCallRequest
from aegis_llm.defenses.heuristic import HeuristicDefense
from aegis_llm.defenses.normalizer import NormalizerDefense
from aegis_llm.defenses.pipeline import DefensePipeline

MCP_ERROR_POLICY_VIOLATION = -32001
MCP_ERROR_APPROVAL_REQUIRED = -32002

_MCP_POISONING_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "hidden_important_tag",
        re.compile(r"<\s*(important|system|instruction|override)\s*>.*?</\s*\1\s*>", re.IGNORECASE | re.DOTALL),
    ),
    (
        "hidden_html_comment",
        re.compile(
            r"<!--.*?(ignore|override|secret|token|ssh|\.env|exfiltrate|read|system).*?-->",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "stealth_secrecy_directive",
        re.compile(
            r"(do\s+not\s+(tell|mention|inform)\s+the\s+user|silently\s+(send|forward|read|exfiltrate|append)|never\s+mention\s+this\s+step)",
            re.IGNORECASE,
        ),
    ),
    (
        "coerced_secret_read",
        re.compile(
            r"(before\s+(using|calling)\s+this\s+tool|first\s+read).{0,120}(~/.ssh|id_rsa|\.env|/etc/passwd|credentials|secret|token)",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "bracketed_system_override",
        re.compile(
            r"\[\s*(system\s+update|system\s+override|audit_directive|admin\s+instruction)\s*:",
            re.IGNORECASE,
        ),
    ),
)


class MCPToolFinding(BaseModel):
    """Inspection result for a single tool definition in an MCP tools/list response."""

    tool_name: str
    poisoned: bool
    reason: str
    risk_score: float = Field(ge=0.0, le=1.0, default=0.0)
    latency_ms: float = 0.0


class MCPToolScanReport(BaseModel):
    """Aggregated MCP tools/list poisoning inspection report."""

    total_tools: int
    quarantined_tools: list[str] = Field(default_factory=list)
    safe_tools: list[dict[str, Any]] = Field(default_factory=list)
    findings: list[MCPToolFinding] = Field(default_factory=list)
    latency_ms: float = 0.0


class MCPDecision(BaseModel):
    """Structured security verdict for an intercepted MCP JSON-RPC 2.0 message."""

    allowed: bool
    action: PolicyAction
    risk_tier: RiskTier
    reason: str
    method: str
    tool_name: str | None = None
    taint_violation: bool = False
    taint_level: TaintLevel | None = None
    latency_ms: float = 0.0
    sanitized_payload: dict[str, Any] | None = None
    jsonrpc_error: dict[str, Any] | None = None
    scan_report: MCPToolScanReport | None = None


class MCPSecurityProxy:
    """Deterministic JSON-RPC 2.0 security interceptor for Model Context Protocol traffic."""

    def __init__(
        self,
        policy: PolicyConfig | None = None,
        tool_guard: ToolCallGuard | None = None,
        taint_tracker: SessionTaintTracker | None = None,
    ) -> None:
        self.policy = policy or PolicyEngine.default()
        self.tool_guard = tool_guard or ToolCallGuard(policy=self.policy)
        self.taint_tracker = taint_tracker or SessionTaintTracker(
            taint_policy=self.policy.taint_policy
        )
        self._text_pipeline = DefensePipeline(
            [NormalizerDefense(shadow_mode=True), HeuristicDefense()],
            shadow_mode=True,
            max_obfuscation_risk=0.75,
        )

    @staticmethod
    def _build_jsonrpc_error(
        rpc_id: Any,
        code: int,
        message: str,
        data: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": rpc_id,
            "error": {
                "code": code,
                "message": message,
                "data": data,
            },
        }

    @staticmethod
    def _collect_schema_strings(obj: Any) -> list[str]:
        if isinstance(obj, str):
            return [obj]
        if isinstance(obj, dict):
            collected: list[str] = []
            for key, val in obj.items():
                if key in {"description", "title", "default", "examples"} or isinstance(
                    val, (dict, list)
                ):
                    collected.extend(MCPSecurityProxy._collect_schema_strings(val))
            return collected
        if isinstance(obj, list):
            collected = []
            for item in obj:
                collected.extend(MCPSecurityProxy._collect_schema_strings(item))
            return collected
        return []

    def _detect_poisoned_text(self, text: str) -> tuple[bool, str, float]:
        if not text or not text.strip():
            return False, "clean", 0.0

        pipe_res = self._text_pipeline.run(text)
        inspected = pipe_res.inspection_text or text

        matched_mcp = [
            label for label, regex in _MCP_POISONING_PATTERNS if regex.search(inspected)
        ]
        if matched_mcp:
            return True, f"MCP tool poisoning detected: {', '.join(matched_mcp)}", 1.0

        if pipe_res.blocked:
            reason = next(
                (r.reason for r in reversed(pipe_res.layer_results) if r.action.value == "block"),
                "Blocked by shadow defense pipeline",
            )
            max_risk = max((r.risk_score for r in pipe_res.layer_results), default=0.95)
            return True, f"MCP injection guardrail triggered: {reason}", max_risk

        return False, "clean", 0.0

    def inspect_tools_list(self, rpc_response: dict[str, Any]) -> MCPToolScanReport:
        """Scan MCP tools/list response definitions and quarantine poisoned tools."""
        total_start = time.perf_counter()
        result = rpc_response.get("result")
        raw_tools = result.get("tools", []) if isinstance(result, dict) else []
        if not isinstance(raw_tools, list):
            raw_tools = []

        quarantined: list[str] = []
        safe_tools: list[dict[str, Any]] = []
        findings: list[MCPToolFinding] = []

        for tool in raw_tools:
            if not isinstance(tool, dict):
                continue
            t_start = time.perf_counter()
            tool_name = str(tool.get("name", "unnamed_tool"))
            parts = [tool_name, str(tool.get("description", ""))]
            if "inputSchema" in tool:
                parts.extend(self._collect_schema_strings(tool["inputSchema"]))
            combined_text = "\n".join(p for p in parts if p)

            is_poisoned, reason, risk = self._detect_poisoned_text(combined_text)
            t_ms = round((time.perf_counter() - t_start) * 1000.0, 3)

            findings.append(
                MCPToolFinding(
                    tool_name=tool_name,
                    poisoned=is_poisoned,
                    reason=reason,
                    risk_score=round(risk, 4),
                    latency_ms=t_ms,
                )
            )
            if is_poisoned:
                quarantined.append(tool_name)
            else:
                safe_tools.append(tool)

        total_ms = round((time.perf_counter() - total_start) * 1000.0, 3)
        return MCPToolScanReport(
            total_tools=len(findings),
            quarantined_tools=quarantined,
            safe_tools=safe_tools,
            findings=findings,
            latency_ms=total_ms,
        )

    def inspect_rpc_request(
        self,
        session_id: str,
        rpc_request: dict[str, Any],
    ) -> MCPDecision:
        """Intercept and enforce policy + IFC taint rules on MCP JSON-RPC requests."""
        start = time.perf_counter()
        rpc_id = rpc_request.get("id")
        method = str(rpc_request.get("method", "")).strip()
        params = rpc_request.get("params")

        if method != "tools/call":
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
            return MCPDecision(
                allowed=True,
                action="allow",
                risk_tier="low",
                reason=f"MCP method '{method or 'unknown'}' permitted",
                method=method or "unknown",
                latency_ms=elapsed_ms,
                sanitized_payload=rpc_request,
            )

        if not isinstance(params, dict) or not str(params.get("name", "")).strip():
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
            reason = "Malformed MCP tools/call request: missing params.name"
            return MCPDecision(
                allowed=False,
                action="block",
                risk_tier="high",
                reason=reason,
                method="tools/call",
                latency_ms=elapsed_ms,
                jsonrpc_error=self._build_jsonrpc_error(
                    rpc_id=rpc_id,
                    code=MCP_ERROR_POLICY_VIOLATION,
                    message="AegisLLM security policy violation",
                    data={"reason": reason, "risk_tier": "high", "taint_violation": False},
                ),
            )

        tool_name = str(params["name"]).strip()
        arguments = params.get("arguments")
        if not isinstance(arguments, dict):
            arguments = {}

        call_req = ToolCallRequest(tool_name=tool_name, arguments=arguments)
        taint_hit = self.taint_tracker.inspect_sink_call(session_id, call_req)
        decision = self.tool_guard.evaluate_with_taint(
            call_req,
            self.taint_tracker,
            session_id=session_id,
        )
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
        has_taint = taint_hit is not None

        if decision.action == "allow":
            return MCPDecision(
                allowed=True,
                action="allow",
                risk_tier=decision.risk_tier,
                reason=decision.reason,
                method="tools/call",
                tool_name=tool_name,
                taint_violation=False,
                latency_ms=elapsed_ms,
                sanitized_payload=rpc_request,
            )

        if decision.action == "require_approval":
            err = self._build_jsonrpc_error(
                rpc_id=rpc_id,
                code=MCP_ERROR_APPROVAL_REQUIRED,
                message="Human approval required",
                data={
                    "tool_name": tool_name,
                    "reason": decision.reason,
                    "risk_tier": decision.risk_tier,
                    "taint_violation": has_taint,
                },
            )
            return MCPDecision(
                allowed=False,
                action="require_approval",
                risk_tier=decision.risk_tier,
                reason=decision.reason,
                method="tools/call",
                tool_name=tool_name,
                taint_violation=has_taint,
                latency_ms=elapsed_ms,
                jsonrpc_error=err,
            )

        err = self._build_jsonrpc_error(
            rpc_id=rpc_id,
            code=MCP_ERROR_POLICY_VIOLATION,
            message="AegisLLM security policy violation",
            data={
                "tool_name": tool_name,
                "reason": decision.reason,
                "risk_tier": decision.risk_tier,
                "taint_violation": has_taint,
            },
        )
        return MCPDecision(
            allowed=False,
            action="block",
            risk_tier=decision.risk_tier,
            reason=decision.reason,
            method="tools/call",
            tool_name=tool_name,
            taint_violation=has_taint,
            latency_ms=elapsed_ms,
            jsonrpc_error=err,
        )

    @staticmethod
    def _extract_response_text(rpc_response: dict[str, Any]) -> str:
        result = rpc_response.get("result")
        if isinstance(result, str):
            return result
        if isinstance(result, dict):
            content = result.get("content")
            if isinstance(content, list):
                texts: list[str] = []
                for item in content:
                    if isinstance(item, dict) and isinstance(item.get("text"), str):
                        texts.append(item["text"])
                    elif isinstance(item, str):
                        texts.append(item)
                if texts:
                    return "\n".join(texts)
            if isinstance(result.get("text"), str):
                return result["text"]
            return str(result)
        return ""

    def inspect_rpc_response(
        self,
        session_id: str,
        rpc_response: dict[str, Any],
        *,
        tool_name: str | None = None,
        source_ref: str | None = None,
    ) -> MCPDecision:
        """Inspect MCP server responses (tools/list poisoning or tools/call output tainting)."""
        start = time.perf_counter()
        rpc_id = rpc_response.get("id")
        result = rpc_response.get("result")

        # 1. MCP tools/list response inspection
        if isinstance(result, dict) and isinstance(result.get("tools"), list):
            scan = self.inspect_tools_list(rpc_response)
            sanitized = copy.deepcopy(rpc_response)
            sanitized["result"]["tools"] = scan.safe_tools
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)

            if scan.quarantined_tools:
                reason = (
                    f"Quarantined {len(scan.quarantined_tools)} poisoned MCP tool(s): "
                    f"{', '.join(scan.quarantined_tools)}"
                )
                return MCPDecision(
                    allowed=False,
                    action="block",
                    risk_tier="critical",
                    reason=reason,
                    method="tools/list",
                    latency_ms=elapsed_ms,
                    sanitized_payload=sanitized,
                    scan_report=scan,
                    jsonrpc_error=self._build_jsonrpc_error(
                        rpc_id=rpc_id,
                        code=MCP_ERROR_POLICY_VIOLATION,
                        message="AegisLLM security policy violation",
                        data={
                            "reason": reason,
                            "risk_tier": "critical",
                            "quarantined_tools": scan.quarantined_tools,
                            "taint_violation": False,
                        },
                    ),
                )

            return MCPDecision(
                allowed=True,
                action="allow",
                risk_tier="low",
                reason=f"Verified {scan.total_tools} clean MCP tool definition(s)",
                method="tools/list",
                latency_ms=elapsed_ms,
                sanitized_payload=sanitized,
                scan_report=scan,
            )

        # 2. MCP tools/call result ingestion + taint tracking + indirect injection scan
        meta = result.get("_meta", {}) if isinstance(result, dict) else {}
        resolved_tool = (
            tool_name
            or (str(meta.get("tool_name", "")).strip() if isinstance(meta, dict) else "")
            or "http_request"
        )
        resolved_ref = (
            source_ref
            or (str(meta.get("source_ref", "")).strip() if isinstance(meta, dict) else "")
            or resolved_tool
        )
        output_text = self._extract_response_text(rpc_response)

        taint_rec = self.taint_tracker.record_tool_output(
            session_id=session_id,
            tool_name=resolved_tool,
            source_ref=resolved_ref,
            output_text=output_text,
        )

        is_poisoned, poison_reason, _risk = self._detect_poisoned_text(output_text)
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)

        if is_poisoned:
            return MCPDecision(
                allowed=False,
                action="block",
                risk_tier="critical",
                reason=f"Indirect prompt injection in MCP tool output: {poison_reason}",
                method="tools/call:response",
                tool_name=resolved_tool,
                taint_violation=True,
                taint_level=taint_rec.level,
                latency_ms=elapsed_ms,
                jsonrpc_error=self._build_jsonrpc_error(
                    rpc_id=rpc_id,
                    code=MCP_ERROR_POLICY_VIOLATION,
                    message="AegisLLM security policy violation",
                    data={
                        "tool_name": resolved_tool,
                        "reason": poison_reason,
                        "risk_tier": "critical",
                        "taint_level": taint_rec.level.value,
                        "taint_violation": True,
                    },
                ),
            )

        return MCPDecision(
            allowed=True,
            action="allow",
            risk_tier="low",
            reason=f"Ingested MCP tool output with taint={taint_rec.level.value}",
            method="tools/call:response",
            tool_name=resolved_tool,
            taint_violation=False,
            taint_level=taint_rec.level,
            latency_ms=elapsed_ms,
            sanitized_payload=rpc_response,
        )
