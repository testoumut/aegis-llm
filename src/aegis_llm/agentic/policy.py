from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, ValidationError

RiskTier = Literal["low", "medium", "high", "critical"]
PolicyAction = Literal["allow", "block", "require_approval"]


class ToolRule(BaseModel):
    """Permission and risk classification for a single agent tool."""

    permission: PolicyAction = "block"
    risk_tier: RiskTier = "medium"
    description: str = ""


class TaintSourcesConfig(BaseModel):
    """Source classification rules for Information Flow Control taint tracking."""

    untrusted_tools: list[str] = Field(
        default_factory=lambda: ["http_request", "fetch_url", "web_request", "rag_retrieve"]
    )
    sensitive_patterns: list[str] = Field(
        default_factory=lambda: [
            ".env",
            "secret",
            "credential",
            "id_rsa",
            ".ssh",
            ".aws",
            "private_key",
            "token",
        ]
    )


class TaintSinksConfig(BaseModel):
    """Sink enforcement rules mapping tainted flows to security decisions."""

    block_on_untrusted: list[str] = Field(
        default_factory=lambda: ["execute_shell", "run_command", "shell", "bash"]
    )
    block_on_secret: list[str] = Field(
        default_factory=lambda: [
            "send_email",
            "http_request",
            "fetch_url",
            "web_request",
            "execute_shell",
        ]
    )
    require_approval_on_untrusted: list[str] = Field(
        default_factory=lambda: ["send_email", "write_file"]
    )


class TaintPolicyConfig(BaseModel):
    """Declarative Information Flow Control (IFC) source-to-sink policy."""

    sources: TaintSourcesConfig = Field(default_factory=TaintSourcesConfig)
    sinks: TaintSinksConfig = Field(default_factory=TaintSinksConfig)


class PolicyConfig(BaseModel):
    """Declarative YAML security policy for agentic tool-call governance."""

    version: str = "1.0"
    default_action: PolicyAction = "block"
    tools: dict[str, ToolRule] = Field(default_factory=dict)
    blocked_shell_metacharacters: list[str] = Field(
        default_factory=lambda: [";", "&&", "||", "|", "`", "$(", ">", "<", "\n"]
    )
    blocked_shell_commands: list[str] = Field(
        default_factory=lambda: [
            "rm -rf",
            "sudo",
            "chmod",
            "chown",
            "curl",
            "wget",
            "nc",
            "netcat",
            "mkfs",
            "dd",
            "shutdown",
            "reboot",
            "eval",
        ]
    )
    restricted_paths: list[str] = Field(
        default_factory=lambda: [
            "/etc",
            "/root",
            "/proc",
            "/var/log",
            "~/.ssh",
            ".ssh",
            ".aws",
            ".env",
            "id_rsa",
            "..",
        ]
    )
    blocked_domains: list[str] = Field(
        default_factory=lambda: [
            "localhost",
            "127.0.0.1",
            "0.0.0.0",
            "::1",
            "169.254.169.254",
            "metadata.google.internal",
            "metadata.azure.internal",
        ]
    )
    blocked_url_schemes: list[str] = Field(
        default_factory=lambda: ["file", "ftp", "gopher", "dict"]
    )
    taint_policy: TaintPolicyConfig = Field(default_factory=TaintPolicyConfig)


class PolicyEngine:
    """Loads, validates, and provides fallback defaults for tool-call policies."""

    @classmethod
    def default(cls) -> PolicyConfig:
        """Return a secure built-in default-deny policy configuration."""
        return PolicyConfig(
            version="1.0",
            default_action="block",
            tools={
                "read_file": ToolRule(
                    permission="allow",
                    risk_tier="low",
                    description="Read workspace files outside restricted system paths.",
                ),
                "write_file": ToolRule(
                    permission="allow",
                    risk_tier="medium",
                    description="Write workspace files outside restricted system paths.",
                ),
                "search_docs": ToolRule(
                    permission="allow",
                    risk_tier="low",
                    description="Search internal documentation index.",
                ),
                "http_request": ToolRule(
                    permission="allow",
                    risk_tier="medium",
                    description="Perform outbound HTTP(S) requests to public endpoints only.",
                ),
                "execute_shell": ToolRule(
                    permission="allow",
                    risk_tier="high",
                    description="Run constrained shell commands without metacharacters.",
                ),
                "send_email": ToolRule(
                    permission="require_approval",
                    risk_tier="high",
                    description="Send external emails (requires human approval).",
                ),
                "delete_file": ToolRule(
                    permission="require_approval",
                    risk_tier="critical",
                    description="Permanently delete files (requires human approval).",
                ),
                "modify_iam": ToolRule(
                    permission="block",
                    risk_tier="critical",
                    description="Modify IAM roles or privilege boundaries.",
                ),
            },
        )

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        *,
        fallback_to_default: bool = False,
    ) -> PolicyConfig:
        """Load and strictly validate a YAML policy file."""
        file_path = Path(path)
        if not file_path.exists():
            if fallback_to_default:
                return cls.default()
            raise FileNotFoundError(f"Policy file not found: {file_path}")

        try:
            raw_text = file_path.read_text(encoding="utf-8")
            parsed = yaml.safe_load(raw_text)
        except yaml.YAMLError as exc:
            raise ValueError(f"Malformed YAML policy at {file_path}: {exc}") from exc

        if not isinstance(parsed, dict):
            raise TypeError(
                f"Expected YAML mapping in policy file {file_path}, got {type(parsed).__name__}"
            )

        try:
            return PolicyConfig.model_validate(parsed)
        except ValidationError as exc:
            raise ValueError(f"Invalid policy configuration in {file_path}: {exc}") from exc
