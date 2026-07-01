"""Shared state types and config helpers for AnesAgent v2."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict


class AnesAgentV2State(TypedDict, total=False):
    raw_input: Dict[str, Any]
    config: Dict[str, Any]
    caseid: Optional[str]
    blackboard: Dict[str, Any]
    perception: Dict[str, Any]
    triage: Dict[str, Any]
    retrieval_evidence: List[Dict[str, Any]]
    knowledge_sources: List[Dict[str, Any]]
    knowledge_support: Dict[str, Any]
    workflow_path: str
    runtime: Dict[str, Any]
    decision: Dict[str, Any]
    verification: Dict[str, Any]
    safety_gate: Dict[str, Any]
    final_report: Dict[str, Any]
    audit_trail: List[Dict[str, Any]]
    tool_errors: List[Dict[str, Any]]
    revision_round: int
    revision_context: Dict[str, Any]
    miller_query: Dict[str, Any]


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_repo_path(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return repo_root() / candidate


def load_workflow_config(path: str | Path | None = None) -> Dict[str, Any]:
    config_path = resolve_repo_path(path or "configs/anesagent_v2_workflow.json")
    with config_path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def append_audit(state: AnesAgentV2State, stage: str, **payload: Any) -> None:
    trail = list(state.get("audit_trail", []))
    trail.append({"stage": stage, **payload})
    state["audit_trail"] = trail


def append_tool_error(state: AnesAgentV2State, tool: str, error: str, **payload: Any) -> None:
    errors = list(state.get("tool_errors", []))
    errors.append({"tool": tool, "error": error, **payload})
    state["tool_errors"] = errors
