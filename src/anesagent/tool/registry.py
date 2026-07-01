"""Unified tool registry for rules, thresholds, guidelines, and indexes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from ..state import resolve_repo_path
from .yaml_loader import load_yaml_file


@dataclass(frozen=True)
class ToolPath:
    name: str
    path: Path
    kind: str


class ToolRegistry:
    """Resolve and load local knowledge assets used by v2 agents.

    The registry keeps file locations out of agent logic. Runtime code should
    ask this layer for monitoring rules, guideline YAML files, and retrieval
    index paths instead of hard-coding repository paths inside prompts or graph
    nodes.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.config = dict(config or {})

    def resolve(self, path: str | Path) -> Path:
        return resolve_repo_path(path)

    def monitoring_rules_path(self) -> Path:
        raw = self.config.get("rules", {}).get(
            "vital_threshold_alerts_path",
            "data/rules/vital_threshold_alerts.yaml",
        )
        return self.resolve(str(raw))

    def event_rules_path(self) -> Path:
        raw = self.config.get("rules", {}).get(
            "event_trigger_rules_path",
            "data/rules/event_trigger_rules.yaml",
        )
        return self.resolve(str(raw))

    def miller_index_path(self) -> Path:
        raw = self.config.get("retrieval", {}).get(
            "miller_index_path",
            "data/indexes/miller_index/miller_tfidf.joblib",
        )
        return self.resolve(str(raw))

    def guideline_paths(self) -> Dict[str, Path]:
        raw = self.config.get("guidelines", {})
        return {str(name): self.resolve(str(path)) for name, path in raw.items()}

    def load_yaml(self, path: str | Path) -> Dict[str, Any]:
        resolved = self.resolve(path)
        obj = load_yaml_file(resolved) or {}
        if not isinstance(obj, dict):
            raise ValueError(f"YAML root must be a mapping: {resolved}")
        return obj

    def load_guideline(self, name: str) -> Dict[str, Any]:
        paths = self.guideline_paths()
        if name not in paths:
            raise KeyError(f"Unknown guideline: {name}")
        return self.load_yaml(paths[name])

    def inventory(self) -> Dict[str, ToolPath]:
        items = {
            "vital_threshold_alerts": ToolPath(
                "vital_threshold_alerts", self.monitoring_rules_path(), "rule_yaml"
            ),
            "event_trigger_rules": ToolPath(
                "event_trigger_rules", self.event_rules_path(), "rule_yaml"
            ),
            "miller_index": ToolPath("miller_index", self.miller_index_path(), "retrieval_index"),
        }
        for name, path in self.guideline_paths().items():
            items[f"guideline:{name}"] = ToolPath(name, path, "guideline_yaml")
        return items
