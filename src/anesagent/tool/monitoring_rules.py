"""YAML-backed perioperative monitoring rule helpers.

This module moves alert thresholds, event detection logic, and triage ordering
out of workflow code so they can be reviewed and maintained as data.
"""

from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

from .yaml_loader import load_yaml_file


DEFAULT_MONITORING_RULES_PATH = "data/rules/vital_threshold_alerts.yaml"
_FALLBACK_EVENT_PRIORITY_TIERS = [
    ["hypoxemia", "ventilation_etco2"],
    ["hypotension", "hypertension", "hemorrhage_or_volume", "arrhythmia"],
    ["temperature"],
    ["internal_environment", "depth_of_anesthesia"],
    ["general_warning"],
]
_FALLBACK_SEVERITY_RANK = {
    "critical": 3,
    "warning": 2,
    "stable": 1,
}


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _resolve_rules_path(path: str) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    if candidate.exists():
        return candidate
    return _repo_root() / path


def _fallback_rules() -> Dict[str, Any]:
    return {
        "severity_rank": dict(_FALLBACK_SEVERITY_RANK),
        "event_priority_tiers": deepcopy(_FALLBACK_EVENT_PRIORITY_TIERS),
        "high_priority_alerts": [],
        "event_detection": [],
        "fallback_event": {
            "event_type": "general_warning",
            "default_severity": "stable",
            "evidence_template": "sample_category={sample_category}",
        },
    }


def _first_support(rule: Dict[str, Any]) -> str:
    refs = rule.get("source_refs", [])
    for item in refs if isinstance(refs, list) else []:
        if isinstance(item, dict) and item.get("support"):
            return str(item.get("support"))
    return str(rule.get("basis", ""))


def _severity_rank_from_canonical(data: Dict[str, Any]) -> Dict[str, int]:
    levels = data.get("severity_levels", {}) if isinstance(data.get("severity_levels"), dict) else {}
    out: Dict[str, int] = {}
    for name, item in levels.items():
        if isinstance(item, dict) and item.get("rank") is not None:
            try:
                out[str(name)] = int(item.get("rank"))
            except (TypeError, ValueError):
                pass
    return out or dict(_FALLBACK_SEVERITY_RANK)


def _priority_tiers_from_canonical(threshold_data: Dict[str, Any], event_data: Dict[str, Any]) -> List[List[str]]:
    ladder = threshold_data.get("priority_ladder", []) if isinstance(threshold_data, dict) else []
    tiers: List[List[str]] = []
    for item in ladder if isinstance(ladder, list) else []:
        if isinstance(item, dict):
            values = [str(x) for x in item.get("events", []) if str(x).strip()]
            if values:
                tiers.append(values)
    if tiers:
        return tiers
    taxonomy = event_data.get("event_taxonomy", []) if isinstance(event_data, dict) else []
    groups = ["respiration_oxygenation", "circulation_perfusion", "temperature", "internal_environment_auxiliary", "general"]
    grouped: Dict[str, List[str]] = {name: [] for name in groups}
    for item in taxonomy if isinstance(taxonomy, list) else []:
        if isinstance(item, dict):
            group = str(item.get("priority_group", "general"))
            event = str(item.get("event_type", "")).strip()
            if event:
                grouped.setdefault(group, []).append(event)
    tiers = [grouped[name] for name in groups if grouped.get(name)]
    return tiers or deepcopy(_FALLBACK_EVENT_PRIORITY_TIERS)


def _canonical_leaf(parent_metric: str, condition: Dict[str, Any]) -> Dict[str, Any]:
    leaf = dict(condition)
    if "metric" not in leaf and parent_metric and ("operator" in leaf and "threshold" in leaf):
        leaf["metric"] = parent_metric
    if "abs_change_gte_percent" in leaf:
        leaf["baseline_change_abs_pct_gte"] = leaf.pop("abs_change_gte_percent")
    if "baseline_drop_gte_percent" in leaf:
        leaf["baseline_drop_pct_gte"] = leaf.pop("baseline_drop_gte_percent")
    if "outside_range" in leaf:
        rng = leaf.pop("outside_range")
        metric = str(leaf.get("metric") or parent_metric)
        if isinstance(rng, list) and len(rng) == 2:
            return {
                "any": [
                    {"metric": metric, "operator": "lt", "threshold": rng[0]},
                    {"metric": metric, "operator": "gt", "threshold": rng[1]},
                ]
            }
    return leaf


def _canonical_condition(parent_metric: str, condition: Any) -> Dict[str, Any]:
    if not isinstance(condition, dict):
        return {}
    if "all" in condition:
        return {"all": [_canonical_condition(parent_metric, item) for item in condition.get("all", [])]}
    if "any" in condition:
        return {"any": [_canonical_condition(parent_metric, item) for item in condition.get("any", [])]}
    return _canonical_leaf(parent_metric, condition)


def _event_type_for_condition(rule: Dict[str, Any], condition: Dict[str, Any]) -> str:
    event_type = str(rule.get("event_type", "general_warning"))
    if event_type == "blood_pressure_change":
        return "hypertension"
    if event_type != "blood_pressure_range":
        return event_type
    metric = str(condition.get("metric", ""))
    op = str(condition.get("operator", ""))
    if metric in {"SBP_mmhg", "DBP_mmhg", "MAP_mmhg"} and op in {"lt", "lte"}:
        return "hypotension"
    if metric in {"SBP_mmhg", "DBP_mmhg", "MAP_mmhg"} and op in {"gt", "gte"}:
        return "hypertension"
    return event_type


def _split_bp_range_rule(rule: Dict[str, Any], runtime_base: Dict[str, Any]) -> List[Dict[str, Any]]:
    condition = rule.get("condition", {})
    leaves = condition.get("any", []) if isinstance(condition, dict) else []
    out: List[Dict[str, Any]] = []
    for idx, leaf in enumerate(leaves if isinstance(leaves, list) else []):
        if not isinstance(leaf, dict):
            continue
        event_type = _event_type_for_condition(rule, leaf)
        item = dict(runtime_base)
        item["id"] = f"{runtime_base['id']}_{idx + 1}"
        item["event_type"] = event_type
        item.update(_canonical_condition(str(rule.get("metric", "")), leaf))
        out.append(item)
    return out


def _canonical_threshold_rule_to_runtime(rule: Dict[str, Any]) -> List[Dict[str, Any]]:
    rule_id = str(rule.get("rule_id") or rule.get("id") or "")
    parent_metric = str(rule.get("metric", ""))
    base = {
        "id": rule_id,
        "event_type": str(rule.get("event_type", "general_warning")),
        "severity": str(rule.get("severity", "warning")),
        "evidence_level": str(rule.get("evidence_level", "")),
        "basis": _first_support(rule),
    }
    emits = rule.get("emits", {}) if isinstance(rule.get("emits"), dict) else {}
    if emits.get("waveform_flag"):
        base["emit_waveform_flag"] = str(emits.get("waveform_flag"))
    condition = rule.get("condition", {})
    if base["event_type"] == "blood_pressure_range" and isinstance(condition, dict) and isinstance(condition.get("any"), list):
        return _split_bp_range_rule(rule, base)
    item = dict(base)
    item.update(_canonical_condition(parent_metric, condition))
    return [item]


def _canonical_high_priority_rules(threshold_rules: List[Dict[str, Any]], event_data: Dict[str, Any]) -> List[Dict[str, Any]]:
    labels_by_rule: Dict[str, str] = {}
    for alert in event_data.get("high_priority_alerts", []) if isinstance(event_data, dict) else []:
        if not isinstance(alert, dict):
            continue
        label = str(alert.get("alert_id") or alert.get("label") or "")
        for rule_id in alert.get("source_rule_ids", []) or []:
            labels_by_rule[str(rule_id)] = label
    out: List[Dict[str, Any]] = []
    for rule in threshold_rules:
        if not isinstance(rule, dict) or not bool(rule.get("high_priority", False)):
            continue
        runtime_rules = _canonical_threshold_rule_to_runtime(rule)
        if not runtime_rules:
            continue
        item = dict(runtime_rules[0])
        rule_id = str(rule.get("rule_id") or rule.get("id") or "")
        item["label"] = labels_by_rule.get(rule_id, rule_id)
        out.append(item)
    return out


def _canonical_to_runtime_rules(threshold_data: Dict[str, Any], event_data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    event_data = event_data or {}
    threshold_rules = [item for item in threshold_data.get("threshold_rules", []) or [] if isinstance(item, dict)]
    event_detection: List[Dict[str, Any]] = []
    for rule in threshold_rules:
        event_detection.extend(_canonical_threshold_rule_to_runtime(rule))
    return {
        "schema_role": "generated_runtime_rules_from_canonical_sources",
        "canonical_files": {
            "threshold_alerts": threshold_data.get("id", "vital_threshold_alerts"),
            "event_triggers": event_data.get("id", "event_trigger_rules"),
        },
        "sources": (threshold_data.get("source_policy", {}) or {}).get("primary_sources", []),
        "severity_rank": _severity_rank_from_canonical(threshold_data),
        "event_priority_tiers": _priority_tiers_from_canonical(threshold_data, event_data),
        "high_priority_alerts": _canonical_high_priority_rules(threshold_rules, event_data),
        "event_detection": event_detection,
        "unsupported_thresholds": threshold_data.get("unsupported_or_not_runtime_rules", []),
        "fallback_event": {
            "event_type": "general_warning",
            "default_severity": "stable",
            "evidence_template": "no_threshold_or_event_rule_hit; sample_category={sample_category}",
        },
    }


def _load_sibling_event_rules(threshold_path: Path) -> Dict[str, Any]:
    event_path = threshold_path.with_name("event_trigger_rules.yaml")
    if not event_path.exists():
        return {}
    loaded = load_yaml_file(event_path) or {}
    return loaded if isinstance(loaded, dict) else {}


@lru_cache(maxsize=8)
def load_monitoring_rules(path: str = DEFAULT_MONITORING_RULES_PATH) -> Dict[str, Any]:
    resolved = _resolve_rules_path(path)
    if not resolved.exists():
        return _fallback_rules()
    loaded = load_yaml_file(resolved) or {}
    if not isinstance(loaded, dict):
        return _fallback_rules()
    if loaded.get("schema_role") == "canonical_threshold_rules" or "threshold_rules" in loaded:
        return _canonical_to_runtime_rules(loaded, _load_sibling_event_rules(resolved))
    return loaded


def monitoring_rules_path(config: Optional[Dict[str, Any]] = None) -> str:
    cfg = config or {}
    return str(
        cfg.get("vital_threshold_alerts_path")
        or cfg.get("perioperative_monitoring_rules_path")
        or DEFAULT_MONITORING_RULES_PATH
    )


def _clinical_assessment(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    obj = snapshot.get("clinical_assessment", {})
    return obj if isinstance(obj, dict) else {}


def _recent(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    obj = _clinical_assessment(snapshot).get("recent_state_mean", {})
    return obj if isinstance(obj, dict) else {}


def _persistence(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    obj = _clinical_assessment(snapshot).get("persistence_seconds", {})
    return obj if isinstance(obj, dict) else {}


def _baseline(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    direct = snapshot.get("baseline_comparison", {})
    if isinstance(direct, dict) and direct:
        return direct
    nested = _clinical_assessment(snapshot).get("baseline_comparison", {})
    return nested if isinstance(nested, dict) else {}


def _as_float(value: Any) -> Optional[float]:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _dedupe(items: Iterable[str]) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()
    for item in items:
        text = str(item).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return out


def severity_rank_value(severity: str, config: Optional[Dict[str, Any]] = None) -> int:
    rules = load_monitoring_rules(monitoring_rules_path(config))
    rank = rules.get("severity_rank", {})
    if isinstance(rank, dict):
        return int(rank.get(str(severity).lower(), _FALLBACK_SEVERITY_RANK.get(str(severity).lower(), 1)))
    return _FALLBACK_SEVERITY_RANK.get(str(severity).lower(), 1)


def _priority_tiers(config: Optional[Dict[str, Any]] = None) -> List[List[str]]:
    rules = load_monitoring_rules(monitoring_rules_path(config))
    raw = rules.get("event_priority_tiers", [])
    if isinstance(raw, list) and raw:
        tiers: List[List[str]] = []
        for tier in raw:
            if not isinstance(tier, list):
                continue
            values = [str(item) for item in tier if isinstance(item, str) and str(item).strip()]
            if values:
                tiers.append(values)
        if tiers:
            return tiers
    legacy = rules.get("event_priority", [])
    if isinstance(legacy, list) and legacy and all(isinstance(x, str) for x in legacy):
        return [[str(x)] for x in legacy]
    return deepcopy(_FALLBACK_EVENT_PRIORITY_TIERS)


def event_priority_order(config: Optional[Dict[str, Any]] = None) -> List[str]:
    ordered: List[str] = []
    for tier in _priority_tiers(config):
        ordered.extend(tier)
    return _dedupe(ordered)


def event_priority_map(config: Optional[Dict[str, Any]] = None) -> Dict[str, int]:
    mapping: Dict[str, int] = {}
    for tier_index, tier in enumerate(_priority_tiers(config)):
        for event_name in tier:
            mapping[str(event_name)] = tier_index
    return mapping


def _build_context(
    snapshot: Dict[str, Any],
    vitals: Optional[Dict[str, Any]] = None,
    alarms: Optional[Iterable[str]] = None,
    flags: Optional[Iterable[str]] = None,
    high_alerts: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    return {
        "snapshot": snapshot,
        "recent": _recent(snapshot),
        "persistence": _persistence(snapshot),
        "baseline": _baseline(snapshot),
        "vitals": dict(vitals or {}),
        "alarms": {str(x) for x in alarms or []},
        "flags": {str(x) for x in flags or []},
        "high_alerts": {str(x) for x in high_alerts or []},
        "sample_category": str(snapshot.get("sample_category", "")),
        "risk_level": str(_clinical_assessment(snapshot).get("risk_level", "")),
    }


def _metric_value(ctx: Dict[str, Any], metric: str) -> Optional[float]:
    value = ctx["vitals"].get(metric)
    if value is None:
        value = ctx["recent"].get(metric)
    return _as_float(value)


def _baseline_value(ctx: Dict[str, Any], key: str) -> Optional[float]:
    return _as_float(ctx["baseline"].get(key))


def _compare(actual: Optional[float], operator: str, expected: float) -> bool:
    if actual is None:
        return False
    if operator == "lt":
        return actual < expected
    if operator == "lte":
        return actual <= expected
    if operator == "gt":
        return actual > expected
    if operator == "gte":
        return actual >= expected
    return False


def _match_leaf(rule: Dict[str, Any], ctx: Dict[str, Any]) -> bool:
    if "metric" in rule and "operator" in rule and "threshold" in rule:
        return _compare(_metric_value(ctx, str(rule["metric"])), str(rule["operator"]), float(rule["threshold"]))
    if "alarm_tag" in rule:
        return str(rule["alarm_tag"]) in ctx["alarms"]
    if "alarm_tags" in rule:
        return any(str(tag) in ctx["alarms"] for tag in rule["alarm_tags"])
    if "waveform_flag" in rule:
        return str(rule["waveform_flag"]) in ctx["flags"]
    if "high_alert_label" in rule:
        return str(rule["high_alert_label"]) in ctx["high_alerts"]
    if "persistence_key" in rule:
        value = _as_float(ctx["persistence"].get(str(rule["persistence_key"])))
        return _compare(value, str(rule.get("persistence_operator", "gte")), float(rule["persistence_seconds"]))
    if "persistence_keys" in rule:
        op = str(rule.get("persistence_operator", "gte"))
        expected = float(rule["persistence_seconds"])
        return any(_compare(_as_float(ctx["persistence"].get(str(key))), op, expected) for key in rule["persistence_keys"])
    if "baseline_change_abs_pct_gte" in rule:
        threshold = float(rule["baseline_change_abs_pct_gte"])
        return any(
            (_baseline_value(ctx, field) is not None and abs(float(_baseline_value(ctx, field))) >= threshold)
            for field in rule.get("baseline_change_fields", [])
        )
    if "baseline_drop_pct_gte" in rule:
        threshold = float(rule["baseline_drop_pct_gte"])
        return any(
            (_baseline_value(ctx, field) is not None and float(_baseline_value(ctx, field)) >= threshold)
            for field in rule.get("baseline_drop_fields", [])
        )
    return False


def _rule_matches(rule: Dict[str, Any], ctx: Dict[str, Any]) -> bool:
    if not isinstance(rule, dict) or not bool(rule.get("enabled", True)):
        return False
    if "all" in rule:
        return all(_rule_matches(item, ctx) for item in rule["all"])
    if "any" in rule:
        return any(_rule_matches(item, ctx) for item in rule["any"])

    primitive_fields = (
        "metric",
        "alarm_tag",
        "alarm_tags",
        "waveform_flag",
        "high_alert_label",
        "persistence_key",
        "persistence_keys",
        "baseline_change_abs_pct_gte",
        "baseline_drop_pct_gte",
    )
    checks = [_match_leaf(rule, ctx) for field in primitive_fields if field in rule]
    if not checks:
        return False
    return all(checks)


def _collect_metric_evidence(rule: Any, ctx: Dict[str, Any], evidence_bits: List[str]) -> None:
    if isinstance(rule, dict):
        metric = rule.get("metric")
        if metric:
            value = _metric_value(ctx, str(metric))
            if value is not None:
                evidence_bits.append(f"{metric}={value}")
        for key in ("all", "any"):
            items = rule.get(key, [])
            if isinstance(items, list):
                for item in items:
                    _collect_metric_evidence(item, ctx, evidence_bits)


def evaluate_high_priority_alerts(
    snapshot: Dict[str, Any],
    vitals: Dict[str, Any],
    alarms: Iterable[str],
    flags: Optional[Iterable[str]] = None,
    config: Optional[Dict[str, Any]] = None,
) -> List[str]:
    rules = load_monitoring_rules(monitoring_rules_path(config))
    ctx = _build_context(snapshot, vitals=vitals, alarms=alarms, flags=flags)
    hits: List[str] = []
    for rule in rules.get("high_priority_alerts", []):
        if isinstance(rule, dict) and _rule_matches(rule, ctx):
            hits.append(str(rule.get("label", rule.get("id", ""))))
    return _dedupe(hits)


def evaluate_waveform_flags(
    snapshot: Dict[str, Any],
    vitals: Dict[str, Any],
    alarms: Iterable[str],
    config: Optional[Dict[str, Any]] = None,
) -> List[str]:
    rules = load_monitoring_rules(monitoring_rules_path(config))
    ctx = _build_context(snapshot, vitals=vitals, alarms=alarms)
    flags: List[str] = []
    for section in ("high_priority_alerts", "event_detection"):
        for rule in rules.get(section, []):
            if not isinstance(rule, dict) or not _rule_matches(rule, ctx):
                continue
            emitted = rule.get("emit_waveform_flag")
            if emitted:
                flags.append(str(emitted))
    return _dedupe(flags)


def detect_events_from_rules(
    snapshot: Dict[str, Any],
    vitals: Dict[str, Any],
    alarms: Iterable[str],
    flags: Optional[Iterable[str]] = None,
    high_alerts: Optional[Iterable[str]] = None,
    config: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    rules = load_monitoring_rules(monitoring_rules_path(config))
    ctx = _build_context(snapshot, vitals=vitals, alarms=alarms, flags=flags, high_alerts=high_alerts)
    events: List[Dict[str, Any]] = []
    for rule in rules.get("event_detection", []):
        if not isinstance(rule, dict) or not _rule_matches(rule, ctx):
            continue
        evidence_bits: List[str] = [str(rule.get("id", "rule_match"))]
        _collect_metric_evidence(rule, ctx, evidence_bits)
        events.append(
            {
                "event_type": str(rule["event_type"]),
                "severity": str(rule["severity"]),
                "evidence": "; ".join(_dedupe(evidence_bits)),
                "rule_id": str(rule.get("id", "")),
                "evidence_level": str(rule.get("evidence_level", "")),
                "basis": str(rule.get("basis", "")),
            }
        )

    if not events:
        fallback = deepcopy(rules.get("fallback_event", {}))
        event_type = str(fallback.get("event_type", "general_warning"))
        severity = str(fallback.get("default_severity", "stable"))
        template = str(fallback.get("evidence_template", "sample_category={sample_category}"))
        evidence = template.format(sample_category=ctx["sample_category"])
        events.append({"event_type": event_type, "severity": severity, "evidence": evidence})

    return _merge_events(events, config)


def _merge_events(events: List[Dict[str, Any]], config: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    merged: Dict[str, Dict[str, Any]] = {}
    for event in events:
        event_type = str(event.get("event_type", "general_warning"))
        if event_type not in merged:
            merged[event_type] = dict(event)
            continue
        current = merged[event_type]
        if severity_rank_value(str(event.get("severity", "stable")), config) > severity_rank_value(
            str(current.get("severity", "stable")), config
        ):
            merged[event_type] = dict(event)
            continue
        current_evidence = str(current.get("evidence", "")).strip()
        new_evidence = str(event.get("evidence", "")).strip()
        current["evidence"] = "; ".join(_dedupe([current_evidence, new_evidence]))
        merged[event_type] = current
    return list(merged.values())


def select_primary_event(events: List[Dict[str, Any]], config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    priority = event_priority_map(config)
    if not events:
        return {"event_type": "general_warning", "severity": "stable", "evidence": "no_events"}
    ranked = sorted(
        enumerate(events),
        key=lambda item: (
            -severity_rank_value(str(item[1].get("severity", "stable")), config),
            priority.get(str(item[1].get("event_type", "general_warning")), 999),
            item[0],
        ),
    )
    return ranked[0][1]
