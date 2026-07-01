"""Perception Agent for the AnesAgent v2 workflow."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..tool.monitoring_rules import (
    detect_events_from_rules,
    evaluate_high_priority_alerts,
    evaluate_waveform_flags,
    select_primary_event,
)
from ..tool.vision_interfaces import openai_compatible_vlm_describe
from ..state import repo_root


_VITAL_MAP = {
    "HR": ("HR_bpm", "bpm"),
    "SBP": ("SBP_mmhg", "mmHg"),
    "DBP": ("DBP_mmhg", "mmHg"),
    "MAP": ("MAP_mmhg", "mmHg"),
    "MBP": ("MAP_mmhg", "mmHg"),
    "SPO2": ("SpO2_pct", "%"),
    "SpO2": ("SpO2_pct", "%"),
    "ETCO2": ("EtCO2_mmhg", "mmHg"),
    "EtCO2": ("EtCO2_mmhg", "mmHg"),
    "BIS": ("BIS", ""),
    "SVV": ("SVV_pct", "%"),
    "PPV": ("PPV_pct", "%"),
    "CVP": ("CVP_mmhg", "mmHg"),
    "BT": ("BT_c", "C"),
    "RSO2_L": ("rSO2_L_pct", "%"),
    "RSO2_R": ("rSO2_R_pct", "%"),
}


def _as_float(value: Any) -> Optional[float]:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _resolve_image_path(path: str) -> str:
    raw = str(path or "").strip()
    if not raw:
        return ""
    normalized = raw.replace("\\", "/")
    candidates = [
        Path(normalized),
        repo_root() / normalized,
        repo_root() / "Anes_Dataset_Thoracic" / normalized,
        repo_root().parent / normalized,
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return raw


def _parse_json_object(text: str) -> Dict[str, Any]:
    raw = str(text or "").strip()
    if not raw:
        return {}
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", raw)
        if not match:
            return {}
        try:
            obj = json.loads(match.group(0))
        except json.JSONDecodeError:
            return {}
    return obj if isinstance(obj, dict) else {}


def _metric_alias_to_field(name: str) -> Optional[str]:
    text = str(name or "").strip()
    if not text:
        return None
    mapped = _VITAL_MAP.get(text) or _VITAL_MAP.get(text.upper())
    return mapped[0] if mapped else None


def _extract_vlm_vitals(vlm_result: Dict[str, Any]) -> Tuple[Dict[str, Optional[float]], List[str], List[str]]:
    payload = _parse_json_object(str(vlm_result.get("raw_output", "")))
    vlm_result["parsed_output"] = payload
    vitals: Dict[str, Optional[float]] = {}
    alarm_tags: List[str] = []
    findings: List[str] = []

    visible = payload.get("visible_values") or payload.get("vitals") or payload.get("extracted_vitals") or {}
    if isinstance(visible, list):
        visible = {str(item.get("metric", "")): item.get("value") for item in visible if isinstance(item, dict)}
    if isinstance(visible, dict):
        for key, value in visible.items():
            field = _metric_alias_to_field(str(key))
            if not field:
                continue
            if isinstance(value, dict):
                value = value.get("value") or value.get("current") or value.get("to")
            vitals[field] = _as_float(value)

    for key in ("alarm_tags", "alarms"):
        raw_tags = payload.get(key, [])
        if isinstance(raw_tags, list):
            alarm_tags.extend(str(item) for item in raw_tags if str(item).strip())
        elif str(raw_tags).strip():
            alarm_tags.append(str(raw_tags).strip())

    for key in ("waveform_abnormalities", "clinical_description", "trend_description", "uncertainty"):
        value = payload.get(key)
        if isinstance(value, list):
            findings.extend(str(item) for item in value if str(item).strip())
        elif str(value or "").strip():
            findings.append(str(value).strip())

    text_blob = " ".join(findings + [str(vlm_result.get("raw_output", ""))]).lower()
    if any(token in text_blob for token in ("etco2", "end-tidal", "capnography")) and any(
        token in text_blob for token in ("lost", "loss", "absent", "disappear", "missing", "flat", "丢失", "消失", "缺失", "直线")
    ):
        alarm_tags.append("EtCO2")
    if any(token in text_blob for token in ("vf", "ventricular fibrillation", "室颤")):
        alarm_tags.append("VF")
    if any(token in text_blob for token in ("vt", "ventricular tachycardia", "室速")):
        alarm_tags.append("VT")

    return vitals, sorted(set(alarm_tags)), findings


def _merge_vitals(
    text_vitals: Dict[str, Optional[float]],
    image_vitals: Dict[str, Optional[float]],
    policy: str = "fill_missing",
) -> Tuple[Dict[str, Optional[float]], Dict[str, str]]:
    merged = dict(text_vitals or {})
    sources = {key: "text" for key, value in merged.items() if value is not None}
    mode = str(policy or "fill_missing").strip().lower()
    for key, value in (image_vitals or {}).items():
        if value is None:
            continue
        if mode == "prefer_image" or key not in merged or merged.get(key) is None:
            merged[key] = value
            sources[key] = "waveform_image_vlm"
    return merged, sources


def _trend_name(start: Optional[float], end: Optional[float]) -> str:
    if start is None or end is None:
        return "unknown"
    delta = end - start
    if abs(delta) < 1e-6:
        return "stable"
    return "increase" if delta > 0 else "decrease"


def parse_vital_sequence(text: str) -> Tuple[Dict[str, Optional[float]], List[Dict[str, Any]]]:
    """Parse the generated Chinese vital trend section into current vitals."""
    vitals: Dict[str, Optional[float]] = {}
    trends: List[Dict[str, Any]] = []
    pattern = re.compile(
        r"[-•]\s*([A-Za-z0-9_]+)\s*[：:]\s*"
        r"([-+]?\d+(?:\.\d+)?)\s*[^-\n]*?->\s*"
        r"([-+]?\d+(?:\.\d+)?)"
    )
    for match in pattern.finditer(text or ""):
        metric_raw = match.group(1).strip()
        mapped = _VITAL_MAP.get(metric_raw) or _VITAL_MAP.get(metric_raw.upper())
        if not mapped:
            continue
        key, unit = mapped
        start = _as_float(match.group(2))
        end = _as_float(match.group(3))
        vitals[key] = end
        trends.append(
            {
                "metric": metric_raw,
                "field": key,
                "from": start,
                "to": end,
                "unit": unit,
                "trend": _trend_name(start, end),
            }
        )
    return vitals, trends


def _infer_persistence(vitals: Dict[str, Any], trends: List[Dict[str, Any]]) -> Dict[str, float]:
    persistence: Dict[str, float] = {}
    spo2 = _as_float(vitals.get("SpO2_pct"))
    if spo2 is not None and spo2 < 90:
        persistence["spo2_lt_90"] = 1.0
    etco2 = _as_float(vitals.get("EtCO2_mmhg"))
    if etco2 is not None and etco2 <= 1:
        persistence["etco2_zero_like"] = 1.0
    for trend in trends:
        if trend.get("field") == "EtCO2_mmhg" and trend.get("from") == 0 and trend.get("to") == 0:
            persistence["etco2_zero_like"] = 1.0
    return persistence


def _build_rule_snapshot(case_input: Dict[str, Any], vitals: Dict[str, Any], trends: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "sample_category": str(case_input.get("sample_category", "")),
        "waveform_image_path": case_input.get("waveform_image_path", ""),
        "clinical_assessment": {
            "recent_state_mean": vitals,
            "alarm_tags": list(case_input.get("alarm_tags", []) or []),
            "persistence_seconds": _infer_persistence(vitals, trends),
            "risk_flags": [],
        },
    }


class PerceptionAgent:
    """Extract and triage case state before the Decision Agent sees it."""

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = dict(config or {})
        self.perception_config = dict(self.config.get("perception", {}) or {})

    def normalize_input(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        if "snapshot" in raw and isinstance(raw.get("snapshot"), dict):
            snapshot = raw["snapshot"]
            return {
                "caseid": raw.get("caseid"),
                "patient_ehr_and_surgery_status": "\n".join(
                    [
                        str(snapshot.get("patient_background", "")),
                        str(snapshot.get("surgery_type", "")),
                        str(snapshot.get("intraop_stage", "")),
                    ]
                ).strip(),
                "vital_sequence": str(raw.get("llm_output_question", "")),
                "waveform_image_path": snapshot.get("waveform_image_path", ""),
                "anesthesia_maintenance_status": str(snapshot.get("actual_intervention_bundle", "")),
                "alarm_tags": list((snapshot.get("clinical_assessment", {}) or {}).get("alarm_tags", []) or []),
                "snapshot": snapshot,
            }
        return {
            "caseid": raw.get("caseid"),
            "patient_ehr_and_surgery_status": str(raw.get("patient_ehr_and_surgery_status", "")),
            "vital_sequence": str(raw.get("vital_sequence", "")),
            "waveform_image_path": str(raw.get("waveform_image_path", "")),
            "anesthesia_maintenance_status": str(raw.get("anesthesia_maintenance_status", "")),
            "tee_image_path": str(raw.get("tee_image_path", "")),
            "surgical_field_image_path": str(raw.get("surgical_field_image_path", "")),
            "preop_context": raw.get("preop_context", ""),
            "alarm_tags": list(raw.get("alarm_tags", []) or []),
        }

    def _should_analyze_waveform_image(self, case_input: Dict[str, Any]) -> bool:
        if not bool(self.perception_config.get("enabled", True)):
            return False
        if not bool(self.perception_config.get("use_waveform_image_for_vlm", True)):
            return False
        if not bool(self.perception_config.get("analyze_waveform_image_before_triage", False)):
            return False
        return bool(str(case_input.get("waveform_image_path", "")).strip())

    def _run_vlm_optional(self, case_input: Dict[str, Any]) -> Dict[str, Any]:
        image_path = _resolve_image_path(str(case_input.get("waveform_image_path", "")))
        if not self._should_analyze_waveform_image(case_input):
            return {"enabled": False, "reason": "waveform_image_vlm_disabled_by_config"}
        if not image_path:
            return {"enabled": False, "reason": "no_waveform_image_path"}
        if not Path(image_path).exists():
            return {"enabled": False, "error": f"image_not_found: {image_path}"}
        vlm_cfg = {
            "vlm_api_base": self.perception_config.get("api_base", "http://127.0.0.1:8001/v1"),
            "vlm_model": self.perception_config.get("model", "Qwen3-VL-8B-Instruct"),
            "vlm_temperature": self.perception_config.get("temperature", 0.0),
            "vlm_max_tokens": self.perception_config.get("max_tokens", 1200),
            "vlm_timeout_s": self.perception_config.get("timeout_s", 60),
        }
        prompt = (
            "请作为麻醉 Perception Agent 读取监护仪波形图像。必须只输出 JSON object，字段包括："
            "image_type, visible_values, alarm_tags, waveform_abnormalities, trend_description, clinical_description, uncertainty。"
            "visible_values 中尽量使用 HR, SBP, DBP, MAP, SpO2, EtCO2, BIS, SVV, PPV, BT 等键。"
            "只描述图像可见事实，不给治疗建议。"
        )
        try:
            result = openai_compatible_vlm_describe(image_path, vlm_cfg, prompt=prompt)
            result["enabled"] = True
            result["image_path"] = image_path
            return result
        except Exception as exc:  # noqa: BLE001
            return {"enabled": True, "image_path": image_path, "error": str(exc)}

    def run(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        case_input = self.normalize_input(raw)
        text_vitals, text_trends = parse_vital_sequence(str(case_input.get("vital_sequence", "")))

        vlm_result = self._run_vlm_optional(case_input)
        image_vitals: Dict[str, Optional[float]] = {}
        image_alarm_tags: List[str] = []
        image_text_findings: List[str] = []
        if vlm_result.get("adapter") and not vlm_result.get("error"):
            image_vitals, image_alarm_tags, image_text_findings = _extract_vlm_vitals(vlm_result)

        merged_vitals, vital_sources = _merge_vitals(
            text_vitals,
            image_vitals,
            policy=str(self.perception_config.get("vlm_vital_merge_policy", "fill_missing")),
        )
        trends = list(text_trends)
        for field, value in image_vitals.items():
            if value is None:
                continue
            if not any(item.get("field") == field for item in trends):
                trends.append({"metric": field, "field": field, "from": None, "to": value, "unit": "", "trend": "image_extracted"})

        if image_alarm_tags:
            case_input["alarm_tags"] = sorted(set(list(case_input.get("alarm_tags", []) or []) + image_alarm_tags))

        triage = self.triage(case_input, merged_vitals, trends, image_findings=image_text_findings)
        zero_latency_alert = bool(triage.get("high_priority_alert")) or str(triage.get("severity", "")) == "critical"
        source = "mixed" if image_vitals else "text"
        if image_vitals and not text_vitals:
            source = "waveform_image"

        resolved_image_path = _resolve_image_path(str(case_input.get("waveform_image_path", "")))
        fast_stream = {
            "name": "Fast Stream",
            "type": "deterministic_vital_parser_yaml_rule_triage_after_optional_image_extraction",
            "enabled": True,
            "executed": True,
            "status": "completed",
            "model": "none",
            "latency_target": "local_cpu_low_latency",
            "inputs": ["patient_ehr_and_surgery_status", "vital_sequence", "anesthesia_maintenance_status", "optional_vlm_extracted_vitals"],
            "outputs": {
                "vitals": merged_vitals,
                "vital_sources": vital_sources,
                "vital_trend_count": len(trends),
                "primary_event": triage.get("primary_event"),
                "severity": triage.get("severity"),
                "high_priority_alert": triage.get("high_priority_alert"),
                "triggered_rules": triage.get("triggered_rules", []),
            },
            "rules_path": self.config.get("rules", {}).get(
                "vital_threshold_alerts_path",
                "data/rules/vital_threshold_alerts.yaml",
            ),
        }
        slow_executed = bool(vlm_result.get("adapter")) and bool(vlm_result.get("enabled"))
        slow_status = "skipped"
        if slow_executed and not vlm_result.get("error"):
            slow_status = "completed"
        elif slow_executed and vlm_result.get("error"):
            slow_status = "failed"
        slow_stream = {
            "name": "Waveform Image VLM Pre-Triage Analysis",
            "type": "local_openai_compatible_vlm_image_reasoning",
            "enabled": self._should_analyze_waveform_image(case_input),
            "executed": slow_executed,
            "provider": self.perception_config.get("provider", "local_vllm"),
            "model": self.perception_config.get("model", "Qwen3-VL-8B-Instruct"),
            "model_path": self.perception_config.get("model_path", ""),
            "api_base": self.perception_config.get("api_base", "http://127.0.0.1:8001/v1"),
            "trigger": "pre_triage_waveform_image_analysis" if self._should_analyze_waveform_image(case_input) else vlm_result.get("reason", "disabled"),
            "blocking_policy": "blocks_triage_only_when_enabled_by_config; disabled_by_default_for_low_latency",
            "image_path": resolved_image_path,
            "status": slow_status,
            "error": vlm_result.get("error", ""),
            "extracted_vitals": image_vitals,
            "alarm_tags": image_alarm_tags,
            "result_keys": sorted(vlm_result.keys()) if isinstance(vlm_result, dict) else [],
        }

        perception = {
            "caseid": case_input.get("caseid"),
            "normalized_input": case_input,
            "vitals": merged_vitals,
            "vital_sources": vital_sources,
            "vital_trend": trends,
            "waveform_image_path": case_input.get("waveform_image_path", ""),
            "waveform_findings": image_text_findings,
            "image_findings": [vlm_result] if vlm_result.get("adapter") else [],
            "anesthesia_maintenance": {
                "raw_text": case_input.get("anesthesia_maintenance_status", ""),
            },
            "streams": {
                "fast": fast_stream,
                "slow": slow_stream,
                "executed_streams": [
                    name
                    for name, stream in (("slow", slow_stream), ("fast", fast_stream))
                    if bool(stream.get("executed"))
                ],
                "final_route": "fast_rescue" if zero_latency_alert else "routine_with_optional_image" if slow_executed else "routine_fast_text",
                "decision_route": "rescue" if zero_latency_alert else "routine",
                "zero_latency_alert": zero_latency_alert,
            },
            "uncertainty": [],
            "source": source,
        }
        return {"perception": perception, "triage": triage}

    def triage(
        self,
        case_input: Dict[str, Any],
        vitals: Dict[str, Any],
        trends: List[Dict[str, Any]],
        image_findings: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        rules_cfg = {
            "vital_threshold_alerts_path": self.config.get("rules", {}).get(
                "vital_threshold_alerts_path",
                "data/rules/vital_threshold_alerts.yaml",
            )
        }
        snapshot = _build_rule_snapshot(case_input, vitals, trends)
        if image_findings:
            snapshot["image_findings"] = list(image_findings)
        alarms = snapshot["clinical_assessment"]["alarm_tags"]
        waveform_flags = evaluate_waveform_flags(snapshot, vitals, alarms, rules_cfg)
        high_alerts = evaluate_high_priority_alerts(snapshot, vitals, alarms, waveform_flags, rules_cfg)
        events = detect_events_from_rules(snapshot, vitals, alarms, waveform_flags, high_alerts, rules_cfg)
        primary = select_primary_event(events, rules_cfg)
        severity = str(primary.get("severity", "stable"))
        high_priority = bool(high_alerts or severity == "critical")
        return {
            "severity": severity,
            "primary_event": str(primary.get("event_type", "general_warning")),
            "high_priority_alert": high_priority,
            "decision_route": "rescue" if high_priority else "normal",
            "alarm_tags": alarms,
            "waveform_flags": waveform_flags,
            "high_priority_alerts": high_alerts,
            "events": events,
            "triggered_rules": [event.get("rule_id") for event in events if event.get("rule_id")],
            "route_reason": str(primary.get("evidence", "")),
        }
