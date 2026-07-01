import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from anesagent.graph import AnesAgentV2Workflow
from anesagent.io import dump_json, load_config


ZH_LABELS = {
    "workflow_title": "================ AnesAgent v2.0 工作流 ================",
    "workflow_path": "【执行路径】",
    "model_deployment": "【模型部署】",
    "runtime": "【运行时间】",
    "input_processing": "【输入处理】",
    "perception": "【Perception Agent】",
    "knowledge": "【Knowledge / Tool Support】",
    "decision": "【Decision Agent】",
    "verifier": "【Verifier Agent】",
    "safety": "【Final Safety Gate】",
    "final_report": "================ 最终临床报告 ================",
}

EN_LABELS = {
    "workflow_title": "================ AnesAgent v2.0 Workflow ================",
    "workflow_path": "【Workflow Path】",
    "model_deployment": "【Model Deployment】",
    "runtime": "【Runtime】",
    "input_processing": "【Input Processing】",
    "perception": "【Perception Agent】",
    "knowledge": "【Knowledge / Tool Support】",
    "decision": "【Decision Agent】",
    "verifier": "【Verifier Agent】",
    "safety": "【Final Safety Gate】",
    "final_report": "================ Final Clinical Report ================",
}

KEY_LABELS_ZH = {
    "workflow_path": "执行路径",
    "provider": "部署方式",
    "model": "模型",
    "model_path": "模型路径",
    "api_base": "API 地址",
    "enabled": "启用",
    "api_key_env": "API Key 环境变量",
    "credential_available": "凭证可用",
    "rules_path": "规则文件",
    "total_runtime_ms": "总耗时 ms",
    "total_runtime_s": "总耗时 s",
    "node_count": "节点数量",
    "node_durations_ms": "节点耗时 ms",
    "caseid": "病例 ID",
    "ehr_chars": "EHR 字符数",
    "vital_sequence_chars": "体征序列字符数",
    "waveform_image_path": "波形图像路径",
    "anesthesia_maintenance_chars": "麻醉维持信息字符数",
    "source": "输入来源",
    "final_stream_route": "感知路径",
    "decision_route": "决策路径",
    "zero_latency_alert": "零延迟报警",
    "executed_streams": "执行流",
    "primary_event": "主要事件",
    "severity": "严重程度",
    "high_priority_alert": "高优先级报警",
    "vitals": "关键体征",
    "triggered_rules": "触发规则",
    "high_priority_alerts": "高优先级报警依据",
    "slow_stream": "Slow Stream",
    "status": "状态",
    "used_sources": "使用的知识源",
    "used_tools": "实际工具调用",
    "evidence_count": "证据数量",
    "source_quote_count": "可摘录片段数",
    "retrieval_failed": "检索失败",
    "execution_policy": "执行策略",
    "llm_planner": "LLM Planner",
    "slow_stream_policy": "Slow Stream",
    "miller_retrieval": "Miller 检索",
    "verifier_llm": "Verifier LLM",
    "reason": "原因",
    "tool": "工具",
    "role": "作用",
    "path": "路径",
    "section": "章节",
    "quote_available": "原文片段可用",
    "mode": "模式",
    "primary_diagnosis": "主要诊断",
    "self_check_issues": "自查问题",
    "human_review_required": "需要人工复核",
    "execution_path": "执行方式",
    "model_used": "使用模型",
    "hard_veto": "一票否决",
    "scores": "评分",
    "reflection": "反思",
    "approved_for_report": "允许生成报告",
    "clinical_action_allowed": "允许自动临床动作",
    "blocking_reasons": "阻断原因",
    "warnings": "警告",
    "stage": "节点",
    "duration_ms": "耗时 ms",
    "diagnosis_accuracy": "诊断准确性",
    "priority_order": "优先级顺序",
    "intervention_safety": "干预安全性",
    "dose_or_action_specificity": "剂量或动作具体性",
    "logic_consistency": "逻辑一致性",
    "evidence_alignment": "证据一致性",
}

KEY_LABELS_EN = {
    "workflow_path": "workflow_path",
    "provider": "provider",
    "model": "model",
    "model_path": "model_path",
    "api_base": "api_base",
    "enabled": "enabled",
    "api_key_env": "api_key_env",
    "credential_available": "credential_available",
    "rules_path": "rules_path",
    "total_runtime_ms": "total_runtime_ms",
    "total_runtime_s": "total_runtime_s",
    "node_count": "node_count",
    "node_durations_ms": "node_durations_ms",
    "caseid": "caseid",
    "ehr_chars": "ehr_chars",
    "vital_sequence_chars": "vital_sequence_chars",
    "waveform_image_path": "waveform_image_path",
    "anesthesia_maintenance_chars": "anesthesia_maintenance_chars",
    "source": "source",
    "final_stream_route": "final_stream_route",
    "decision_route": "decision_route",
    "zero_latency_alert": "zero_latency_alert",
    "executed_streams": "executed_streams",
    "primary_event": "primary_event",
    "severity": "severity",
    "high_priority_alert": "high_priority_alert",
    "vitals": "vitals",
    "triggered_rules": "triggered_rules",
    "high_priority_alerts": "high_priority_alerts",
    "slow_stream": "Slow Stream",
    "status": "status",
    "used_sources": "used_sources",
    "used_tools": "used_tools",
    "evidence_count": "evidence_count",
    "source_quote_count": "source_quote_count",
    "retrieval_failed": "retrieval_failed",
    "execution_policy": "execution_policy",
    "llm_planner": "llm_planner",
    "slow_stream_policy": "slow_stream",
    "miller_retrieval": "miller_retrieval",
    "verifier_llm": "verifier_llm",
    "reason": "reason",
    "tool": "tool",
    "role": "role",
    "path": "path",
    "section": "section",
    "quote_available": "quote_available",
    "mode": "mode",
    "primary_diagnosis": "primary_diagnosis",
    "self_check_issues": "self_check_issues",
    "human_review_required": "human_review_required",
    "execution_path": "execution_path",
    "model_used": "model_used",
    "hard_veto": "hard_veto",
    "scores": "scores",
    "reflection": "reflection",
    "approved_for_report": "approved_for_report",
    "clinical_action_allowed": "clinical_action_allowed",
    "blocking_reasons": "blocking_reasons",
    "warnings": "warnings",
    "stage": "stage",
    "duration_ms": "duration_ms",
    "diagnosis_accuracy": "diagnosis_accuracy",
    "priority_order": "priority_order",
    "intervention_safety": "intervention_safety",
    "dose_or_action_specificity": "dose_or_action_specificity",
    "logic_consistency": "logic_consistency",
    "evidence_alignment": "evidence_alignment",
}

VALUE_LABELS_ZH = {
    "fast_rescue": "Fast Rescue 抢救快路径",
    "normal_deep": "常规深度推理路径",
    "unrouted": "未路由",
    "normal_fast_screen": "常规 Fast Stream 筛查",
    "fast_plus_slow": "Fast Stream + Slow Stream",
    "rescue": "抢救模式",
    "normal": "常规模式",
    "routine": "常规模式",
    "critical": "危急",
    "warning": "警告",
    "stable": "稳定",
    "text": "文本",
    "mixed": "文本 + 图像",
    "waveform_image": "波形图像",
    "completed": "已完成",
    "loaded": "已加载",
    "configured_from_yaml": "已按 YAML 配置",
    "disabled": "已禁用",
    "skipped": "已跳过",
    "skipped_for_fast_rescue": "Fast Rescue 路径跳过",
    "skipped_for_zero_latency_rescue": "零延迟抢救路径跳过",
    "unavailable": "不可用",
    "failed": "失败",
    "fast_rescue_no_llm": "本地确定性抢救协议，无 LLM",
    "local_deterministic_rescue_protocol": "本地确定性抢救协议",
    "deterministic_local_parser": "本地确定性解析器",
    "local_vllm": "本地 vLLM",
    "deepseek_api": "DeepSeek API",
    "general_warning": "一般提示",
    "ventilation_etco2": "EtCO2 通气异常",
    "hypoxemia": "低氧血症",
    "arrhythmia": "心律失常",
    "hypotension": "低血压",
    "hypertension": "高血压",
    "zero_latency_alert_requires_immediate_rescue_output": "零延迟报警需要立即输出抢救建议",
    "thresholds, severity, high-priority alerts, event priority": "阈值、严重程度、高优先级报警和事件优先级",
    "human-review and high-risk action flags": "人工复核和高风险动作标记",
    "fast ACLS/local rescue evidence for zero-latency report": "为零延迟报告提供 ACLS/本地抢救证据",
    "missing_evidence_used": "缺少已使用证据",
    "missing_reassessment_plan": "缺少复评计划",
    "high_risk_action_forced_human_confirmation": "高风险动作已强制要求人工确认",
    "critical_case_requires_human_review": "危急病例需要人工复核",
    "rescue_mode_requires_human_review": "抢救模式需要人工复核",
    "retrieval_failed": "检索失败",
    "none": "无",
    "fast": "Fast Stream",
    "slow": "Slow Stream",
}

STAGE_LABELS_ZH = {
    "case_intake": "病例接入",
    "perception_text_or_image": "Perception Agent",
    "fast_rescue_guideline_support": "Fast Rescue 指南支持",
    "knowledge_support": "常规知识支持",
    "decision_rescue_fast": "Decision Agent 抢救快路径",
    "decision_agent": "Decision Agent 常规推理",
    "decision_self_check": "安全自查",
    "verifier_agent": "Verifier Agent",
    "revision_gate": "修订门控",
    "final_safety_gate": "Final Safety Gate",
    "report_assembler": "报告组装",
}


def _normalize_language(language: object) -> str:
    value = str(language or "zh").strip().lower()
    return "en" if value in {"en", "english"} else "zh"


def _labels(language: str) -> Dict[str, str]:
    return EN_LABELS if _normalize_language(language) == "en" else ZH_LABELS


def _key_label(key: str, language: str) -> str:
    table = KEY_LABELS_EN if _normalize_language(language) == "en" else KEY_LABELS_ZH
    return table.get(str(key), str(key))


def _stage_label(stage: object, language: str) -> str:
    text = str(stage or "")
    if _normalize_language(language) == "zh":
        return STAGE_LABELS_ZH.get(text, text)
    return text


def _value_text(value: object, language: str = "zh") -> str:
    lang = _normalize_language(language)
    if isinstance(value, bool):
        return "是" if value and lang == "zh" else "否" if lang == "zh" else str(value)
    if value is None:
        return "无" if lang == "zh" else "None"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        return VALUE_LABELS_ZH.get(value, value) if lang == "zh" else value
    return str(value)


def _line(title: str, value: object, language: str = "zh") -> str:
    return f"{_key_label(title, language)}: {_value_text(value, language)}"


def _fmt_list(items: List[object], language: str = "zh", indent: str = "  ") -> str:
    if not items:
        return f"{indent}[]"
    lines = []
    for idx, item in enumerate(items[:12], 1):
        if isinstance(item, dict):
            if item.get("stage"):
                name_key = "stage"
                name = _stage_label(item.get("stage"), language)
            elif item.get("tool"):
                name_key = "tool"
                name = item.get("tool")
            elif item.get("source"):
                name_key = "source"
                name = item.get("source")
            elif item.get("name"):
                name_key = "name"
                name = item.get("name")
            else:
                name_key = "event_type" if item.get("event_type") else ""
                name = item.get("event_type") or f"item_{idx}"
            lines.append(f"{indent}{idx}. {_value_text(name, language)}")
            for key, value in item.items():
                if key == name_key or value in (None, "", []):
                    continue
                if isinstance(value, (dict, list)):
                    continue
                lines.append(f"{indent}   {_key_label(key, language)}: {_value_text(value, language)}")
        else:
            lines.append(f"{indent}{idx}. {_value_text(item, language)}")
    if len(items) > 12:
        more = f"还有 {len(items) - 12} 项" if _normalize_language(language) == "zh" else f"{len(items) - 12} more"
        lines.append(f"{indent}... {more}")
    return "\n".join(lines)


def _fmt_mapping(mapping: Dict[str, object], indent: str = "  ", language: str = "zh") -> str:
    lines = []
    for key, value in mapping.items():
        if value in (None, "", []):
            continue
        label = _key_label(str(key), language)
        if isinstance(value, dict):
            if not value:
                continue
            lines.append(f"{indent}{label}:")
            nested = _fmt_mapping(value, indent + "  ", language)
            if nested:
                lines.append(nested)
        elif isinstance(value, list):
            lines.append(f"{indent}{label}:")
            lines.append(_fmt_list(value, language, indent + "  "))
        else:
            lines.append(f"{indent}{label}: {_value_text(value, language)}")
    return "\n".join(lines)


def _compact_runtime(runtime: Dict[str, object]) -> Dict[str, object]:
    return {
        "total_runtime_ms": runtime.get("total_runtime_ms"),
        "total_runtime_s": runtime.get("total_runtime_s"),
    }


def _compact_model_deployment(deployment: Dict[str, object]) -> Dict[str, object]:
    if not isinstance(deployment, dict):
        return {}
    out: Dict[str, object] = {}
    fast = deployment.get("perception_fast_stream", {}) if isinstance(deployment.get("perception_fast_stream"), dict) else {}
    slow = deployment.get("perception_slow_vlm", {}) if isinstance(deployment.get("perception_slow_vlm"), dict) else {}
    decision = deployment.get("decision_agent", {}) if isinstance(deployment.get("decision_agent"), dict) else {}
    verifier = deployment.get("verifier_agent", {}) if isinstance(deployment.get("verifier_agent"), dict) else {}
    if fast:
        out["Perception Fast Stream"] = {
            "provider": fast.get("provider"),
            "model": fast.get("model"),
            "rules_path": fast.get("rules_path"),
            "enabled": fast.get("enabled"),
        }
    if slow:
        out["Perception Slow Stream"] = {
            "provider": slow.get("provider"),
            "model": slow.get("model"),
            "api_base": slow.get("api_base"),
            "enabled": slow.get("enabled"),
        }
    if decision:
        out["Decision Agent"] = {
            "provider": decision.get("provider"),
            "model": decision.get("model"),
            "enabled": decision.get("enabled"),
            "credential_available": decision.get("credential_available"),
        }
    if verifier:
        out["Verifier Agent"] = {
            "provider": verifier.get("provider"),
            "model": verifier.get("model"),
            "enabled": verifier.get("enabled"),
            "credential_available": verifier.get("credential_available"),
        }
    return out


def _compact_input(input_processing: Dict[str, object]) -> Dict[str, object]:
    if not isinstance(input_processing, dict):
        return {}
    return {
        "caseid": input_processing.get("caseid"),
        "ehr_chars": input_processing.get("ehr_chars"),
        "vital_sequence_chars": input_processing.get("vital_sequence_chars"),
        "waveform_image_path": input_processing.get("waveform_image_path"),
        "anesthesia_maintenance_chars": input_processing.get("anesthesia_maintenance_chars"),
    }


def _compact_vitals(vitals: Dict[str, object]) -> Dict[str, object]:
    if not isinstance(vitals, dict):
        return {}
    priority = ["SpO2_pct", "EtCO2_mmhg", "MAP_mmhg", "SBP_mmhg", "DBP_mmhg", "HR_bpm", "BIS", "BT_c"]
    return {key: vitals.get(key) for key in priority if vitals.get(key) not in (None, "")}


def _compact_perception(perception: Dict[str, object]) -> Dict[str, object]:
    if not isinstance(perception, dict):
        return {}
    triage = perception.get("triage", {}) if isinstance(perception.get("triage"), dict) else {}
    details = perception.get("executed_stream_details", {}) if isinstance(perception.get("executed_stream_details"), dict) else {}
    fast = details.get("fast", {}) if isinstance(details.get("fast"), dict) else {}
    fast_outputs = fast.get("outputs", {}) if isinstance(fast.get("outputs"), dict) else {}
    slow = details.get("slow", {}) if isinstance(details.get("slow"), dict) else {}
    compact: Dict[str, object] = {
        "source": perception.get("source"),
        "final_stream_route": perception.get("final_stream_route"),
        "decision_route": perception.get("decision_route"),
        "zero_latency_alert": perception.get("zero_latency_alert"),
        "executed_streams": perception.get("executed_streams", []),
        "primary_event": triage.get("primary_event"),
        "severity": triage.get("severity"),
        "high_priority_alert": triage.get("high_priority_alert"),
        "vitals": _compact_vitals(fast_outputs.get("vitals", {})),
    }
    if triage.get("triggered_rules"):
        compact["triggered_rules"] = triage.get("triggered_rules")
    high_alerts = []
    for item in triage.get("high_priority_alerts", []) or []:
        if isinstance(item, dict):
            high_alerts.append({
                "name": item.get("label") or item.get("id"),
                "severity": item.get("severity"),
            })
    if high_alerts:
        compact["high_priority_alerts"] = high_alerts
    if slow:
        compact["slow_stream"] = {
            "status": slow.get("status"),
            "model": slow.get("model"),
        }
    return compact


def _used_evidence_sources(evidence: object) -> List[Dict[str, object]]:
    sources: List[Dict[str, object]] = []
    seen = set()
    for item in evidence if isinstance(evidence, list) else []:
        if not isinstance(item, dict) or item.get("retrieval_failed"):
            continue
        source = str(item.get("source") or item.get("source_name") or "unknown")
        section = str(item.get("section") or item.get("section_title") or item.get("chapter_title") or item.get("algorithm") or "")
        path = str(item.get("local_path") or item.get("path") or item.get("source_path") or "")
        key = (source, section, path)
        if key in seen:
            continue
        seen.add(key)
        sources.append({
            "source": source,
            "section": section,
            "path": path,
            "quote_available": bool(item.get("source_quote") or item.get("original_excerpt") or item.get("excerpt") or item.get("snippet")),
        })
    return sources


def _used_tool_calls(tool_calls: object) -> List[Dict[str, object]]:
    used = []
    skip_status = {"disabled", "skipped", "skipped_for_fast_rescue", "unavailable", "failed"}
    for item in tool_calls if isinstance(tool_calls, list) else []:
        if not isinstance(item, dict):
            continue
        tool = str(item.get("tool") or "")
        status = str(item.get("status") or "")
        if status in skip_status:
            continue
        if tool == "guideline_yaml_loader":
            continue
        if tool == "miller_retriever" and int(item.get("evidence_count") or 0) <= 0:
            continue
        used.append({
            "tool": tool,
            "status": status,
            "role": item.get("role", ""),
            "path": item.get("source", ""),
            "evidence_count": item.get("evidence_count", ""),
            "source_quote_count": item.get("source_quote_count", ""),
        })
    return used


def _compact_knowledge(knowledge: Dict[str, object], evidence: object) -> Dict[str, object]:
    if not isinstance(knowledge, dict):
        return {}
    display: Dict[str, object] = {
        "evidence_count": knowledge.get("evidence_count"),
        "source_quote_count": knowledge.get("source_quote_count"),
        "retrieval_failed": knowledge.get("retrieval_failed"),
    }
    miller_query = knowledge.get("miller_query", {}) if isinstance(knowledge.get("miller_query"), dict) else {}
    if miller_query.get("query_en"):
        display["miller_query"] = {
            "query": miller_query.get("query_en"),
            "method": miller_query.get("query_rewrite_method"),
            "focus": miller_query.get("search_focus"),
        }
    execution_policy = knowledge.get("execution_policy", {}) if isinstance(knowledge.get("execution_policy"), dict) else {}
    if execution_policy:
        display["execution_policy"] = {
            "workflow_path": execution_policy.get("path"),
            "llm_planner": execution_policy.get("llm_planner"),
            "slow_stream_policy": execution_policy.get("slow_stream"),
            "miller_retrieval": execution_policy.get("miller_retrieval"),
            "verifier_llm": execution_policy.get("verifier_llm"),
            "reason": execution_policy.get("reason"),
        }
    sources = _used_evidence_sources(evidence)
    active = knowledge.get("active_case_support", {}) if isinstance(knowledge.get("active_case_support"), dict) else {}
    if not sources and (active.get("triggered_rules") or active.get("high_priority_alert")):
        sources.append({
            "source": "vital_threshold_alerts",
            "section": active.get("primary_event", "triage"),
            "path": "data/rules/vital_threshold_alerts.yaml",
            "quote_available": False,
        })
    if sources:
        display["used_sources"] = sources
    tools = _used_tool_calls(knowledge.get("tool_calls", []))
    if tools:
        display["used_tools"] = tools
    return display


def _compact_decision(decision: Dict[str, object]) -> Dict[str, object]:
    if not isinstance(decision, dict):
        return {}
    return {
        "mode": decision.get("mode"),
        "primary_diagnosis": decision.get("primary_diagnosis"),
        "execution_path": decision.get("execution_path"),
        "model_used": decision.get("model_used"),
        "human_review_required": decision.get("human_review_required"),
        "self_check_issues": decision.get("self_check_issues", []),
    }


def _compact_verifier(verification: Dict[str, object], workflow_path: object, language: str) -> Dict[str, object]:
    skipped = workflow_path == "fast_rescue"
    if not isinstance(verification, dict) or not verification:
        if skipped:
            return {"status": "Fast Rescue 路径跳过" if _normalize_language(language) == "zh" else "skipped_for_fast_rescue"}
        return {}
    meaningful = any(value not in (None, "", [], {}) for value in verification.values())
    if skipped and not meaningful:
        return {"status": "Fast Rescue 路径跳过" if _normalize_language(language) == "zh" else "skipped_for_fast_rescue"}
    return {
        "hard_veto": verification.get("hard_veto"),
        "human_review_required": verification.get("human_review_required"),
        "scores": verification.get("scores", {}),
        "reflection": verification.get("reflection", ""),
    }


def _compact_safety(safety: Dict[str, object]) -> Dict[str, object]:
    if not isinstance(safety, dict):
        return {}
    return {
        "approved_for_report": safety.get("approved_for_report"),
        "clinical_action_allowed": safety.get("clinical_action_allowed"),
        "human_review_required": safety.get("human_review_required"),
        "blocking_reasons": safety.get("blocking_reasons", []),
        "warnings": safety.get("warnings", []),
    }


def build_terminal_output(report: Dict[str, object], language: str = "zh") -> str:
    language = _normalize_language(language)
    labels = _labels(language)
    trace = report.get("workflow_trace", {}) if isinstance(report.get("workflow_trace"), dict) else {}
    workflow_path = trace.get("workflow_path", "") if isinstance(trace, dict) else ""
    deployment = trace.get("model_deployment", {}) if isinstance(trace, dict) else {}
    input_processing = trace.get("input_processing", {}) if isinstance(trace, dict) else {}
    perception = trace.get("perception_process", {}) if isinstance(trace, dict) else {}
    runtime = trace.get("runtime", report.get("runtime", {})) if isinstance(trace, dict) else report.get("runtime", {})
    knowledge = trace.get("knowledge_support", {}) if isinstance(trace, dict) else {}
    decision = trace.get("decision_process", {}) if isinstance(trace, dict) else {}
    verification = trace.get("verification_process", {}) if isinstance(trace, dict) else {}
    safety = trace.get("final_safety_gate", {}) if isinstance(trace, dict) else {}
    evidence = report.get("retrieval_evidence", [])

    parts = [
        labels["workflow_title"],
        labels["workflow_path"],
        _line("workflow_path", workflow_path, language),
        "",
        labels["runtime"],
        _fmt_mapping(_compact_runtime(runtime if isinstance(runtime, dict) else {}), language=language),
        "",
        labels["perception"],
        _fmt_mapping(_compact_perception(perception if isinstance(perception, dict) else {}), language=language),
        "",
        labels["knowledge"],
        _fmt_mapping(_compact_knowledge(knowledge if isinstance(knowledge, dict) else {}, evidence), language=language),
        "",
        labels["decision"],
        _fmt_mapping(_compact_decision(decision if isinstance(decision, dict) else {}), language=language),
        "",
        labels["verifier"],
        _fmt_mapping(_compact_verifier(verification if isinstance(verification, dict) else {}, workflow_path, language), language=language),
        "",
        labels["safety"],
        _fmt_mapping(_compact_safety(safety if isinstance(safety, dict) else {}), language=language),
    ]

    final_text = str(report.get("formatted_final_report", "") or report.get("formatted_recommendation", "") or "").strip()
    parts.extend(["", labels["final_report"], final_text])
    return "\n".join(part for part in parts if part is not None).rstrip() + "\n"

def _load_jsonl_sample(path: Path, index: int = 0, caseid: str = "") -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        seen = 0
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if caseid and str(row.get("caseid")) != str(caseid):
                continue
            if not caseid and seen != index:
                seen += 1
                continue
            return row
    target = f"caseid={caseid}" if caseid else f"index={index}"
    raise ValueError(f"No sample found for {target} in {path}")


def _load_input(path: str, index: int, caseid: str) -> Dict[str, Any]:
    p = Path(path)
    if p.suffix.lower() == ".jsonl":
        return _load_jsonl_sample(p, index=index, caseid=caseid)
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AnesAgent v2 three-agent workflow.")
    parser.add_argument(
        "--input",
        type=str,
        default="Anes_Dataset_Thoracic/datasets/llm_output_question_parts.jsonl",
        help="JSONL case file or JSON case file.",
    )
    parser.add_argument("--index", type=int, default=0, help="0-based JSONL sample index.")
    parser.add_argument("--caseid", type=str, default="", help="Select the first JSONL row with this caseid.")
    parser.add_argument("--config", type=str, default="configs/anesagent_v2_workflow.json")
    parser.add_argument("--out", type=str, default="results/anesagent_v2/report.json")
    parser.add_argument(
        "--language",
        "--terminal-language",
        dest="terminal_language",
        choices=["zh", "en"],
        default="",
        help="Terminal output language. Overrides config output.terminal_language.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Disable VLM/LLM calls and Miller retrieval for local smoke tests.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config) if args.config else {}
    terminal_language = _normalize_language(
        args.terminal_language or cfg.get("output", {}).get("terminal_language", "zh")
    )
    cfg.setdefault("output", {})["terminal_language"] = terminal_language
    if args.offline:
        cfg.setdefault("perception", {})["enabled"] = False
        cfg.setdefault("decision", {})["enabled"] = False
        cfg.setdefault("verifier", {})["enabled"] = False
        cfg.setdefault("retrieval", {})["use_miller"] = False

    row = _load_input(args.input, index=int(args.index), caseid=args.caseid)
    workflow = AnesAgentV2Workflow(config=cfg)
    state = workflow.invoke(row)
    report = state.get("final_report", {})
    graph_artifacts = workflow.export_graph_artifacts(REPO_ROOT / "results")
    report["graph_artifacts"] = graph_artifacts
    if isinstance(report.get("workflow_trace"), dict):
        report["workflow_trace"]["graph_artifacts"] = graph_artifacts
    terminal_output = build_terminal_output(report, language=terminal_language)
    report["terminal_language"] = terminal_language
    report["terminal_output"] = terminal_output
    dump_json(args.out, report)

    print(terminal_output, end="")
    print(f"[ok] AnesAgent v2 report saved: {args.out}")


if __name__ == "__main__":
    main()
