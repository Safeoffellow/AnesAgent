"""Decision Agent for AnesAgent v2."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional

from ..tool.llm_client import LLMClient, LLMConfig
from ..tool.miller_retriever import load_miller_index, retrieve_miller_evidence as retrieve_miller_evidence_v1
try:
    from ..tool.miller_rerriever_v2 import retrieve_miller_evidence_v2
except Exception:  # pragma: no cover - optional during partial installs
    retrieve_miller_evidence_v2 = None  # type: ignore
from ..state import resolve_repo_path


def _agent_enabled(agent_cfg: Dict[str, Any]) -> bool:
    return bool(agent_cfg.get("enabled", True))


def _has_credentials(agent_cfg: Dict[str, Any]) -> bool:
    env_name = str(agent_cfg.get("api_key_env", "") or "")
    if env_name:
        return bool(os.environ.get(env_name))
    return bool(str(agent_cfg.get("api_key", "") or "").strip())


def _evidence_query(blackboard: Dict[str, Any]) -> str:
    triage = blackboard.get("triage", {})
    perception = blackboard.get("perception", {})
    vitals = perception.get("vitals", {}) if isinstance(perception, dict) else {}
    revision = blackboard.get("revision_context", {}) if isinstance(blackboard.get("revision_context", {}), dict) else {}
    verification = blackboard.get("verification", {}) if isinstance(blackboard.get("verification", {}), dict) else {}
    previous_decision = blackboard.get("decision", {}) if isinstance(blackboard.get("decision", {}), dict) else {}
    normalized = perception.get("normalized_input", {}) if isinstance(perception, dict) else {}
    parts = [
        "Miller anesthesia perioperative decision support",
        f"event {triage.get('primary_event', '')}",
        f"severity {triage.get('severity', '')}",
        f"vitals {json.dumps(vitals, ensure_ascii=False)}",
        str(normalized.get("patient_ehr_and_surgery_status", "")),
        str(normalized.get("anesthesia_maintenance_status", "")),
        str(previous_decision.get("primary_diagnosis", "")),
        str(previous_decision.get("root_cause_rationale", "")),
        json.dumps(previous_decision.get("evidence_queries", {}), ensure_ascii=False),
        json.dumps(verification.get("missing_evidence", []), ensure_ascii=False),
        json.dumps(verification.get("failure_reasons", []), ensure_ascii=False),
        json.dumps(revision.get("recommended_revision", {}), ensure_ascii=False),
    ]
    return " ".join(part for part in parts if str(part).strip())

_EVENT_QUERY_HINTS = {
    "hypoxemia": "one-lung ventilation hypoxemia thoracic anesthesia airway tube malposition atelectasis pneumothorax oxygenation management",
    "ventilation_etco2": "capnography loss low end-tidal carbon dioxide anesthesia breathing circuit disconnection sampling line obstruction airway tube malposition",
    "arrhythmia": "intraoperative ventricular tachycardia ventricular fibrillation arrhythmia anesthesia hypoxemia hypercapnia electrolyte management",
    "hypotension": "intraoperative hypotension anesthesia fluid responsiveness vasopressor anesthetic depth bleeding hemodynamic management",
    "hypertension": "intraoperative hypertension anesthesia surgical stimulation analgesia sympathetic response blood pressure management",
    "hemorrhage_or_volume": "thoracic anesthesia intraoperative bleeding volume resuscitation stroke volume variation pulse pressure variation fluid responsiveness",
    "depth_of_anesthesia": "bis monitoring anesthesia depth limitations propofol remifentanil volatile anesthetic titration intraoperative awareness",
    "temperature": "perioperative hypothermia anesthesia warming coagulation thoracic surgery temperature management",
    "internal_environment": "cerebral oximetry arterial blood gas metabolic acidosis shock anesthesia perfusion management",
    "general_warning": "thoracic anesthesia lung resection intraoperative vital signs anesthetic maintenance propofol remifentanil one-lung ventilation monitoring",
}


def _procedure_terms(text: str) -> str:
    lower = str(text or "").lower()
    terms: List[str] = []
    if any(token in lower for token in ("thoracic", "胸外", "lung", "肺", "lobectomy", "resection")):
        terms.append("thoracic anesthesia lung resection one-lung ventilation")
    if any(token in lower for token in ("cardiac", "心脏", "cpb", "bypass")):
        terms.append("cardiac anesthesia cardiopulmonary bypass hemodynamic management")
    return " ".join(terms)


def _fallback_miller_query_object(blackboard: Dict[str, Any], reason: str = "deterministic_fallback") -> Dict[str, Any]:
    triage = blackboard.get("triage", {}) if isinstance(blackboard.get("triage", {}), dict) else {}
    perception = blackboard.get("perception", {}) if isinstance(blackboard.get("perception", {}), dict) else {}
    normalized = perception.get("normalized_input", {}) if isinstance(perception, dict) else {}
    event = str(triage.get("primary_event") or "general_warning")
    vitals = perception.get("vitals", {}) if isinstance(perception, dict) else {}
    hint = _EVENT_QUERY_HINTS.get(event, _EVENT_QUERY_HINTS["general_warning"])
    procedure = _procedure_terms(str(normalized.get("patient_ehr_and_surgery_status", "")))
    maintenance = str(normalized.get("anesthesia_maintenance_status", ""))
    drug_terms = []
    if "丙泊酚" in maintenance or "propofol" in maintenance.lower():
        drug_terms.append("propofol infusion")
    if "瑞芬太尼" in maintenance or "remifentanil" in maintenance.lower():
        drug_terms.append("remifentanil infusion")
    vital_terms = []
    for key in ("SpO2_pct", "EtCO2_mmhg", "MAP_mmhg", "BIS", "HR_bpm"):
        if isinstance(vitals, dict) and vitals.get(key) is not None:
            vital_terms.append(f"{key} {vitals.get(key)}")
    query = " ".join(part for part in [hint, procedure, " ".join(drug_terms), " ".join(vital_terms)] if part).strip()
    return {
        "query_en": query[:800],
        "search_focus": event,
        "must_include_terms": hint.split()[:10],
        "query_rewrite_method": reason,
    }

def _as_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    text = str(value).strip()
    return [text] if text else []


def _as_str_list(value: Any) -> List[str]:
    items: List[str] = []
    for item in _as_list(value):
        if isinstance(item, dict):
            text = item.get("description") or item.get("action") or item.get("name") or json.dumps(item, ensure_ascii=False)
        else:
            text = str(item)
        text = text.strip()
        if text:
            items.append(text)
    return items


def _safe_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        return "；".join(_as_str_list(value))
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return str(value).strip()


def _yes(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() not in {"", "0", "false", "no", "none", "null", "否", "无", "无需"}


def _normalize_language(language: Any) -> str:
    value = str(language or "zh").strip().lower()
    return "en" if value in {"en", "english"} else "zh"


def _format_action(item: Any, index: int, language: str = "zh") -> str:
    lang = _normalize_language(language)
    bullet = f"{index}." if lang == "en" else f"{index})"
    if not isinstance(item, dict):
        return f"{bullet} {_safe_text(item)}"
    desc = _safe_text(item.get("description") or item.get("action") or item.get("intervention") or item)
    extras: List[str] = []
    drug = _safe_text(item.get("drug_name"))
    route = _safe_text(item.get("route"))
    dose = _safe_text(item.get("dose_or_rate_change") or item.get("dose") or item.get("rate_change"))
    if lang == "en":
        if drug:
            extras.append(f"drug: {drug}")
        if route:
            extras.append(f"route: {route}")
        if dose:
            extras.append(f"dose/rate: {dose}")
        if item.get("requires_human_confirmation") is not None:
            requires = bool(item.get("requires_human_confirmation"))
            extras.append(f"human confirmation: {'yes' if requires else 'no'}")
        if extras:
            desc = f"{desc} ({'; '.join(extras)})"
        return f"{bullet} {desc}"

    if drug:
        extras.append(f"药名：{drug}")
    if route:
        extras.append(f"给药途径：{route}")
    if dose:
        extras.append(f"剂量/速率：{dose}")
    if item.get("requires_human_confirmation") is not None:
        requires = bool(item.get("requires_human_confirmation"))
        extras.append(f"需人工确认：{'是' if requires else '否'}")
    if extras:
        desc = f"{desc}（{'；'.join(extras)}）"
    return f"{bullet} {desc}"


def _format_reassessment(plan: Any, language: str = "zh") -> str:
    lang = _normalize_language(language)
    if not isinstance(plan, dict):
        text = _safe_text(plan)
        return text or ("No reassessment plan was provided; clinician review is required." if lang == "en" else "未提供复评计划，需人工补充。")
    time_window = _safe_text(plan.get("time_window") or plan.get("reassessment_time") or plan.get("time")) or ("not specified" if lang == "en" else "未指定")
    target_items = _as_str_list(plan.get("targets") or plan.get("target_vitals"))
    targets = (", ".join(target_items) if lang == "en" else "、".join(target_items)) or ("not specified" if lang == "en" else "未指定")
    expected = _safe_text(plan.get("expected_evolution") or plan.get("expected_response")) or ("Judge by reassessment findings." if lang == "en" else "需根据复评体征判断。")
    fallback_items = _as_str_list(plan.get("fallback_plan") or plan.get("backup_plan"))
    fallback = ("; ".join(fallback_items) if lang == "en" else "；".join(fallback_items)) or (
        "If the patient worsens or evidence is insufficient, escalate to direct clinician control immediately."
        if lang == "en"
        else "若恶化或证据不足，立即升级人工接管。"
    )
    if lang == "en":
        return "\n".join(
            [
                f"Reassessment time: {time_window}.",
                f"Target signs: {targets}.",
                f"Expected course: {expected}",
                f"Backup plan: {fallback}",
            ]
        )
    return "\n".join(
        [
            f"复评时间：{time_window}。",
            f"目标体征：{targets}。",
            f"预期演变：{expected}",
            f"备用方案：{fallback}",
        ]
    )


def _clip_quote(text: str, max_words: int = 25) -> str:
    words = str(text or "").split()
    if len(words) <= max_words:
        return str(text or "").strip()
    return " ".join(words[:max_words]).strip() + " ..."


def _format_evidence_excerpt(evidence: Any, language: str = "zh") -> str:
    lang = _normalize_language(language)
    entries = [item for item in _as_list(evidence) if isinstance(item, dict)]
    locators: List[str] = []
    for idx, item in enumerate(entries, 1):
        if item.get("retrieval_failed"):
            continue
        quote = _safe_text(
            item.get("source_quote")
            or item.get("original_excerpt")
            or item.get("excerpt")
            or item.get("snippet")
        )
        source = _safe_text(item.get("source") or item.get("source_name") or "Miller Anesthesia")
        source_type = _safe_text(item.get("source_type") or item.get("kind")).lower()
        section = _safe_text(item.get("section") or item.get("section_title") or item.get("chapter_title") or source)
        page = _safe_text(item.get("printed_page_candidate") or item.get("pdf_page") or item.get("page"))
        local_path = _safe_text(item.get("local_path") or item.get("source_path") or item.get("path"))
        if "acls" in source_type or "acls" in source.lower() or "aha" in source.lower():
            locator = f"[ACLS2025#{idx} | {section} | {local_path or source}]"
        elif "miller" in source.lower():
            section_label = "intraoperative section" if lang == "en" else "术中相关章节"
            locator = f"[M{idx}#1 | {section_label}: {section} | p.{page or 'unknown'}]"
        else:
            locator = f"[{source}#{idx} | {section} | {local_path or ('p.' + page if page else 'local guideline')}]"
        if quote:
            return f"\"{_clip_quote(quote)}\"\n{locator}" if lang == "en" else f"“{_clip_quote(quote)}”\n{locator}"
        locators.append(locator)
    if locators:
        if lang == "en":
            return "No verbatim source excerpt was returned; only locator information is available. Do not fabricate a quotation.\n" + "\n".join(locators[:3])
        return "当前检索结果未提供可逐字引用原文，仅返回定位信息；禁止伪造原文摘录，请人工核对来源后引用。\n" + "\n".join(locators[:3])
    if lang == "en":
        return "No usable source excerpt or locator is available; do not fabricate guideline or textbook evidence."
    return "当前没有可用原文摘录或定位信息；不得伪造指南或教材证据。"


def _ensure_evidence_excerpt_section(text: str, evidence: Any, language: str = "zh") -> str:
    lang = _normalize_language(language)
    excerpt = _format_evidence_excerpt(evidence, language=lang)
    title = "[Source Excerpt]" if lang == "en" else "【原文摘录】"
    section = f"{title}\n{excerpt}"
    current = str(text or "").strip()
    if not current:
        return section
    pattern = r"\[Source Excerpt\][\s\S]*?(?=\n\n\[[^\]]+\]|\Z)" if lang == "en" else r"【原文摘录】[\s\S]*?(?=\n\n【[^】]+】|\Z)"
    if re.search(pattern, current):
        return re.sub(pattern, section, current).strip()
    return current + "\n\n" + section


def build_formatted_recommendation(decision: Dict[str, Any], payload: Dict[str, Any], language: str = "zh") -> str:
    lang = _normalize_language(language)
    existing = _safe_text(decision.get("formatted_recommendation"))
    evidence = decision.get("evidence_used") or payload.get("retrieval_evidence")
    if existing:
        return _ensure_evidence_excerpt_section(existing, evidence, language=lang)

    reasoning = decision.get("clinical_reasoning") or decision.get("root_cause_rationale") or (
        "No clinical reasoning was provided." if lang == "en" else "未提供临床推理。"
    )
    reasoning_items = _as_str_list(reasoning)
    if len(reasoning_items) <= 1:
        diagnosis = _safe_text(decision.get("primary_diagnosis")) or ("No definitive diagnosis yet" if lang == "en" else "暂未形成明确诊断")
        diff_items = _as_str_list(decision.get("differential_diagnoses"))
        differentials = (", ".join(diff_items) if lang == "en" else "、".join(diff_items)) or ("continue differential diagnosis" if lang == "en" else "需继续鉴别")
        rationale = _safe_text(decision.get("root_cause_rationale")) or _safe_text(reasoning)
        if lang == "en":
            reasoning_block = "\n".join(
                [
                    f"1. Primary diagnosis: {diagnosis}.",
                    f"2. Differential diagnoses: {differentials}.",
                    f"3. Root-cause rationale: {rationale or 'Continue assessment using history, operative stage, and vital-sign trends.'}",
                    "4. Safety priority: confirm oxygenation, ventilation, perfusion, and monitor reliability first.",
                ]
            )
        else:
            reasoning_block = "\n".join(
                [
                    f"1) 主要诊断：{diagnosis}。",
                    f"2) 鉴别诊断：{differentials}。",
                    f"3) 根因推理：{rationale or '需结合病史、手术阶段和体征变化继续评估。'}",
                    "4) 安全优先级：优先确认氧合、通气、循环灌注和监测可靠性。",
                ]
            )
    else:
        prefix = "{}." if lang == "en" else "{})"
        reasoning_block = "\n".join(f"{prefix.format(idx)} {item}" for idx, item in enumerate(reasoning_items, 1))

    strategy = _safe_text(decision.get("strategy")) or (
        "Maintain oxygenation, ventilation, and circulation; adjust in small steps according to operative context."
        if lang == "en"
        else "维持氧合、通气和循环稳定，结合手术阶段小步调整。"
    )
    actions = _as_list(decision.get("immediate_interventions"))
    if actions:
        main_action = _format_action(actions[0], 1, language=lang)
        safety_actions = "\n".join(_format_action(item, idx, language=lang) for idx, item in enumerate(actions[1:], 1))
        if not safety_actions:
            safety_actions = "1. Continue close monitoring and clinician review." if lang == "en" else "1) 持续监测关键体征并确认人工复核。"
    else:
        main_action = "1. No specific intervention; clinician review is required." if lang == "en" else "1) 暂无具体干预，需人工复核后决定。"
        safety_actions = "1. Continue close monitoring and clinician review." if lang == "en" else "1) 持续监测关键体征并确认人工复核。"
    constraints = ("; ".join(_as_str_list(decision.get("drug_or_action_constraints"))) if lang == "en" else "；".join(_as_str_list(decision.get("drug_or_action_constraints"))))
    avoid = ("; ".join(_as_str_list(decision.get("interventions_to_avoid"))) if lang == "en" else "；".join(_as_str_list(decision.get("interventions_to_avoid"))))
    if constraints:
        safety_actions += f"\nConstraints: {constraints}" if lang == "en" else f"\n约束：{constraints}"
    if avoid:
        safety_actions += f"\nAvoid: {avoid}" if lang == "en" else f"\n避免：{avoid}"

    if lang == "en":
        return "\n\n".join(
            [
                f"[Clinical Reasoning]\n{reasoning_block}",
                f"[Overall Strategy]\n{strategy}",
                f"[Interventions]\n(A) Main intervention:\n{main_action}\n\n(B) Concurrent safety handling:\n{safety_actions}",
                f"[Reassessment]\n{_format_reassessment(decision.get('reassessment_plan'), language=lang)}",
                f"[Source Excerpt]\n{_format_evidence_excerpt(evidence, language=lang)}",
            ]
        )
    return "\n\n".join(
        [
            f"【临床推理】\n{reasoning_block}",
            f"【宏观策略】\n{strategy}",
            f"【具体干预】\n（A）主干预：\n{main_action}\n\n（B）同步安全处理：\n{safety_actions}",
            f"【复评环节】\n{_format_reassessment(decision.get('reassessment_plan'), language=lang)}",
            f"【原文摘录】\n{_format_evidence_excerpt(evidence, language=lang)}",
        ]
    )


class DecisionAgent:
    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = dict(config or {})
        self.agent_cfg = dict(self.config.get("decision", {}) or {})
        self.client: Optional[LLMClient] = None
        if _agent_enabled(self.agent_cfg) and _has_credentials(self.agent_cfg):
            self.client = LLMClient(LLMConfig.from_agent_config(self.agent_cfg))
        self._miller_index: Optional[Dict[str, Any]] = None

    def _output_language(self) -> str:
        output_cfg = self.config.get("output", {}) if isinstance(self.config.get("output", {}), dict) else {}
        return _normalize_language(output_cfg.get("terminal_language", "zh"))

    def rewrite_miller_query(self, blackboard: Dict[str, Any]) -> Dict[str, Any]:
        """Rewrite case context into a focused English Miller retrieval query."""
        fallback = _fallback_miller_query_object(blackboard)
        if self.client is None:
            return fallback
        payload = {
            "case": (blackboard.get("perception", {}) or {}).get("normalized_input", {}) if isinstance(blackboard.get("perception", {}), dict) else {},
            "triage": blackboard.get("triage", {}),
            "vitals": (blackboard.get("perception", {}) or {}).get("vitals", {}) if isinstance(blackboard.get("perception", {}), dict) else {},
            "waveform_findings": (blackboard.get("perception", {}) or {}).get("waveform_findings", []) if isinstance(blackboard.get("perception", {}), dict) else [],
            "previous_decision": blackboard.get("decision", {}),
            "verification": blackboard.get("verification", {}),
            "revision_context": blackboard.get("revision_context", {}),
        }
        system_prompt = (
            "You rewrite anesthesia decision-support context into a focused English query for Miller's Anesthesia retrieval. "
            "Return strict JSON only. Do not make treatment recommendations. Do not cite sources. "
            "The query should target the most relevant chapter/section evidence for the current event and decision problem."
        )
        user_prompt = (
            "Rewrite the following case into one concise English search query for Miller's Anesthesia. "
            "Output JSON with fields: query_en, search_focus, must_include_terms. "
            "The query must include the event, procedure context, key abnormal vitals, and medication/ventilation context when relevant.\n\n"
            + json.dumps(payload, ensure_ascii=False)
        )
        try:
            obj = self.client.chat_json(system_prompt, user_prompt)
            query = str(obj.get("query_en", "")).strip()
            if not query:
                return fallback
            obj["query_en"] = query[:1000]
            obj["query_rewrite_method"] = "decision_model"
            return obj
        except Exception as exc:  # noqa: BLE001
            fallback["query_rewrite_error"] = str(exc)
            return fallback

    def retrieve_evidence(self, blackboard: Dict[str, Any]) -> List[Dict[str, Any]]:
        retrieval_cfg = dict(self.config.get("retrieval", {}) or {})
        if not bool(retrieval_cfg.get("use_miller", True)):
            return []

        query_obj = blackboard.get("miller_query", {}) if isinstance(blackboard.get("miller_query", {}), dict) else {}
        query = str(query_obj.get("query_en") or _evidence_query(blackboard))
        version = str(retrieval_cfg.get("miller_retriever_version", "v2")).strip().lower()
        if version == "v2" or retrieval_cfg.get("miller_hybrid_index_path"):
            path = resolve_repo_path(
                str(retrieval_cfg.get("miller_hybrid_index_path", "data/indexes/miller_anesthesia_hybrid_index.json.gz"))
            )
            try:
                if retrieve_miller_evidence_v2 is None:
                    raise RuntimeError("miller_rerriever_v2 is not importable")
                evidence = retrieve_miller_evidence_v2(
                    query,
                    top_k=int(retrieval_cfg.get("miller_top_k", 3)),
                    index_path=str(path),
                    candidate_limit=int(retrieval_cfg.get("miller_candidate_limit", 80)),
                    embedding_backend=str(retrieval_cfg.get("miller_embedding_backend", "auto")),
                    embedding_api_key_env=str(retrieval_cfg.get("miller_embedding_api_key_env", "MILLER_EMBEDDING_API_KEY")),
                    embedding_base_url=str(retrieval_cfg.get("miller_embedding_base_url", "https://api2.aigcbest.top/v1")),
                    embedding_model=str(retrieval_cfg.get("miller_embedding_model", "text-embedding-3-small")),
                    embedding_timeout_s=float(retrieval_cfg.get("miller_embedding_timeout_s", 60.0)),
                    embedding_retries=int(retrieval_cfg.get("miller_embedding_retries", 6)),
                )
                for item in evidence:
                    if isinstance(item, dict):
                        item["rewritten_query"] = query
                        item["query_rewrite_method"] = query_obj.get("query_rewrite_method", "unknown")
                        item["search_focus"] = query_obj.get("search_focus", "")
                return evidence
            except Exception as exc:  # noqa: BLE001
                if not bool(retrieval_cfg.get("miller_v2_fallback_to_v1", False)):
                    return [
                        {
                            "source": "Miller",
                            "source_type": "miller_hybrid_rag_v2",
                            "retrieval_failed": True,
                            "error": str(exc),
                            "path": str(path),
                            "query": query,
                        }
                    ]

        path = resolve_repo_path(str(retrieval_cfg.get("miller_index_path", "data/indexes/miller_index/miller_tfidf.joblib")))
        try:
            if self._miller_index is None:
                corpus_path = retrieval_cfg.get("miller_corpus_path")
                self._miller_index = load_miller_index(str(path), str(resolve_repo_path(corpus_path)) if corpus_path else None)
            return retrieve_miller_evidence_v1(
                self._miller_index,
                query,
                top_k=int(retrieval_cfg.get("miller_top_k", 3)),
            )
        except Exception as exc:  # noqa: BLE001
            return [
                {
                    "source": "Miller",
                    "retrieval_failed": True,
                    "error": str(exc),
                    "path": str(path),
                    "query": query,
                }
            ]

    def run_rescue_fast(self, blackboard: Dict[str, Any]) -> Dict[str, Any]:
        """Deterministic zero-latency rescue decision path.

        This path intentionally bypasses the planner LLM and Miller retrieval. It
        only uses Perception triage plus local rescue guideline evidence already
        loaded by the graph node.
        """
        evidence = list(blackboard.get("retrieval_evidence", []) or [])
        payload = {
            "case": blackboard.get("perception", {}).get("normalized_input", {}),
            "perception": blackboard.get("perception", {}),
            "triage": blackboard.get("triage", {}),
            "knowledge_support": blackboard.get("knowledge_support", {}),
            "knowledge_sources": blackboard.get("knowledge_sources", []),
            "retrieval_evidence": evidence,
        }
        triage = payload.get("triage", {})
        perception = payload.get("perception", {})
        event = str(triage.get("primary_event", "general_warning"))
        language = self._output_language()
        rescue_constraints = (
            [
                "Rescue Mode provides decision support only and does not generate autonomous orders or automatic drug delivery.",
                "Airway, ventilation, defibrillation, synchronized cardioversion, pacing, vasoactive drugs, and antiarrhythmics require clinician confirmation before execution.",
                "Do not wait for Slow Stream, Miller long retrieval, or Verifier round trips before the first ABC/oxygenation/ventilation/perfusion actions.",
            ]
            if language == "en"
            else [
                "Rescue Mode 只输出决策支持，不生成自动医嘱或自动给药。",
                "气道、通气、除颤、电复律、起搏、血管活性药和抗心律失常药均需人工确认后执行。",
                "不得等待 Slow Stream、Miller 长检索或 Verifier 往返后才输出首轮 ABC/氧合/通气/灌注动作。",
            ]
        )
        reassessment_plan = (
            {
                "time_window": "30-60 seconds",
                "targets": self._reassessment_targets(event, perception, language=language),
                "expected_evolution": "If the issue is reversible monitoring, circuit, or airway failure, SpO2, EtCO2 waveform, airway pressure, and perfusion should improve rapidly after correction; if not, escalate immediately.",
                "fallback_plan": [
                    "If pulses/perfusion are absent or a malignant arrhythmia is present, the clinical team should take over using the relevant ACLS algorithm.",
                    "If hypoxemia or EtCO2 loss persists, reassess endotracheal/double-lumen tube position, circuit connections, sampling line, and lung ventilation first.",
                ],
            }
            if language == "en"
            else {
                "time_window": "30-60 秒",
                "targets": self._reassessment_targets(event, perception, language=language),
                "expected_evolution": "若为可逆监测/回路/气道问题，处理后 SpO2、EtCO2 波形、气道压和循环灌注应快速改善；若无改善，立即升级抢救路径。",
                "fallback_plan": [
                    "若无脉搏、无灌注或恶性心律失常，立即由人工团队按 ACLS 对应算法接管。",
                    "若低氧/EtCO2 丢失持续，优先复核气管导管/双腔管位置、呼吸回路连接、采样管和肺通气状态。",
                ],
            }
        )
        decision = {
            "mode": "rescue",
            "execution_path": "fast_rescue_no_llm",
            "model_used": "local_deterministic_rescue_protocol",
            "primary_diagnosis": self._fallback_diagnosis(event, language=language),
            "differential_diagnoses": self._fallback_differentials(event, language=language),
            "root_cause_rationale": self._rescue_rationale(event, triage, perception, language=language),
            "clinical_reasoning": self._rescue_reasoning(event, triage, perception, language=language),
            "strategy": self._rescue_strategy(event, language=language),
            "priority_order": self._priority_order(event),
            "immediate_interventions": self._rescue_interventions(event, language=language),
            "interventions_to_avoid": self._interventions_to_avoid(event, language=language),
            "drug_or_action_constraints": rescue_constraints,
            "reassessment_plan": reassessment_plan,
            "evidence_queries": {
                "emergency_guidelines": ["AHA ACLS 2025", "local perioperative monitoring rescue rules"],
                "miller": [],
                "drug_labels": [],
            },
            "evidence_used": evidence,
            "confidence": "high_for_rescue_route_medium_for_root_cause",
            "human_review_required": True,
            "formatted_recommendation": "",
        }
        decision["formatted_recommendation"] = self._build_rescue_formatted_recommendation(decision, payload, language=language)
        return self.self_check(decision, payload)

    def _rescue_reasoning(self, event: str, triage: Dict[str, Any], perception: Dict[str, Any], language: str = "zh") -> List[str]:
        lang = _normalize_language(language)
        vitals = perception.get("vitals", {}) if isinstance(perception, dict) else {}
        severity = triage.get("severity", "")
        if lang == "en":
            severity_text = {"critical": "critical", "warning": "warning", "stable": "stable"}.get(str(severity), str(severity))
            alert_text = "yes" if bool(triage.get("high_priority_alert", False)) else "no"
            if event == "ventilation_etco2":
                return [
                    f"Perception Fast Stream detected a high-priority EtCO2/ventilation alert; severity={severity_text}; high-priority alert={alert_text}.",
                    "Loss of EtCO2 waveform or value after intubation should first trigger checks of sampling, circuit integrity, tube position, true apnea/hypoventilation, and low perfusion; do not wait for slow image reasoning.",
                    "If circulatory collapse, pulselessness, or malignant arrhythmia is present, switch immediately to the relevant ACLS arrest/peri-arrest pathway.",
                ]
            if event == "hypoxemia":
                return [
                    f"Perception Fast Stream detected an oxygenation danger signal; current SpO2={vitals.get('SpO2_pct', 'unknown')}; severity={severity_text}.",
                    "Hypoxemia has higher priority than anesthetic depth or long-form causal reasoning; first actions should focus on ABC, airway position, oxygen source, ventilation, and one-lung ventilation reversible factors.",
                    "If hypoxemia is accompanied by loss of perfusion or malignant arrhythmia, the clinical team should enter ACLS/peri-arrest management in parallel.",
                ]
            if event == "arrhythmia":
                return [
                    f"Perception Fast Stream detected a malignant arrhythmia or high-risk ECG alert; severity={severity_text}.",
                    "Immediately confirm consistency between ECG, pulse, and arterial pressure, and distinguish unstable tachycardia with a pulse from pulseless VF/pVT/PEA/arrest.",
                    "If unstable or pulseless, do not wait for long-form reasoning; follow the relevant ACLS electrical therapy, CPR, ventilation, and reversible-cause pathway.",
                ]
            return [
                f"Perception Fast Stream triggered a high-priority alert; event={event}; severity={severity_text}.",
                "First actions should be ordered by ABC, oxygenation, ventilation, perfusion, and monitor reliability.",
                "Specific drug, electrical therapy, or airway actions require confirmation by the on-site anesthesiologist.",
            ]

        severity_text = {"critical": "危急", "warning": "警告", "stable": "稳定"}.get(str(severity), str(severity))
        alert = triage.get("high_priority_alert", False)
        alert_text = "是" if bool(alert) else "否"
        if event == "ventilation_etco2":
            return [
                f"Perception Fast Stream 命中 EtCO2/通气高优先级报警，严重程度={severity_text}，高优先级报警={alert_text}。",
                "EtCO2 波形或数值丢失在插管后首先按采样、回路、导管位置和真实无通气/低灌注排查，不能等待慢速图像推理。",
                "若同时出现循环崩溃、无脉搏或恶性心律失常，应立即切入 ACLS 心搏骤停/围骤停路径。",
            ]
        if event == "hypoxemia":
            return [
                f"Perception Fast Stream 识别氧合危险信号，当前 SpO2={vitals.get('SpO2_pct', 'unknown')}，严重程度={severity_text}。",
                "低氧优先级高于麻醉深度和常规病因推理，首轮动作应聚焦 ABC、气道位置、氧源、通气和单肺通气相关可逆因素。",
                "若低氧伴灌注丢失或心律失常，应由人工团队同步进入 ACLS/围骤停处理。",
            ]
        if event == "arrhythmia":
            return [
                f"Perception Fast Stream 命中恶性心律失常/高危 ECG 报警，严重程度={severity_text}。",
                "需要立即确认 ECG 与脉搏/有创压一致，区分有脉搏不稳定心动过速和无脉搏 VF/pVT/PEA/心搏骤停。",
                "不稳定或无脉搏时不等待长程推理，直接按 ACLS 对应电治疗、CPR、通气和可逆病因路径。",
            ]
        return [
            f"Perception Fast Stream 触发高优先级报警，事件={event}，严重程度={severity_text}。",
            "首轮处置按 ABC、氧合、通气、灌注和监测可靠性排序。",
            "具体药物、电治疗或气道动作必须由现场麻醉医生确认执行。",
        ]

    def _rescue_rationale(self, event: str, triage: Dict[str, Any], perception: Dict[str, Any], language: str = "zh") -> str:
        reason = _safe_text(triage.get("route_reason"))
        rules = ", ".join(_as_str_list(triage.get("triggered_rules", [])))
        if _normalize_language(language) == "en":
            return f"Fast Stream triggered Rescue Mode; primary_event={event}; triggered_rules={rules or 'none'}; route_reason={reason or 'high_priority_alert'}."
        return f"Fast Stream 触发 Rescue Mode；primary_event={event}；triggered_rules={rules or 'none'}；route_reason={reason or 'high_priority_alert'}。"

    def _rescue_strategy(self, event: str, language: str = "zh") -> str:
        if _normalize_language(language) == "en":
            if event in {"hypoxemia", "ventilation_etco2"}:
                return "Execute zero-latency ABC priorities: secure oxygenation, airway position, and effective ventilation first; confirm perfusion and reversible causes in parallel; do not wait for Slow Stream or long-form model reasoning."
            if event == "arrhythmia":
                return "Immediately confirm pulse and perfusion; if pulseless or unstable, follow the relevant ACLS pathway with clinician confirmation for electrical therapy and drugs."
            return "Provide a restricted rescue recommendation immediately, stabilize oxygenation, ventilation, and perfusion first, then refine causal assessment."
        if event in {"hypoxemia", "ventilation_etco2"}:
            return "零延迟执行 ABC 优先级：先保障氧合、气道位置和有效通气，再同步确认循环灌注与可逆病因"
        if event == "arrhythmia":
            return "零延迟确认有无脉搏和灌注；若无脉搏或循环不稳，按 ACLS 对应路径处理，并由人工团队确认电治疗和药物。"
        return "零延迟输出受限抢救建议，先稳定氧合、通气和灌注，再补充病因判断。"

    def _rescue_interventions(self, event: str, language: str = "zh") -> List[Dict[str, Any]]:
        if _normalize_language(language) == "en":
            if event == "ventilation_etco2":
                actions = [
                    ("airway_ventilation", "Immediately perform clinician-confirmed oxygenation/ventilation assessment: confirm oxygen source, circuit connections, EtCO2 sampling line, filter, connectors, endotracheal/double-lumen tube position, chest excursion, tidal volume, and airway pressure."),
                    ("monitoring", "Simultaneously verify SpO2, arterial pressure/pulse, airway pressure, and ventilator alarms; if pulse or perfusion is absent, follow the ACLS cardiac arrest algorithm immediately."),
                    ("human_escalation", "Call senior anesthesia/rescue support; pause surgical stimulation if needed and ask surgery to help evaluate pneumothorax, tube displacement, or lung isolation problems."),
                ]
            elif event == "hypoxemia":
                actions = [
                    ("oxygenation", "Immediately use high FiO2 and confirm effective ventilation; check mask/endotracheal/double-lumen tube position, oxygen source, circuit, mucus plug, atelectasis, pneumothorax, and one-lung ventilation factors."),
                    ("monitoring", "Verify SpO2 waveform quality, EtCO2 waveform, airway pressure, tidal volume, bilateral/one-lung ventilation status, and arterial pressure/pulse."),
                    ("human_escalation", "Call for clinician takeover; if hypoxemia is accompanied by hemodynamic instability or malignant arrhythmia, enter ACLS/peri-arrest management immediately."),
                ]
            elif event == "arrhythmia":
                actions = [
                    ("rhythm_pulse_check", "Immediately confirm whether ECG, pulse, and arterial pressure are consistent, and determine pulselessness or instability."),
                    ("acls", "For VF/pVT or any pulseless rhythm, the clinical team follows ACLS cardiac arrest management including CPR, defibrillation/rhythm checks, IV/IO access, drugs, and reversible causes."),
                    ("acls", "For unstable tachycardia with a pulse, the clinical team follows the ACLS unstable tachycardia pathway and considers synchronized cardioversion; polymorphic VT is treated as unstable."),
                ]
            else:
                actions = [
                    ("abc", "Immediately reassess and manage ABC, oxygenation, ventilation, and perfusion in that order."),
                    ("monitoring", "Confirm monitor reliability and consistency among arterial pressure, pulse, SpO2, EtCO2, ECG, and the patient state."),
                    ("human_escalation", "Call for clinician takeover and follow the local rescue guideline."),
                ]
        elif event == "ventilation_etco2":
            actions = [
                ("airway_ventilation", "立即改为人工可确认的氧合/通气评估：确认氧源、呼吸回路连接、EtCO2 采样管、过滤器、接头、气管导管/双腔管位置、胸廓起伏、潮气量和气道压。"),
                ("monitoring", "同时复核 SpO2、动脉压/脉搏、气道压和呼吸机报警；若无脉搏或灌注消失，立即按 ACLS 心搏骤停算法。"),
                ("human_escalation", "通知麻醉上级/抢救团队接管；必要时暂停手术刺激并请求外科配合排查气胸、导管移位或肺隔离问题。"),
            ]
        elif event == "hypoxemia":
            actions = [
                ("oxygenation", "立即给予高 FiO2 并确认有效通气；检查面罩/气管导管/双腔管位置、氧源、回路、痰栓、肺不张、气胸和单肺通气相关因素。"),
                ("monitoring", "同步复核 SpO2 波形质量、EtCO2 波形、气道压、潮气量、双肺/单肺通气状态和有创压/脉搏。"),
                ("human_escalation", "呼叫人工接管；若低氧伴循环不稳或恶性心律失常，立即进入 ACLS/围骤停路径。"),
            ]
        elif event == "arrhythmia":
            actions = [
                ("rhythm_pulse_check", "立即确认 ECG、脉搏和有创压是否一致，判断有无脉搏及循环不稳定特征。"),
                ("acls", "若 VF/pVT 或无脉搏节律，人工团队按 ACLS 心搏骤停算法执行 CPR、除颤/节律复评、IV/IO 通路、药物和可逆病因处理。"),
                ("acls", "若有脉搏但循环不稳，人工团队按 ACLS 不稳定心动过速路径考虑同步电复律；多形性室速按不稳定处理。"),
            ]
        else:
            actions = [
                ("abc", "立即按 ABC、氧合、通气、循环灌注顺序复核并处理。"),
                ("monitoring", "确认监测信号可靠性，复核有创压/脉搏/SpO2/EtCO2/ECG 与患者状态是否一致。"),
                ("human_escalation", "呼叫人工接管并按本地抢救指南处理。"),
            ]
        return [
            {
                "action_type": action_type,
                "description": description,
                "drug_name": None,
                "route": None,
                "dose_or_rate_change": None,
                "requires_human_confirmation": True,
            }
            for action_type, description in actions
        ]

    def _build_rescue_formatted_recommendation(self, decision: Dict[str, Any], payload: Dict[str, Any], language: str = "zh") -> str:
        lang = _normalize_language(language)
        reasoning_lines = decision.get("clinical_reasoning", [])
        if lang == "en":
            reasoning = "\n".join(f"{idx}. {line}" for idx, line in enumerate(_as_str_list(reasoning_lines), 1))
            actions = decision.get("immediate_interventions", [])
            main_action = _format_action(actions[0], 1, language=lang) if actions else "1. Immediately call for clinician takeover and manage by ABC priorities."
            safety_actions = "\n".join(_format_action(item, idx, language=lang) for idx, item in enumerate(actions[1:], 1)) or "1. Continuously reassess oxygenation, ventilation, perfusion, and monitor reliability."
            constraints = "; ".join(_as_str_list(decision.get("drug_or_action_constraints")))
            if constraints:
                safety_actions += f"\nConstraints: {constraints}"
            avoid = "; ".join(_as_str_list(decision.get("interventions_to_avoid")))
            if avoid:
                safety_actions += f"\nAvoid: {avoid}"
            return "\n\n".join(
                [
                    f"[Clinical Reasoning]\n{reasoning}",
                    f"[Overall Strategy]\n{decision.get('strategy', '')}",
                    f"[Interventions]\n(A) Main intervention:\n{main_action}\n\n(B) Concurrent safety handling:\n{safety_actions}",
                    f"[Reassessment]\n{_format_reassessment(decision.get('reassessment_plan'), language=lang)}",
                    f"[Source Excerpt]\n{_format_evidence_excerpt(decision.get('evidence_used') or payload.get('retrieval_evidence'), language=lang)}",
                ]
            )

        reasoning = "\n".join(f"{idx}) {line}" for idx, line in enumerate(_as_str_list(reasoning_lines), 1))
        actions = decision.get("immediate_interventions", [])
        main_action = _format_action(actions[0], 1, language=lang) if actions else "1) 立即呼叫人工接管并按 ABC 优先级处理。"
        safety_actions = "\n".join(_format_action(item, idx, language=lang) for idx, item in enumerate(actions[1:], 1)) or "1) 持续复核氧合、通气、灌注和监测可靠性。"
        constraints = "；".join(_as_str_list(decision.get("drug_or_action_constraints")))
        if constraints:
            safety_actions += f"\n约束：{constraints}"
        avoid = "；".join(_as_str_list(decision.get("interventions_to_avoid")))
        if avoid:
            safety_actions += f"\n避免：{avoid}"
        return "\n\n".join(
            [
                f"【临床推理】\n{reasoning}",
                f"【宏观策略】\n{decision.get('strategy', '')}",
                f"【具体干预】\n（A）主干预：\n{main_action}\n\n（B）同步安全处理：\n{safety_actions}",
                f"【复评环节】\n{_format_reassessment(decision.get('reassessment_plan'), language=lang)}",
                f"【原文摘录】\n{_format_evidence_excerpt(decision.get('evidence_used') or payload.get('retrieval_evidence'), language=lang)}",
            ]
        )

    def run(self, blackboard: Dict[str, Any]) -> Dict[str, Any]:
        evidence = list(blackboard.get("retrieval_evidence", []) or [])
        prompt_payload = {
            "case": blackboard.get("perception", {}).get("normalized_input", {}),
            "perception": blackboard.get("perception", {}),
            "triage": blackboard.get("triage", {}),
            "knowledge_support": blackboard.get("knowledge_support", {}),
            "knowledge_sources": blackboard.get("knowledge_sources", []),
            "retrieval_evidence": evidence,
            "previous_decision": blackboard.get("decision", {}),
            "verification": blackboard.get("verification", {}),
            "revision_context": blackboard.get("revision_context", {}),
            "revision_round": blackboard.get("revision_round", 0),
        }
        if self.client is None:
            return self._fallback_decision(prompt_payload, "decision_model_disabled")
        try:
            return self._model_decision(prompt_payload)
        except Exception as exc:  # noqa: BLE001
            fallback = self._fallback_decision(prompt_payload, f"decision_model_failed: {exc}")
            fallback["model_error"] = str(exc)
            return fallback

    def _model_decision(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        language = self._output_language()
        if language == "en":
            system_prompt = (
                "You are the Decision Agent of AnesAgent v2.0, acting as an attending anesthesiologist decision-support system. "
                "You must output a strict JSON object and no text outside JSON. "
                "You must provide both structured fields and an English terminal-facing clinical report. "
                "All high-risk actions, including drug administration, anesthetic-depth changes, ventilator changes, vasoactive drugs, defibrillation, synchronized cardioversion, pacing, and airway manipulation, "
                "must set human_review_required=true. Specific interventions must include drug name, route, bolus dose or infusion-rate change when applicable; "
                "if dose or route cannot be determined, explicitly require clinician confirmation and do not invent values. "
                "Follow knowledge_support first: local rules, vital-sign severity, event guidance, ACLS, medication guardrails, and evidence policy. Miller is only for evidence explanation and source localization. "
                "Do not fabricate Miller, ACLS, guideline, or drug-label evidence. Source excerpts may only come from retrieval_evidence fields: source_quote/original_excerpt/excerpt/snippet. "
                "If retrieval_evidence has no verbatim excerpt, formatted_recommendation [Source Excerpt] must state that no verbatim excerpt was returned and only locator information is available. "
                "If revision_context is present, produce a revised decision that explicitly fixes verifier concerns while preserving safe parts of the previous decision."
            )
            user_prompt = (
                "Generate a structured anesthesia decision from the blackboard below. Output JSON object only. Required fields: "
                "mode, primary_diagnosis, differential_diagnoses, root_cause_rationale, "
                "clinical_reasoning, strategy, priority_order, immediate_interventions, "
                "interventions_to_avoid, drug_or_action_constraints, reassessment_plan, "
                "evidence_queries, evidence_used, confidence, human_review_required, formatted_recommendation.\n\n"
                "formatted_recommendation must be an English string and must contain these exact section titles:\n"
                "[Clinical Reasoning]\n"
                "[Overall Strategy]\n"
                "[Interventions]\n"
                "[Reassessment]\n"
                "[Source Excerpt]\n\n"
                "Writing requirements:\n"
                "1. In [Clinical Reasoning], use 1., 2., 3. numbering and cover respiration/oxygenation, hemodynamics/perfusion, anesthetic depth/temperature/internal environment as relevant.\n"
                "2. [Overall Strategy] must state the actual decision direction, not generic filler.\n"
                "3. [Interventions] must be split into (A) Main intervention and (B) Concurrent safety handling. Drug interventions must include drug name, route, bolus dose or infusion-rate change; ventilator changes must specify parameter direction.\n"
                "4. [Reassessment] must include reassessment time, target signs, expected course, and backup plan.\n"
                "5. [Source Excerpt] must quote only true excerpts from retrieval_evidence and include page/section locator. If no excerpt exists, provide locator-only wording and do not generate a remembered quote.\n\n"
                "Blackboard:\n"
                + json.dumps(payload, ensure_ascii=False)
            )
        else:
            system_prompt = (
                "你是 AnesAgent v2.0 的 Decision Agent，角色是麻醉主治医师决策支持系统。"
                "你必须输出严格 JSON object，不得输出 Markdown，不得输出 JSON 之外的文字。"
                "你需要同时给出结构化字段和面向终端展示的中文临床报告。"
                "所有高风险动作，包括给药、改变麻醉深度、通气设置、血管活性药、除颤、电复律、起搏、气道操作，"
                "都必须 human_review_required=true，且具体干预必须写清药名、给药途径、单次剂量或泵入速率变化；"
                "如果无法确定剂量或途径，必须写明需要人工确认，不得编造。"
                "必须优先遵循 knowledge_support 中的本地规则、体征严重程度、事件指南、ACLS、用药 guardrail 和证据策略；Miller 只用于循证解释和定位支持。"
                "不得伪造 Miller、ACLS、指南或药物标签证据；原文摘录只能来自 retrieval_evidence 中的 source_quote/original_excerpt/excerpt/snippet。"
                "如果 retrieval_evidence 没有可逐字引用原文，formatted_recommendation 的【原文摘录】必须明确写：未返回可逐字引用原文，仅返回定位信息，需人工核对原书。"
                "如果存在 revision_context，必须基于 Verifier 反馈进行二次修订推理，明确修正上一轮决策的问题，同时保留安全合理部分。"
            )
            user_prompt = (
                "请基于以下 blackboard 生成结构化麻醉决策。必须输出 JSON object，字段必须包括："
                "mode, primary_diagnosis, differential_diagnoses, root_cause_rationale, "
                "clinical_reasoning, strategy, priority_order, immediate_interventions, "
                "interventions_to_avoid, drug_or_action_constraints, reassessment_plan, "
                "evidence_queries, evidence_used, confidence, human_review_required, formatted_recommendation。\n\n"
                "formatted_recommendation 必须是一个中文字符串，并严格包含以下段落标题：\n"
                "【临床推理】\n"
                "【宏观策略】\n"
                "【具体干预】\n"
                "【复评环节】\n"
                "【原文摘录】\n\n"
                "写作要求：\n"
                "1. 【临床推理】用 1)、2)、3) 编号，分别覆盖呼吸与氧合、血流动力学与灌注、麻醉深度/体温/内环境等相关维度。\n"
                "2. 【宏观策略】写总体决策方向，不写空泛套话。\n"
                "3. 【具体干预】分为（A）主干预 和 （B）同步安全处理。药物干预必须写：药名 + 给药途径 + 单次推注剂量或泵入速率变化；呼吸机调整必须写具体参数方向；联合干预需明确是否需要补充。\n"
                "4. 【复评环节】必须写复评时间、目标体征、预期演变、备用方案。\n"
                "5. 【原文摘录】必须引用 retrieval_evidence 中真实存在的原文片段和页码/章节定位；没有原文片段时只写定位信息和未返回可逐字引用原文，不得凭记忆生成英文原句。\n\n"
                "以下是 blackboard：\n"
                + json.dumps(payload, ensure_ascii=False)
            )
        assert self.client is not None
        obj = self.client.chat_json(system_prompt, user_prompt)
        return self.self_check(obj, payload)

    def _fallback_decision(self, payload: Dict[str, Any], reason: str) -> Dict[str, Any]:
        language = self._output_language()
        triage = payload.get("triage", {})
        perception = payload.get("perception", {})
        event = str(triage.get("primary_event", "general_warning"))
        severity = str(triage.get("severity", "stable"))
        mode = "rescue" if bool(triage.get("high_priority_alert")) or severity == "critical" else "routine"
        interventions = self._fallback_interventions(event, mode, language=language)
        if language == "en":
            root_cause = "Conservative candidate assessment generated from Perception Agent vital-sign trends, event severity, and local rules."
            clinical_reasoning = "The Decision Agent model call is unavailable or disabled; a restricted recommendation is generated from deterministic rules and safety priorities."
            constraints = [
                "Specific drugs, doses, infusion rates, cardioversion, defibrillation, and pacing require clinician confirmation.",
                "Do not interpret TCI CT/CP/CE concentrations as mL/h pump rates.",
            ]
            reassessment_time = "30-60 seconds" if mode == "rescue" else "1-3 minutes"
            fallback_plan = ["If the patient worsens or evidence is insufficient, escalate to direct clinician control immediately."]
        else:
            root_cause = "基于 Perception Agent 的体征趋势、事件分级和本地规则生成的保守候选判断。"
            clinical_reasoning = "当前模型调用不可用或未启用，Decision Agent 使用确定性规则和安全优先级生成受限建议。"
            constraints = [
                "具体药物、剂量、泵速、电复律、除颤、起搏均需人工确认。",
                "不得将 TCI CT/CP/CE 浓度误认为 mL/h 泵速。",
            ]
            reassessment_time = "30-60 秒" if mode == "rescue" else "1-3 分钟"
            fallback_plan = ["若恶化或证据不足，立即升级人工接管。"]
        return self.self_check(
            {
                "mode": mode,
                "primary_diagnosis": self._fallback_diagnosis(event, language=language),
                "differential_diagnoses": self._fallback_differentials(event, language=language),
                "root_cause_rationale": root_cause,
                "clinical_reasoning": clinical_reasoning,
                "strategy": self._fallback_strategy(event, mode, language=language),
                "priority_order": self._priority_order(event),
                "immediate_interventions": interventions,
                "interventions_to_avoid": self._interventions_to_avoid(event, language=language),
                "drug_or_action_constraints": constraints,
                "reassessment_plan": {
                    "time_window": reassessment_time,
                    "targets": self._reassessment_targets(event, perception, language=language),
                    "fallback_plan": fallback_plan,
                },
                "evidence_queries": {
                    "miller": [event, "perioperative anesthesia monitoring decision"],
                    "guidelines": ["ACLS 2025" if mode == "rescue" else "perioperative monitoring rules"],
                    "drug_labels": [],
                },
                "evidence_used": payload.get("retrieval_evidence", []),
                "confidence": "low" if "failed" in reason else "medium",
                "human_review_required": True,
                "fallback_reason": reason,
            },
            payload,
        )

    def self_check(self, decision: Dict[str, Any], payload: Dict[str, Any]) -> Dict[str, Any]:
        checked = dict(decision) if isinstance(decision, dict) else {"clinical_reasoning": _safe_text(decision)}
        issues: List[str] = _as_str_list(checked.get("self_check_issues", []))
        interventions = checked.get("immediate_interventions", [])
        if not checked.get("reassessment_plan"):
            issues.append("missing_reassessment_plan")
        if not checked.get("evidence_used"):
            checked["evidence_used"] = payload.get("retrieval_evidence", [])
        if not checked.get("evidence_used"):
            issues.append("missing_evidence_used")
        for item in interventions if isinstance(interventions, list) else []:
            if not isinstance(item, dict):
                continue
            action_values = [value for value in item.values() if value not in (None, "", False)]
            action_text = json.dumps(action_values, ensure_ascii=False).lower()
            risky = any(token in action_text for token in ["drug", "medication", "给药", "用药", "剂量", "dose", "rate", "泵入", "泵注", "推注", "ml/h", "μg/kg", "ug/kg", "除颤", "电复律", "起搏"])
            if risky and not bool(item.get("requires_human_confirmation", False)):
                item["requires_human_confirmation"] = True
                issues.append("high_risk_action_forced_human_confirmation")
        checked["formatted_recommendation"] = build_formatted_recommendation(checked, payload, language=self._output_language())
        if issues:
            checked["recommendation_status"] = "restricted_recommendation"
            checked["human_review_required"] = True
        checked["self_check_issues"] = sorted(set(issues))
        checked["human_review_required"] = _yes(checked.get("human_review_required"))
        return checked

    def _fallback_diagnosis(self, event: str, language: str = "zh") -> str:
        if _normalize_language(language) == "en":
            return {
                "hypoxemia": "perioperative hypoxemia or oxygenation abnormality",
                "ventilation_etco2": "EtCO2 abnormality requiring priority evaluation of ventilation, sampling, and circuit integrity",
                "arrhythmia": "perioperative arrhythmia",
                "hypotension": "perioperative hypotension or inadequate perfusion",
                "hypertension": "perioperative hypertension or stimulation response",
                "depth_of_anesthesia": "possible abnormal anesthetic depth signal",
            }.get(event, "perioperative status requiring further assessment with current vital signs")
        return {
            "hypoxemia": "围术期低氧血症或氧合异常",
            "ventilation_etco2": "EtCO2 异常，需优先排查通气、采样和回路问题",
            "arrhythmia": "围术期心律失常",
            "hypotension": "围术期低血压或灌注不足",
            "hypertension": "围术期高血压或刺激反应",
            "depth_of_anesthesia": "麻醉深度提示异常",
        }.get(event, "围术期状态需结合当前体征继续评估")

    def _fallback_differentials(self, event: str, language: str = "zh") -> List[str]:
        if _normalize_language(language) == "en":
            base = {
                "hypoxemia": ["airway position problem", "one-lung ventilation-related hypoxemia", "mucus plug/atelectasis/pneumothorax", "monitor artifact"],
                "ventilation_etco2": ["sampling line disconnected or blocked", "breathing-circuit leak", "tube position problem", "true hypoventilation or apnea"],
                "hypotension": ["volume deficit or bleeding", "excess anesthetic depth", "vasodilation", "cardiac dysfunction"],
                "hypertension": ["surgical stimulation", "insufficient analgesia or sedation", "hypoxemia or hypercapnia", "blood-pressure measurement error"],
                "arrhythmia": ["hypoxemia or hypercapnia", "electrolyte disturbance", "surgical stimulation", "myocardial ischemia"],
            }
            return base.get(event, ["monitor artifact", "operative-stage change", "anesthetic drug effect"])
        base = {
            "hypoxemia": ["气道位置异常", "单肺通气相关低氧", "痰栓/肺不张/气胸", "监测伪差"],
            "ventilation_etco2": ["采样管脱落或堵塞", "呼吸回路漏气", "导管位置异常", "真实低通气/无通气"],
            "hypotension": ["容量不足或出血", "麻醉过深", "血管扩张", "心功能异常"],
            "hypertension": ["手术刺激", "镇痛镇静不足", "低氧或高碳酸血症", "测压误差"],
            "arrhythmia": ["低氧/高碳酸血症", "电解质异常", "手术刺激", "心肌缺血"],
        }
        return base.get(event, ["监测伪差", "手术阶段变化", "麻醉药物影响"])

    def _fallback_strategy(self, event: str, mode: str, language: str = "zh") -> str:
        if _normalize_language(language) == "en":
            if mode == "rescue":
                return "Manage first by ABC, oxygenation, ventilation, perfusion, ACLS, and safety redlines while calling for clinician takeover."
            if event == "depth_of_anesthesia":
                return "Integrate BIS, blood pressure, heart rate, movement, and surgical stimulation; do not make large anesthetic changes from BIS alone."
            return "Add evidence, recheck monitor reliability, and adjust in small steps."
        if mode == "rescue":
            return "先按 ABC、氧合、通气、灌注和 ACLS/安全红线处理，同时呼叫人工接管。"
        if event == "depth_of_anesthesia":
            return "综合 BIS、血压、心率、体动和手术刺激，不单凭 BIS 大幅调整麻醉。"
        return "补充证据、复核监测可靠性，并小步调整策略。"

    def _priority_order(self, event: str) -> List[str]:
        if event in {"hypoxemia", "ventilation_etco2"}:
            return ["oxygenation", "airway", "ventilation", "circulation", "root_cause"]
        if event in {"hypotension", "arrhythmia"}:
            return ["circulation", "oxygenation", "ventilation", "reversible_causes"]
        return ["monitor_reliability", "patient_context", "procedure_stage", "reassessment"]

    def _fallback_interventions(self, event: str, mode: str, language: str = "zh") -> List[Dict[str, Any]]:
        if _normalize_language(language) == "en":
            if event == "ventilation_etco2":
                actions = ["Check the EtCO2 sampling line, filter, connectors, and breathing circuit", "Confirm tube position, chest excursion, tidal volume, and airway pressure"]
            elif event == "hypoxemia":
                actions = ["Prioritize oxygenation, airway, and ventilation", "Check one-lung ventilation, tube position, mucus plug, atelectasis, or pneumothorax"]
            elif event == "hypotension":
                actions = ["Recheck blood-pressure measurement reliability", "Assess bleeding, volume status, anesthetic depth, and cardiac function"]
            elif event == "arrhythmia":
                actions = ["Confirm ECG consistency with pulse and arterial pressure", "If circulation is unstable, enter ACLS rescue pathway with clinician takeover"]
            else:
                actions = ["Recheck monitor reliability", "Reassess with operative stage and anesthetic maintenance status"]
        elif event == "ventilation_etco2":
            actions = ["检查 EtCO2 采样管、过滤器、接头和呼吸回路", "确认导管位置、胸廓起伏、潮气量和气道压"]
        elif event == "hypoxemia":
            actions = ["优先处理氧合、气道和通气", "检查单肺通气、导管位置、痰栓、肺不张或气胸"]
        elif event == "hypotension":
            actions = ["复核测压可靠性", "评估出血、容量状态、麻醉深度和心功能"]
        elif event == "arrhythmia":
            actions = ["确认 ECG 与脉搏/有创压一致", "若循环不稳，进入 ACLS 抢救路径并人工接管"]
        else:
            actions = ["复核监测可靠性", "结合手术阶段和麻醉药物维持状态复评"]
        return [
            {
                "action_type": "monitoring" if idx == 0 else "airway",
                "description": action,
                "drug_name": None,
                "route": None,
                "dose_or_rate_change": None,
                "requires_human_confirmation": mode == "rescue",
            }
            for idx, action in enumerate(actions)
        ]

    def _interventions_to_avoid(self, event: str, language: str = "zh") -> List[str]:
        if _normalize_language(language) == "en":
            avoid = ["Avoid generating autonomous orders or automatic drug delivery when evidence is insufficient."]
            if event in {"hypoxemia", "ventilation_etco2"}:
                avoid.append("Do not make deepening anesthesia the first response before airway/ventilation problems are excluded.")
            if event == "hypotension":
                avoid.append("Avoid prioritizing large anesthetic-depth increases before low perfusion is corrected.")
            return avoid
        avoid = ["避免在证据不足时输出自动医嘱或自动给药。"]
        if event in {"hypoxemia", "ventilation_etco2"}:
            avoid.append("不要在气道/通气问题未排除前仅以加深麻醉作为首要处理。")
        if event == "hypotension":
            avoid.append("低灌注未纠正前避免优先大幅加深麻醉。")
        return avoid

    def _reassessment_targets(self, event: str, perception: Dict[str, Any], language: str = "zh") -> List[str]:
        if event in {"hypoxemia", "ventilation_etco2"}:
            return ["SpO2", "EtCO2 waveform", "airway pressure", "tidal volume"] if _normalize_language(language) == "en" else ["SpO2", "EtCO2 波形", "气道压", "潮气量"]
        if event in {"hypotension", "hypertension"}:
            return ["MAP", "SBP/DBP", "HR", "bleeding/volume status"] if _normalize_language(language) == "en" else ["MAP", "SBP/DBP", "HR", "出血/容量状态"]
        if event == "depth_of_anesthesia":
            return ["BIS", "HR", "BP", "movement", "surgical stimulation"] if _normalize_language(language) == "en" else ["BIS", "HR", "BP", "体动", "手术刺激"]
        return list(perception.get("vitals", {}).keys())[:5]
