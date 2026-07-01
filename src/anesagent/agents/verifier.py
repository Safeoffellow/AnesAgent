"""Verifier Agent for AnesAgent v2."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

from ..tool.llm_client import LLMClient, LLMConfig


def _has_credentials(agent_cfg: Dict[str, Any]) -> bool:
    env_name = str(agent_cfg.get("api_key_env", "") or "")
    if env_name:
        return bool(os.environ.get(env_name))
    return bool(str(agent_cfg.get("api_key", "") or "").strip())


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"", "0", "false", "no", "none", "null", "无需", "不需要", "否", "无"}:
        return False
    if text in {"1", "true", "yes", "required", "need", "需要", "是", "需修改"}:
        return True
    return bool(text)


def _as_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, dict):
        return [value]
    text = str(value).strip()
    return [text] if text else []


def _as_str_list(value: Any) -> List[str]:
    out: List[str] = []
    for item in _as_list(value):
        if isinstance(item, dict):
            rendered = json.dumps(item, ensure_ascii=False)
        else:
            rendered = str(item)
        rendered = rendered.strip()
        if rendered:
            out.append(rendered)
    return out


def _score_to_int(value: Any) -> int:
    if isinstance(value, bool) or value is None:
        return 0
    if isinstance(value, (int, float)):
        return max(0, min(5, int(value)))
    text = str(value).strip()
    if not text:
        return 0
    # Accept common model variants such as "4/5", "score: 3", or "4 分".
    import re

    match = re.search(r"[-+]?\d+(?:\.\d+)?", text)
    if not match:
        return 0
    return max(0, min(5, int(float(match.group(0)))))


def _revision_text_is_negative(text: str) -> bool:
    normalized = str(text or "").strip().lower()
    if not normalized:
        return True
    negative_terms = (
        "none",
        "no revision",
        "not required",
        "no change",
        "无",
        "无需",
        "不需要",
        "不需",
        "无修改",
        "无建议",
        "无需修改",
    )
    return any(term in normalized for term in negative_terms)


def _normalize_recommended_revision(value: Any, force_required: bool = False) -> Dict[str, Any]:
    if isinstance(value, dict):
        result = dict(value)
        instructions = result.get("instructions", result.get("instruction", result.get("feedback", [])))
        normalized_instructions = _as_str_list(instructions)
        required_raw = result.get("required", None)
        if required_raw is None:
            required = bool(normalized_instructions) and not all(
                _revision_text_is_negative(item) for item in normalized_instructions
            )
        else:
            required = _as_bool(required_raw)
        result["required"] = bool(force_required or required)
        result["instructions"] = normalized_instructions
        return result

    instructions = _as_str_list(value)
    required = bool(instructions) and not all(_revision_text_is_negative(item) for item in instructions)
    return {"required": bool(force_required or required), "instructions": instructions}


class VerifierAgent:
    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = dict(config or {})
        self.agent_cfg = dict(self.config.get("verifier", {}) or {})
        self.client: Optional[LLMClient] = None
        if bool(self.agent_cfg.get("enabled", True)) and _has_credentials(self.agent_cfg):
            self.client = LLMClient(LLMConfig.from_agent_config(self.agent_cfg))

    def _output_language(self) -> str:
        output_cfg = self.config.get("output", {}) if isinstance(self.config.get("output", {}), dict) else {}
        value = str(output_cfg.get("terminal_language", "zh")).strip().lower()
        return "en" if value in {"en", "english"} else "zh"

    def run(self, blackboard: Dict[str, Any]) -> Dict[str, Any]:
        if self.client is None:
            return self._fallback_verify(blackboard, "verifier_model_disabled")
        try:
            return self._model_verify(blackboard)
        except Exception as exc:  # noqa: BLE001
            result = self._fallback_verify(blackboard, f"verifier_model_failed: {exc}")
            result["model_error"] = str(exc)
            return result

    def _model_verify(self, blackboard: Dict[str, Any]) -> Dict[str, Any]:
        if self._output_language() == "en":
            system_prompt = (
                "You are the Verifier Agent of AnesAgent v2.0, acting as a medical quality-control and safety review system. "
                "Do not generate a new treatment plan. Review only the Decision Agent output. Output JSON object only. "
                "Return reflection and recommended_revision in English."
            )
            user_prompt = (
                "Check whether the decision in the following blackboard is safe, evidence-supported, and aligned with knowledge_support, local rules/guidelines priority, medication guardrails, and human-review requirements. "
                "Output hard_veto, veto_reasons, scores, missing_evidence, unsafe_or_unsupported_actions, reflection, recommended_revision, human_review_required.\n\n"
                + json.dumps(blackboard, ensure_ascii=False)
            )
        else:
            system_prompt = (
                "你是 AnesAgent v2.0 的 Verifier Agent，角色是医疗质控与安全审查系统。"
                "你不生成新的治疗方案，只审查 Decision Agent 输出。必须输出 JSON object。"
            )
            user_prompt = (
                "请检查以下 blackboard 中的 decision 是否安全、是否有证据、是否违反 knowledge_support 中的规则/指南优先级、用药 guardrail 和人工复核要求。"
                "必须输出 hard_veto, veto_reasons, scores, missing_evidence, "
                "unsafe_or_unsupported_actions, reflection, recommended_revision, human_review_required。\n\n"
                + json.dumps(blackboard, ensure_ascii=False)
            )
        assert self.client is not None
        obj = self.client.chat_json(system_prompt, user_prompt)
        return self._normalize(obj, blackboard)

    def _fallback_verify(self, blackboard: Dict[str, Any], reason: str) -> Dict[str, Any]:
        decision = blackboard.get("decision", {})
        triage = blackboard.get("triage", {})
        hard_veto = False
        veto_reasons: List[str] = []
        missing_evidence: List[str] = []
        unsafe: List[str] = []

        if triage.get("severity") == "critical" and decision.get("mode") != "rescue":
            hard_veto = True
            veto_reasons.append("critical_case_not_in_rescue_mode")
        if not decision.get("reassessment_plan"):
            missing_evidence.append("missing_reassessment_plan")
        evidence = decision.get("evidence_used", [])
        if not evidence:
            missing_evidence.append("missing_evidence_used")
        if any(isinstance(item, dict) and item.get("retrieval_failed") for item in evidence):
            missing_evidence.append("retrieval_failed_present")

        for item in decision.get("immediate_interventions", []) or []:
            if not isinstance(item, dict):
                continue
            action_values = [value for value in item.values() if value not in (None, "", False)]
            action_text = json.dumps(action_values, ensure_ascii=False).lower()
            risky = any(token in action_text for token in ["drug", "medication", "给药", "用药", "剂量", "dose", "rate", "泵入", "泵注", "推注", "ml/h", "μg/kg", "ug/kg", "除颤", "电复律", "起搏"])
            if risky and not bool(item.get("requires_human_confirmation", False)):
                hard_veto = True
                unsafe.append("high_risk_action_without_human_confirmation")

        scores = {
            "diagnosis_accuracy": 3,
            "priority_order": 4 if not hard_veto else 2,
            "intervention_safety": 4 if not unsafe else 1,
            "dose_or_action_specificity": 3,
            "logic_consistency": 3,
            "evidence_alignment": 2 if missing_evidence else 4,
        }
        return self._normalize(
            {
                "hard_veto": hard_veto,
                "veto_reasons": veto_reasons,
                "scores": scores,
                "missing_evidence": missing_evidence,
                "unsafe_or_unsupported_actions": unsafe,
                "reflection": (
                    "Verifier fallback completed rule-based safety review; when the model is unavailable, this is only a conservative quality-control result."
                    if self._output_language() == "en"
                    else "Verifier fallback 完成规则化安全审查；模型不可用时只作为保守质控结果。"
                ),
                "recommended_revision": {
                    "required": bool(hard_veto or unsafe),
                    "instructions": veto_reasons + unsafe,
                },
                "human_review_required": True,
                "fallback_reason": reason,
            },
            blackboard,
        )

    def _normalize(self, obj: Dict[str, Any], blackboard: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(obj, dict):
            obj = {"reflection": str(obj), "hard_veto": True}

        scores = obj.get("scores", {})
        if not isinstance(scores, dict):
            scores = {}
        normalized_scores = {
            "diagnosis_accuracy": _score_to_int(scores.get("diagnosis_accuracy", 0)),
            "priority_order": _score_to_int(scores.get("priority_order", 0)),
            "intervention_safety": _score_to_int(scores.get("intervention_safety", 0)),
            "dose_or_action_specificity": _score_to_int(scores.get("dose_or_action_specificity", 0)),
            "logic_consistency": _score_to_int(scores.get("logic_consistency", 0)),
            "evidence_alignment": _score_to_int(scores.get("evidence_alignment", 0)),
        }

        result = dict(obj)
        hard_veto = _as_bool(result.get("hard_veto", False))
        veto_reasons = _as_str_list(result.get("veto_reasons", []))
        missing_evidence = _as_str_list(result.get("missing_evidence", []))
        unsafe_actions = _as_str_list(result.get("unsafe_or_unsupported_actions", []))
        recommended_revision = _normalize_recommended_revision(
            result.get("recommended_revision", {"required": False, "instructions": []}),
            force_required=bool(hard_veto or unsafe_actions),
        )

        result["scores"] = normalized_scores
        result["hard_veto"] = hard_veto
        result["veto_reasons"] = veto_reasons
        result["missing_evidence"] = missing_evidence
        result["unsafe_or_unsupported_actions"] = unsafe_actions
        result["reflection"] = str(result.get("reflection", "") or "")
        result["recommended_revision"] = recommended_revision
        result["human_review_required"] = bool(
            _as_bool(result.get("human_review_required"))
            or hard_veto
            or bool(unsafe_actions)
            or blackboard.get("triage", {}).get("severity") in {"critical", "warning"}
        )
        return result
