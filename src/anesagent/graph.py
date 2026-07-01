"""AnesAgent v2.0 three-agent workflow."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

from .agents.decision import DecisionAgent
from .agents.perception import PerceptionAgent
from .agents.verifier import VerifierAgent
from .state import AnesAgentV2State, append_audit, append_tool_error, load_workflow_config, resolve_repo_path
from .tool.registry import ToolRegistry


def _mask_api_base(value: Any) -> str:
    return str(value or "")


def _env_available(config: Dict[str, Any]) -> bool:
    import os

    env_name = str(config.get("api_key_env", "") or "")
    if env_name:
        return bool(os.environ.get(env_name))
    return bool(str(config.get("api_key", "") or "").strip())


def _as_lines(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return "；".join(str(x) for x in value if str(x).strip())
    if isinstance(value, dict):
        return ", ".join(f"{k}={v}" for k, v in value.items())
    return str(value)


def _elapsed_ms(started_at: float) -> float:
    return round((time.perf_counter() - started_at) * 1000, 3)


def _path_info(name: str, path: str | Path, kind: str, role: str) -> Dict[str, Any]:
    resolved = resolve_repo_path(path)
    return {
        "name": name,
        "kind": kind,
        "role": role,
        "path": str(path),
        "resolved_path": str(resolved),
        "exists": resolved.exists(),
    }


class AnesAgentV2Workflow:
    """Perception -> Decision -> Verifier workflow with safety-gate fallback."""

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.config = dict(config or load_workflow_config())
        self.perception_agent = PerceptionAgent(self.config)
        self.decision_agent = DecisionAgent(self.config)
        self.verifier_agent = VerifierAgent(self.config)
        self.tool_registry = ToolRegistry(self.config)
        self._compiled_app: Any = None

    def initial_state(self, row_or_case: Dict[str, Any]) -> AnesAgentV2State:
        return {
            "raw_input": dict(row_or_case or {}),
            "config": self.config,
            "caseid": row_or_case.get("caseid") if isinstance(row_or_case, dict) else None,
            "blackboard": {},
            "perception": {},
            "triage": {},
            "retrieval_evidence": [],
            "knowledge_support": {},
            "workflow_path": "unrouted",
            "decision": {},
            "verification": {},
            "safety_gate": {},
            "final_report": {},
            "audit_trail": [],
            "tool_errors": [],
            "revision_round": 0,
        }

    def invoke(self, row_or_case: Dict[str, Any]) -> AnesAgentV2State:
        app = self.compile()
        started_at = time.perf_counter()
        state = self.initial_state(row_or_case)
        state["runtime"] = {"started_perf_counter": started_at}
        result = app.invoke(state)
        finished_at = time.perf_counter()
        audit = result.get("audit_trail", []) if isinstance(result, dict) else []
        node_durations = []
        if isinstance(audit, list):
            for item in audit:
                if isinstance(item, dict) and "duration_ms" in item:
                    node_durations.append(
                        {
                            "stage": item.get("stage", "unknown"),
                            "duration_ms": item.get("duration_ms"),
                        }
                    )
        runtime = {
            "total_runtime_ms": round((finished_at - started_at) * 1000, 3),
            "total_runtime_s": round(finished_at - started_at, 6),
            "node_count": len(node_durations),
            "node_durations_ms": node_durations,
        }
        result["runtime"] = runtime
        report = result.get("final_report")
        if isinstance(report, dict):
            report["runtime"] = runtime
            trace = report.setdefault("workflow_trace", {})
            if isinstance(trace, dict):
                trace["runtime"] = runtime
        return result

    def compile(self) -> Any:
        if self._compiled_app is not None:
            return self._compiled_app
        try:
            from langgraph.graph import END, START, StateGraph  # type: ignore

            graph = StateGraph(AnesAgentV2State)
            graph.add_node("case_intake", self.case_intake)
            graph.add_node("perception_pretriage_agent", self.perception_text_or_image)
            graph.add_node("fast_rescue_guideline_support", self.fast_rescue_guideline_support)
            graph.add_node("slow_or_normal_tool_support", self.knowledge_support)
            graph.add_node("decision_rescue_fast", self.decision_rescue_fast)
            graph.add_node("decision_normal_deep", self.decision_node)
            graph.add_node("decision_self_check", self.decision_self_check)
            graph.add_node("verifier_agent", self.verifier_node)
            graph.add_node("revision_gate", self.revision_gate_node)
            graph.add_node("final_safety_gate", self.final_safety_gate)
            graph.add_node("report_assembler", self.report_assembler)

            graph.add_edge(START, "case_intake")
            graph.add_edge("case_intake", "perception_pretriage_agent")
            graph.add_conditional_edges(
                "perception_pretriage_agent",
                self._route_after_perception,
                {"fast_rescue": "fast_rescue_guideline_support", "normal_deep": "slow_or_normal_tool_support"},
            )
            graph.add_edge("fast_rescue_guideline_support", "decision_rescue_fast")
            graph.add_edge("decision_rescue_fast", "decision_self_check")
            graph.add_edge("slow_or_normal_tool_support", "decision_normal_deep")
            graph.add_edge("decision_normal_deep", "decision_self_check")
            graph.add_conditional_edges(
                "decision_self_check",
                self._route_after_self_check,
                {"skip_verifier": "final_safety_gate", "verify": "verifier_agent"},
            )
            graph.add_conditional_edges(
                "verifier_agent",
                self._route_after_verifier,
                {"revise": "revision_gate", "finalize": "final_safety_gate"},
            )
            graph.add_conditional_edges(
                "revision_gate",
                self._route_after_revision_gate,
                {"slow_or_normal_tool_support": "slow_or_normal_tool_support", "final_safety_gate": "final_safety_gate"},
            )
            graph.add_edge("final_safety_gate", "report_assembler")
            graph.add_edge("report_assembler", END)
            self._compiled_app = graph.compile()
            return self._compiled_app
        except Exception:
            self._compiled_app = _SequentialV2App(self)
            return self._compiled_app

    def case_intake(self, state: AnesAgentV2State) -> AnesAgentV2State:
        started_at = time.perf_counter()
        next_state = deepcopy(state)
        append_audit(next_state, "case_intake", caseid=next_state.get("caseid"), duration_ms=_elapsed_ms(started_at))
        return next_state

    def perception_text_or_image(self, state: AnesAgentV2State) -> AnesAgentV2State:
        started_at = time.perf_counter()
        next_state = deepcopy(state)
        result = self.perception_agent.run(next_state.get("raw_input", {}))
        next_state["perception"] = result["perception"]
        next_state["triage"] = result["triage"]
        next_state["caseid"] = result["perception"].get("caseid") or next_state.get("caseid")
        next_state["workflow_path"] = self._route_after_perception(next_state)
        next_state["blackboard"] = self._build_blackboard(next_state)
        append_audit(
            next_state,
            "perception_pretriage_agent",
            primary_event=next_state["triage"].get("primary_event"),
            severity=next_state["triage"].get("severity"),
            duration_ms=_elapsed_ms(started_at),
        )
        return next_state

    def fast_rescue_guideline_support(self, state: AnesAgentV2State) -> AnesAgentV2State:
        started_at = time.perf_counter()
        next_state = deepcopy(state)
        next_state["workflow_path"] = "fast_rescue"
        knowledge_sources = self._knowledge_source_inventory()
        next_state["knowledge_sources"] = knowledge_sources
        next_state["retrieval_evidence"] = self._build_rescue_evidence(next_state)
        next_state["knowledge_support"] = self._build_rescue_knowledge_support_bundle(
            next_state,
            evidence=next_state["retrieval_evidence"],
            knowledge_sources=knowledge_sources,
        )
        next_state["blackboard"] = self._build_blackboard(next_state)
        append_audit(
            next_state,
            "fast_rescue_guideline_support",
            evidence_count=len(next_state.get("retrieval_evidence", [])),
            knowledge_source_count=len(knowledge_sources),
            duration_ms=_elapsed_ms(started_at),
        )
        return next_state

    def knowledge_support(self, state: AnesAgentV2State) -> AnesAgentV2State:
        started_at = time.perf_counter()
        next_state = deepcopy(state)
        next_state["workflow_path"] = "normal_deep"
        next_state["blackboard"] = self._build_blackboard(next_state)
        miller_query = self.decision_agent.rewrite_miller_query(next_state.get("blackboard", {}))
        next_state["miller_query"] = miller_query
        next_state["blackboard"] = self._build_blackboard(next_state)
        evidence = self.decision_agent.retrieve_evidence(next_state.get("blackboard", {}))
        next_state["retrieval_evidence"] = evidence
        knowledge_sources = self._knowledge_source_inventory()
        next_state["knowledge_sources"] = knowledge_sources
        next_state["knowledge_support"] = self._build_knowledge_support_bundle(
            next_state,
            evidence=evidence,
            knowledge_sources=knowledge_sources,
        )
        if any(item.get("retrieval_failed") for item in evidence if isinstance(item, dict)):
            append_tool_error(next_state, "miller_retriever", "retrieval_failed")
        next_state["blackboard"] = self._build_blackboard(next_state)
        loaded_items = next_state.get("knowledge_support", {}).get("loaded_rule_guideline_count", 0)
        append_audit(
            next_state,
            "knowledge_support",
            evidence_count=len(evidence),
            knowledge_source_count=len(knowledge_sources),
            loaded_rule_guideline_count=loaded_items,
            duration_ms=_elapsed_ms(started_at),
        )
        return next_state

    def decision_rescue_fast(self, state: AnesAgentV2State) -> AnesAgentV2State:
        started_at = time.perf_counter()
        next_state = deepcopy(state)
        next_state["workflow_path"] = "fast_rescue"
        decision = self.decision_agent.run_rescue_fast(next_state.get("blackboard", {}))
        next_state["decision"] = decision
        next_state["blackboard"] = self._build_blackboard(next_state)
        append_audit(
            next_state,
            "decision_rescue_fast",
            mode=decision.get("mode"),
            execution_path=decision.get("execution_path"),
            human_review_required=decision.get("human_review_required"),
            duration_ms=_elapsed_ms(started_at),
        )
        return next_state

    def decision_node(self, state: AnesAgentV2State) -> AnesAgentV2State:
        started_at = time.perf_counter()
        next_state = deepcopy(state)
        decision = self.decision_agent.run(next_state.get("blackboard", {}))
        next_state["decision"] = decision
        next_state["blackboard"] = self._build_blackboard(next_state)
        append_audit(
            next_state,
            "decision_agent",
            mode=decision.get("mode"),
            human_review_required=decision.get("human_review_required"),
            duration_ms=_elapsed_ms(started_at),
        )
        return next_state

    def decision_self_check(self, state: AnesAgentV2State) -> AnesAgentV2State:
        started_at = time.perf_counter()
        next_state = deepcopy(state)
        decision = self.decision_agent.self_check(next_state.get("decision", {}), next_state.get("blackboard", {}))
        next_state["decision"] = decision
        next_state["blackboard"] = self._build_blackboard(next_state)
        append_audit(next_state, "decision_self_check", issues=decision.get("self_check_issues", []), duration_ms=_elapsed_ms(started_at))
        return next_state

    def verifier_node(self, state: AnesAgentV2State) -> AnesAgentV2State:
        started_at = time.perf_counter()
        next_state = deepcopy(state)
        verification = self.verifier_agent.run(next_state.get("blackboard", {}))
        next_state["verification"] = verification
        next_state["blackboard"] = self._build_blackboard(next_state)
        append_audit(
            next_state,
            "verifier_agent",
            hard_veto=verification.get("hard_veto"),
            human_review_required=verification.get("human_review_required"),
            duration_ms=_elapsed_ms(started_at),
        )
        return next_state

    def revision_gate_node(self, state: AnesAgentV2State) -> AnesAgentV2State:
        started_at = time.perf_counter()
        next_state = deepcopy(state)
        next_state["revision_round"] = int(next_state.get("revision_round", 0)) + 1
        verification = next_state.get("verification", {}) if isinstance(next_state.get("verification", {}), dict) else {}
        feedback = verification.get("recommended_revision", {})
        next_state["revision_context"] = {
            "revision_round": next_state["revision_round"],
            "recommended_revision": feedback,
            "verifier_reflection": verification.get("reflection", ""),
            "missing_evidence": verification.get("missing_evidence", []),
            "failure_reasons": verification.get("failure_reasons", []),
            "hard_veto": verification.get("hard_veto", False),
            "previous_decision": next_state.get("decision", {}),
            "instruction": "Re-run Miller support if needed, then ask Decision Agent to produce a revised decision rather than only annotating the old one.",
        }
        decision = dict(next_state.get("decision", {}))
        decision["verifier_revision_feedback"] = feedback
        decision["recommendation_status"] = "revision_requested"
        decision["human_review_required"] = True
        next_state["decision"] = decision
        next_state["blackboard"] = self._build_blackboard(next_state)
        append_audit(
            next_state,
            "revision_gate",
            revision_round=next_state["revision_round"],
            will_rerun_decision=True,
            duration_ms=_elapsed_ms(started_at),
        )
        return next_state

    def final_safety_gate(self, state: AnesAgentV2State) -> AnesAgentV2State:
        started_at = time.perf_counter()
        next_state = deepcopy(state)
        triage = next_state.get("triage", {})
        decision = next_state.get("decision", {})
        verification = next_state.get("verification", {})
        blocking = []
        warnings = []
        if verification.get("hard_veto"):
            blocking.extend(verification.get("veto_reasons", []) or ["verifier_hard_veto"])
        if triage.get("severity") == "critical":
            warnings.append("critical_case_requires_human_review")
        if decision.get("mode") == "rescue":
            warnings.append("rescue_mode_requires_human_review")
        if any(isinstance(item, dict) and item.get("retrieval_failed") for item in next_state.get("retrieval_evidence", [])):
            warnings.append("retrieval_failed")

        safety = {
            "approved_for_report": True,
            "clinical_action_allowed": False,
            "human_review_required": bool(
                blocking
                or warnings
                or decision.get("human_review_required")
                or verification.get("human_review_required")
            ),
            "blocking_reasons": blocking,
            "warnings": warnings,
        }
        next_state["safety_gate"] = safety
        next_state["blackboard"] = self._build_blackboard(next_state)
        append_audit(next_state, "final_safety_gate", human_review_required=safety["human_review_required"], duration_ms=_elapsed_ms(started_at))
        return next_state

    def report_assembler(self, state: AnesAgentV2State) -> AnesAgentV2State:
        started_at = time.perf_counter()
        next_state = deepcopy(state)
        append_audit(next_state, "report_assembler", duration_ms=_elapsed_ms(started_at))
        workflow_trace = self._build_workflow_trace(next_state)
        formatted_final_report = self._build_formatted_final_report(next_state)
        compact_trace = deepcopy(workflow_trace) if isinstance(workflow_trace, dict) else {}
        knowledge_trace = compact_trace.get("knowledge_support", {}) if isinstance(compact_trace.get("knowledge_support", {}), dict) else {}
        knowledge_trace.pop("deployed_knowledge_sources", None)
        knowledge_trace.pop("rule_guideline_support", None)
        compact_trace["knowledge_support"] = knowledge_trace

        report = {
            "caseid": next_state.get("caseid"),
            "workflow_version": self.config.get("workflow_version", "anesagent_v2.0-draft"),
            "workflow_trace": compact_trace,
            "workflow_path": next_state.get("workflow_path", ""),
            "case_summary": self._case_summary(next_state),
            "triage": {
                "primary_event": next_state.get("triage", {}).get("primary_event"),
                "severity": next_state.get("triage", {}).get("severity"),
                "high_priority_alert": next_state.get("triage", {}).get("high_priority_alert"),
                "triggered_rules": next_state.get("triage", {}).get("triggered_rules", []),
            },
            "perception_summary": {
                "source": next_state.get("perception", {}).get("source"),
                "vitals": next_state.get("perception", {}).get("vitals", {}),
                "executed_streams": (next_state.get("perception", {}).get("streams", {}) or {}).get("executed_streams", []),
                "final_route": (next_state.get("perception", {}).get("streams", {}) or {}).get("final_route"),
            },
            "miller_query": next_state.get("miller_query", {}),
            "retrieval_evidence": next_state.get("retrieval_evidence", []),
            "decision": next_state.get("decision", {}),
            "verification": next_state.get("verification", {}),
            "safety_gate": next_state.get("safety_gate", {}),
            "formatted_final_report": formatted_final_report,
            "human_review_required": next_state.get("safety_gate", {}).get("human_review_required", True),
            "clinical_safety_notice": "Clinical decision support only; not an autonomous order.",
            "runtime": next_state.get("runtime", {}),
            "tool_errors": next_state.get("tool_errors", []),
        }
        if bool(self.config.get("output", {}).get("include_debug_trace", False)):
            report["workflow_trace"] = workflow_trace
            report["knowledge_support"] = next_state.get("knowledge_support", {})
            report["knowledge_sources"] = next_state.get("knowledge_sources", self._knowledge_source_inventory())
            report["audit_trail"] = next_state.get("audit_trail", [])
        next_state["final_report"] = report
        return next_state

    def _build_rescue_evidence(self, state: AnesAgentV2State) -> List[Dict[str, Any]]:
        triage = state.get("triage", {}) if isinstance(state.get("triage", {}), dict) else {}
        event = str(triage.get("primary_event", "general_warning"))
        algorithm_key = self._select_acls_algorithm(event, triage)
        acls_data = self._load_acls_guideline_data()
        algorithm = (acls_data.get("algorithms", {}) or {}).get(algorithm_key, {}) if isinstance(acls_data, dict) else {}
        source_ref = {}
        refs = algorithm.get("source_refs", []) if isinstance(algorithm, dict) else []
        if refs and isinstance(refs[0], dict):
            source_ref = refs[0]
        quote = self._select_rescue_quote(event)
        evidence: List[Dict[str, Any]] = [
            {
                "source": "AHA ACLS 2025",
                "source_type": "acls_guideline",
                "section": source_ref.get("section", algorithm_key),
                "algorithm": algorithm_key,
                "source_quote": quote,
                "local_path": source_ref.get(
                    "local_path",
                    "/data/workspace/AnesKB/data/raw/aha_acls/2025/aha_2025_adult_advanced_life_support.html",
                ),
                "retrieval_mode": "local_yaml_rescue_lookup",
            }
        ]
        for item in triage.get("high_priority_alerts", []) or []:
            if isinstance(item, dict) and item.get("basis"):
                evidence.append(
                    {
                        "source": "vital_threshold_alerts",
                        "source_type": "local_monitoring_rule",
                        "section": item.get("id", "high_priority_alert"),
                        "source_quote": item.get("basis"),
                        "local_path": self.config.get("rules", {}).get(
                            "vital_threshold_alerts_path",
                            "data/rules/vital_threshold_alerts.yaml",
                        ),
                        "retrieval_mode": "local_yaml_rule_lookup",
                    }
                )
        if len(evidence) == 1:
            for item in triage.get("events", []) or []:
                if isinstance(item, dict) and item.get("basis"):
                    evidence.append(
                        {
                            "source": "vital_threshold_alerts",
                            "source_type": "local_monitoring_rule",
                            "section": item.get("rule_id", item.get("event_type", "event_detection")),
                            "source_quote": item.get("basis"),
                            "local_path": self.config.get("rules", {}).get(
                                "vital_threshold_alerts_path",
                                "data/rules/vital_threshold_alerts.yaml",
                            ),
                            "retrieval_mode": "local_yaml_rule_lookup",
                        }
                    )
                    break
        return evidence

    def _build_rescue_knowledge_support_bundle(
        self,
        state: AnesAgentV2State,
        evidence: List[Dict[str, Any]],
        knowledge_sources: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        bundle = self._build_knowledge_support_bundle(state, evidence=evidence, knowledge_sources=knowledge_sources)
        bundle["execution_policy"] = {
            "path": "fast_rescue",
            "llm_planner": "skipped",
            "slow_stream": "skipped",
            "miller_retrieval": "skipped",
            "verifier_llm": "skipped",
            "reason": "zero_latency_alert_requires_immediate_rescue_output",
        }
        bundle["retrieval_support"] = {
            "use_miller": False,
            "rescue_guideline_lookup": True,
            "miller_skipped_reason": "fast_rescue_zero_latency_path",
            "evidence_count": len(evidence),
            "retrieval_failed": False,
        }
        for item in bundle.get("tool_calls", []):
            if isinstance(item, dict) and str(item.get("tool", "")).startswith("miller"):
                item["status"] = "skipped_for_fast_rescue"
                item["role"] = "skipped because rescue path must not wait for long textbook retrieval"
                item["evidence_count"] = 0
                item["source_quote_count"] = 0
        bundle.setdefault("tool_calls", []).append(
            {
                "tool": "rescue_guideline_lookup",
                "status": "completed",
                "source": self.config.get("guidelines", {}).get("clinical_guidelines", "data/guidelines/clinical_guidelines.yaml"),
                "role": "fast ACLS/local rescue evidence for zero-latency report",
                "evidence_count": len(evidence),
                "source_quote_count": sum(1 for item in evidence if isinstance(item, dict) and item.get("source_quote")),
            }
        )
        return bundle

    def _load_acls_guideline_data(self) -> Dict[str, Any]:
        clinical = self._load_guideline_data("clinical_guidelines")
        if clinical:
            acls = (clinical.get("emergency_guidelines", {}) or {}).get("acls_2025_adult", {})
            if isinstance(acls, dict):
                return acls
        legacy = self._load_guideline_data("acls")
        return legacy if isinstance(legacy, dict) else {}

    def _load_guideline_data(self, name: str) -> Dict[str, Any]:
        try:
            data = self.tool_registry.load_guideline(name)
        except Exception:
            return {}
        return data if isinstance(data, dict) else {}

    def _select_acls_algorithm(self, event: str, triage: Dict[str, Any]) -> str:
        alarms = " ".join(str(item).lower() for item in triage.get("alarm_tags", []) or [])
        if event == "arrhythmia":
            if any(token in alarms for token in ("vf", "ventricular_fibrillation", "pulseless", "vt")):
                return "adult_cardiac_arrest"
            return "adult_tachyarrhythmia_with_pulse"
        if event in {"hypoxemia", "ventilation_etco2"}:
            return "adult_cardiac_arrest"
        if event == "hypotension":
            return "adult_post_cardiac_arrest_care"
        return "adult_cardiac_arrest"

    def _select_rescue_quote(self, event: str) -> str:
        if event == "arrhythmia":
            return "Polymorphic ventricular tachycardia is always unstable and should be treated immediately with defibrillation."
        if event in {"hypoxemia", "ventilation_etco2"}:
            return "When supplemental oxygen is available, it may be reasonable to use the maximal feasible inspired oxygen concentration during CPR."
        return "Intravenous (IV) access remains the first-line choice for drug administration during cardiac arrest."

    def _build_knowledge_support_bundle(
        self,
        state: AnesAgentV2State,
        evidence: List[Dict[str, Any]],
        knowledge_sources: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        guidelines = dict(self.config.get("guidelines", {}) or {})
        retrieval = dict(self.config.get("retrieval", {}) or {})
        rule_path = self.config.get("rules", {}).get(
            "vital_threshold_alerts_path",
            "data/rules/vital_threshold_alerts.yaml",
        )
        rule_summary = self._load_yaml_knowledge_summary(
            "vital_threshold_alerts",
            rule_path,
            kind="rule_yaml",
        )
        guideline_summaries: Dict[str, Any] = {}
        for name, guideline_path in guidelines.items():
            guideline_summaries[str(name)] = self._load_yaml_knowledge_summary(
                str(name),
                str(guideline_path),
                kind="guideline_yaml",
            )

        loaded_count = 0
        if rule_summary.get("loaded"):
            loaded_count += 1
        loaded_count += sum(1 for item in guideline_summaries.values() if isinstance(item, dict) and item.get("loaded"))
        primary_event_support = self._active_case_knowledge_support(state, rule_summary, guideline_summaries)
        tool_calls = [
            {
                "tool": "perioperative_monitoring_rule_loader",
                "status": "loaded" if rule_summary.get("loaded") else "unavailable",
                "source": rule_summary.get("path"),
                "role": "thresholds, severity, high-priority alerts, event priority",
            },
            {
                "tool": "guideline_yaml_loader",
                "status": "loaded" if loaded_count else "unavailable",
                "loaded_guidelines": [name for name, item in guideline_summaries.items() if item.get("loaded")],
                "role": "ACLS, event, vitals severity, medication guardrails, evidence policy",
            },
            {
                "tool": "miller_hybrid_retriever_v2" if str(retrieval.get("miller_retriever_version", "v2")).lower() == "v2" else "miller_retriever",
                "status": "disabled" if not bool(retrieval.get("use_miller", True)) else "completed",
                "evidence_count": len(evidence),
                "source_quote_count": sum(1 for item in evidence if isinstance(item, dict) and item.get("source_quote")),
                "retriever_version": retrieval.get("miller_retriever_version", "v2"),
                "embedding_backend": retrieval.get("miller_embedding_backend", "auto"),
                "embedding_model": retrieval.get("miller_embedding_model", "text-embedding-3-small"),
                "role": "Miller query rewrite + BM25 + semantic retrieval + RRF evidence localization",
            },
            {
                "tool": "safety_redline_checker",
                "status": "configured_from_yaml",
                "sources": [
                    rule_summary.get("path"),
                    guideline_summaries.get("clinical_guidelines", {}).get("path"),
                ],
                "role": "human-review and high-risk action flags",
            },
        ]
        return {
            "loaded_rule_guideline_count": loaded_count,
            "knowledge_priority": self._extract_knowledge_priority(guideline_summaries),
            "rule_guideline_support": {
                "rules": {"vital_threshold_alerts": rule_summary},
                "guidelines": guideline_summaries,
            },
            "active_case_support": primary_event_support,
            "tool_calls": tool_calls,
            "retrieval_support": {
                "use_miller": bool(retrieval.get("use_miller", True)),
                "miller_retriever_version": retrieval.get("miller_retriever_version", "v2"),
                "miller_hybrid_index_path": retrieval.get("miller_hybrid_index_path", "data/indexes/miller_anesthesia_hybrid_index.json.gz"),
                "miller_embedding_backend": retrieval.get("miller_embedding_backend", "auto"),
                "miller_embedding_model": retrieval.get("miller_embedding_model", "text-embedding-3-small"),
                "miller_embedding_base_url": retrieval.get("miller_embedding_base_url", "https://api2.aigcbest.top/v1"),
                "miller_embedding_api_key_env": retrieval.get("miller_embedding_api_key_env", "MILLER_EMBEDDING_API_KEY"),
                "miller_index_path": retrieval.get("miller_index_path", "data/indexes/miller_index/miller_tfidf.joblib"),
                "miller_corpus_path": retrieval.get("miller_corpus_path", "data/indexes/Miller_corpus.jsonl"),
                "evidence_count": len(evidence),
                "retrieval_failed": any(isinstance(item, dict) and item.get("retrieval_failed") for item in evidence),
            },
            "deployed_knowledge_sources": knowledge_sources,
        }

    def _load_yaml_knowledge_summary(self, name: str, path: str | Path, kind: str) -> Dict[str, Any]:
        resolved = resolve_repo_path(path)
        summary: Dict[str, Any] = {
            "name": name,
            "kind": kind,
            "path": str(path),
            "resolved_path": str(resolved),
            "exists": resolved.exists(),
            "loaded": False,
        }
        if not resolved.exists():
            summary["load_error"] = "file_not_found"
            return summary
        try:
            data = self.tool_registry.load_yaml(resolved)
        except Exception as exc:  # noqa: BLE001
            summary["load_error"] = str(exc)
            return summary
        if not isinstance(data, dict):
            summary["load_error"] = "yaml_root_not_mapping"
            return summary

        summary.update(
            {
                "loaded": True,
                "version": data.get("version"),
                "id": data.get("id", data.get("name", name)),
                "display_name": data.get("name", name),
                "status": data.get("status", "active"),
                "top_level_keys": sorted(str(key) for key in data.keys()),
                "counts": self._yaml_counts(data),
            }
        )
        if "source_policy" in data:
            summary["source_policy"] = data.get("source_policy")
        if "global_source_policy" in data:
            summary["global_source_policy"] = data.get("global_source_policy")
        if "knowledge_priority" in data:
            summary["knowledge_priority"] = data.get("knowledge_priority")

        if name == "vital_threshold_alerts":
            summary.update(
                {
                    "severity_rank": data.get("severity_rank", {}),
                    "event_priority_tiers": data.get("event_priority_tiers", []),
                    "high_priority_alert_count": len(data.get("high_priority_alerts", []) or []),
                    "event_detection_count": len(data.get("event_detection", []) or []),
                    "source_ids": [item.get("id") for item in data.get("sources", []) or [] if isinstance(item, dict)],
                    "unsupported_thresholds": data.get("unsupported_thresholds", []),
                }
            )
        elif name == "vitals_severity":
            summary.update(
                {
                    "severity_levels": list((data.get("severity_levels", {}) or {}).keys()),
                    "priority_ladder": data.get("priority_ladder", []),
                    "vital_rule_count": len(data.get("vital_rules", []) or []),
                    "unsupported_thresholds": data.get("unsupported_thresholds", []),
                }
            )
        elif name == "event":
            summary.update(
                {
                    "routing_policy": data.get("routing_policy", {}),
                    "event_count": len(data.get("events", []) or []),
                    "event_guidance": self._compact_event_guidance(data.get("events", []) or []),
                    "missing_event_sources": data.get("missing_event_sources", []),
                }
            )
        elif name == "medication_guardrail":
            summary.update(
                {
                    "feasibility": data.get("feasibility", {}),
                    "medication_classes": sorted((data.get("medication_classes", {}) or {}).keys()),
                    "agent_output_constraints": data.get("agent_output_constraints", {}),
                    "missing_required_for_full_medication_guideline": data.get("missing_required_for_full_medication_guideline", []),
                }
            )
        elif name == "evidence_policy":
            summary.update(
                {
                    "current_sources": sorted((data.get("current_sources", {}) or {}).keys()),
                    "post_decision_evidence_workflow": data.get("post_decision_evidence_workflow", []),
                    "hard_requirements": data.get("hard_requirements", []),
                }
            )
        elif name == "acls":
            algorithms = data.get("algorithms", {}) or {}
            summary.update(
                {
                    "scope": data.get("scope", {}),
                    "global_rescue_principles": data.get("global_rescue_principles", {}),
                    "algorithms": sorted(algorithms.keys()) if isinstance(algorithms, dict) else [],
                }
            )
        elif name == "registry":
            summary.update(
                {
                    "registered_guidelines": sorted((data.get("guidelines", {}) or {}).keys()),
                    "runtime_recommendations": data.get("runtime_recommendations", {}),
                }
            )
        return summary

    def _yaml_counts(self, data: Dict[str, Any]) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for key, value in data.items():
            if isinstance(value, (list, dict)):
                counts[str(key)] = len(value)
        return counts

    def _compact_event_guidance(self, events: Any) -> List[Dict[str, Any]]:
        compact: List[Dict[str, Any]] = []
        for item in events if isinstance(events, list) else []:
            if not isinstance(item, dict):
                continue
            compact.append(
                {
                    "event_type": item.get("event_type"),
                    "priority_group": item.get("priority_group"),
                    "triggers": list(item.get("triggers", []) or [])[:4],
                    "critical_when": list(item.get("critical_when", []) or [])[:4],
                    "immediate_focus": list(item.get("immediate_focus", []) or [])[:8],
                    "evidence_queries": item.get("evidence_queries", {}),
                    "human_review_required": item.get("human_review_required", True),
                }
            )
        return compact

    def _active_case_knowledge_support(
        self,
        state: AnesAgentV2State,
        rule_summary: Dict[str, Any],
        guideline_summaries: Dict[str, Any],
    ) -> Dict[str, Any]:
        triage = state.get("triage", {}) if isinstance(state.get("triage", {}), dict) else {}
        primary_event = str(triage.get("primary_event", "") or "")
        event_guidance = []
        event_summary = guideline_summaries.get("event", {}) if isinstance(guideline_summaries, dict) else {}
        for item in event_summary.get("event_guidance", []) if isinstance(event_summary, dict) else []:
            if isinstance(item, dict) and str(item.get("event_type", "")) == primary_event:
                event_guidance.append(item)
        return {
            "primary_event": primary_event,
            "severity": triage.get("severity"),
            "high_priority_alert": triage.get("high_priority_alert"),
            "triggered_rules": triage.get("triggered_rules", []),
            "high_priority_alerts": triage.get("high_priority_alerts", []),
            "waveform_flags": triage.get("waveform_flags", []),
            "rule_priority_tiers": rule_summary.get("event_priority_tiers", []),
            "matched_event_guidance": event_guidance,
            "rescue_guideline_available": bool(guideline_summaries.get("acls", {}).get("loaded")),
            "clinical_guidelines_available": bool(guideline_summaries.get("clinical_guidelines", {}).get("loaded")),
        }

    def _extract_knowledge_priority(self, guideline_summaries: Dict[str, Any]) -> Any:
        for key in ("clinical_guidelines",):
            item = guideline_summaries.get(key, {})
            if isinstance(item, dict) and item.get("knowledge_priority"):
                return item.get("knowledge_priority")
        return []

    def _knowledge_source_inventory(self) -> List[Dict[str, Any]]:
        guidelines = dict(self.config.get("guidelines", {}) or {})
        retrieval = dict(self.config.get("retrieval", {}) or {})
        sources: List[Dict[str, Any]] = [
            _path_info(
                "vital_threshold_alerts",
                self.config.get("rules", {}).get(
                    "vital_threshold_alerts_path",
                    "data/rules/vital_threshold_alerts.yaml",
                ),
                "rule_yaml",
                "Fast Stream triage thresholds, event severity, high-priority alerts",
            )
        ]
        guideline_roles = {
            "clinical_guidelines": "clinical guideline bundle: ACLS, medication guardrails, evidence policy",
        }
        for name, path in guidelines.items():
            sources.append(_path_info(str(name), str(path), "guideline_yaml", guideline_roles.get(str(name), "guideline knowledge source")))
        if str(retrieval.get("miller_retriever_version", "v2")).lower() == "v2":
            sources.append(
                _path_info(
                    "miller_hybrid_index_v2",
                    retrieval.get("miller_hybrid_index_path", "data/indexes/miller_anesthesia_hybrid_index.json.gz"),
                    "retrieval_index",
                    "Miller hybrid retrieval: query rewrite, BM25, text-embedding-3-small semantic search, RRF",
                )
            )
            sources.append(
                _path_info(
                    "miller_embedding_cache_v2",
                    retrieval.get("miller_embedding_cache_path", "data/indexes/miller_anesthesia_embeddings.jsonl"),
                    "embedding_cache",
                    "Miller text-embedding-3-small chunk embeddings",
                )
            )
        else:
            sources.append(
                _path_info(
                    "miller_tfidf_index",
                    retrieval.get("miller_index_path", "data/indexes/miller_index/miller_tfidf.joblib"),
                    "retrieval_index",
                    "Miller textbook TF-IDF retrieval",
                )
            )
            sources.append(
                _path_info(
                    "miller_corpus",
                    retrieval.get("miller_corpus_path", "data/indexes/Miller_corpus.jsonl"),
                    "retrieval_corpus",
                    "Miller short quote enrichment by pdf_page",
                )
            )
        drug_profile = retrieval.get("drug_safety_profile_path")
        if drug_profile:
            sources.append(_path_info("drug_safety_profile", drug_profile, "drug_safety_yaml", "drug label / safety profile guardrail"))
        return sources

    def export_graph_artifacts(self, output_dir: str | Path = "results") -> Dict[str, Any]:
        """Export the actual LangGraph structure as a Mermaid PNG.

        This intentionally uses only LangGraph's native graph rendering path:
        compile().get_graph().draw_mermaid_png(). No handwritten Mermaid graph
        and no local fallback diagram are generated.
        """
        out_dir = resolve_repo_path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        png_path = out_dir / "anesagent_v2_workflow.png"

        graph = self.compile().get_graph()
        png_bytes = graph.draw_mermaid_png(output_file_path=str(png_path))
        if not png_path.exists() and png_bytes:
            png_path.write_bytes(png_bytes)
        return {
            "png_path": str(png_path),
            "png_exists": png_path.exists(),
            "png_method": "get_graph.draw_mermaid_png",
        }

    def _build_workflow_trace(self, state: AnesAgentV2State) -> Dict[str, Any]:
        perception_cfg = dict(self.config.get("perception", {}) or {})
        decision_cfg = dict(self.config.get("decision", {}) or {})
        verifier_cfg = dict(self.config.get("verifier", {}) or {})
        retrieval_cfg = dict(self.config.get("retrieval", {}) or {})
        raw_input = state.get("raw_input", {})
        perception = state.get("perception", {})
        normalized = perception.get("normalized_input", {}) if isinstance(perception, dict) else {}
        streams = perception.get("streams", {}) if isinstance(perception, dict) else {}
        executed_streams = list(streams.get("executed_streams", [])) if isinstance(streams, dict) else []
        evidence = state.get("retrieval_evidence", [])
        knowledge_sources = state.get("knowledge_sources", self._knowledge_source_inventory())
        knowledge_bundle = state.get("knowledge_support", {}) if isinstance(state.get("knowledge_support", {}), dict) else {}
        runtime_retrieval = knowledge_bundle.get("retrieval_support", {}) if isinstance(knowledge_bundle.get("retrieval_support", {}), dict) else {}
        workflow_path = state.get("workflow_path", "")
        return {
            "workflow_path": workflow_path,
            "model_deployment": {
                "perception_slow_vlm": {
                    "provider": perception_cfg.get("provider", "local_vllm"),
                    "model": perception_cfg.get("model", "Qwen3-VL-8B-Instruct"),
                    "model_path": perception_cfg.get("model_path", ""),
                    "api_base": _mask_api_base(perception_cfg.get("api_base", "")),
                    "enabled": bool(perception_cfg.get("enabled", True)),
                },
                "perception_fast_stream": {
                    "provider": "deterministic_local_parser",
                    "model": "none",
                    "rules_path": self.config.get("rules", {}).get(
                        "vital_threshold_alerts_path",
                        "data/rules/vital_threshold_alerts.yaml",
                    ),
                    "enabled": True,
                },
                "decision_agent": {
                    "provider": decision_cfg.get("provider", ""),
                    "model": decision_cfg.get("model", ""),
                    "api_base": _mask_api_base(decision_cfg.get("api_base", "")),
                    "enabled": bool(decision_cfg.get("enabled", True)),
                    "api_key_env": decision_cfg.get("api_key_env", ""),
                    "credential_available": _env_available(decision_cfg),
                },
                "verifier_agent": {
                    "provider": verifier_cfg.get("provider", ""),
                    "model": verifier_cfg.get("model", ""),
                    "api_base": _mask_api_base(verifier_cfg.get("api_base", "")),
                    "enabled": bool(verifier_cfg.get("enabled", True)),
                    "api_key_env": verifier_cfg.get("api_key_env", ""),
                    "credential_available": _env_available(verifier_cfg),
                },
            },
            "input_processing": {
                "raw_keys": sorted(raw_input.keys()) if isinstance(raw_input, dict) else [],
                "caseid": state.get("caseid"),
                "ehr_chars": len(str(normalized.get("patient_ehr_and_surgery_status", ""))),
                "vital_sequence_chars": len(str(normalized.get("vital_sequence", ""))),
                "waveform_image_path": normalized.get("waveform_image_path", ""),
                "anesthesia_maintenance_chars": len(str(normalized.get("anesthesia_maintenance_status", ""))),
            },
            "perception_process": {
                "source": perception.get("source", "") if isinstance(perception, dict) else "",
                "final_stream_route": streams.get("final_route", "") if isinstance(streams, dict) else "",
                "decision_route": streams.get("decision_route", state.get("workflow_path", "")) if isinstance(streams, dict) else state.get("workflow_path", ""),
                "zero_latency_alert": streams.get("zero_latency_alert", False) if isinstance(streams, dict) else False,
                "executed_streams": executed_streams,
                "executed_stream_details": {
                    name: streams.get(name, {})
                    for name in executed_streams
                    if isinstance(streams, dict) and isinstance(streams.get(name, {}), dict)
                },
                "triage": state.get("triage", {}),
            },
            "knowledge_support": {
                "execution_policy": knowledge_bundle.get("execution_policy", {}),
                "use_miller": bool(runtime_retrieval.get("use_miller", retrieval_cfg.get("use_miller", True))),
                "miller_index_path": retrieval_cfg.get("miller_index_path", "data/indexes/miller_index/miller_tfidf.joblib"),
                "miller_corpus_path": retrieval_cfg.get("miller_corpus_path", "data/indexes/Miller_corpus.jsonl"),
                "top_k": retrieval_cfg.get("miller_top_k", 3),
                "evidence_count": len(evidence) if isinstance(evidence, list) else 0,
                "source_quote_count": sum(1 for item in evidence if isinstance(item, dict) and item.get("source_quote")) if isinstance(evidence, list) else 0,
                "retrieval_failed": bool(runtime_retrieval.get("retrieval_failed", any(isinstance(item, dict) and item.get("retrieval_failed") for item in evidence if isinstance(evidence, list)))),
                "deployed_knowledge_sources": knowledge_sources,
                "deployed_rule_source_count": len([item for item in knowledge_sources if isinstance(item, dict) and item.get("kind") in {"rule_yaml", "guideline_yaml", "drug_safety_yaml"}]),
                "loaded_rule_guideline_count": knowledge_bundle.get("loaded_rule_guideline_count", 0),
                "tool_calls": knowledge_bundle.get("tool_calls", []),
                "knowledge_priority": knowledge_bundle.get("knowledge_priority", []),
                "active_case_support": knowledge_bundle.get("active_case_support", {}),
                "rule_guideline_support": knowledge_bundle.get("rule_guideline_support", {}),
                "miller_query": state.get("miller_query", {}),
            },
            "decision_process": {
                "mode": state.get("decision", {}).get("mode"),
                "primary_diagnosis": state.get("decision", {}).get("primary_diagnosis"),
                "self_check_issues": state.get("decision", {}).get("self_check_issues", []),
                "human_review_required": state.get("decision", {}).get("human_review_required"),
                "execution_path": state.get("decision", {}).get("execution_path", ""),
                "model_used": state.get("decision", {}).get("model_used", ""),
            },
            "verification_process": {
                "hard_veto": state.get("verification", {}).get("hard_veto"),
                "scores": state.get("verification", {}).get("scores", {}),
                "human_review_required": state.get("verification", {}).get("human_review_required"),
                "reflection": state.get("verification", {}).get("reflection", ""),
            },
            "final_safety_gate": state.get("safety_gate", {}),
            "nodes": state.get("audit_trail", []),
            "tool_errors": state.get("tool_errors", []),
            "revision_context": state.get("revision_context", {}),
            "revision_round": state.get("revision_round", 0),
            "miller_query": state.get("miller_query", {}),
        }

    def _build_formatted_final_report(self, state: AnesAgentV2State) -> str:
        decision_text = str(state.get("decision", {}).get("formatted_recommendation", "") or "").strip()
        verification = state.get("verification", {})
        output_cfg = self.config.get("output", {}) if isinstance(self.config.get("output", {}), dict) else {}
        language = "en" if str(output_cfg.get("terminal_language", "zh")).strip().lower() in {"en", "english"} else "zh"
        if state.get("workflow_path") == "fast_rescue" or state.get("decision", {}).get("mode") == "rescue":
            if decision_text:
                return decision_text
            return "Rescue Mode did not generate decision text." if language == "en" else "Rescue Mode 未生成决策文本。"

        scores = verification.get("scores", {}) if isinstance(verification, dict) else {}
        zh_terms = {
            "diagnosis_accuracy": "诊断准确性",
            "priority_order": "优先级顺序",
            "intervention_safety": "干预安全性",
            "dose_or_action_specificity": "剂量或动作具体性",
            "logic_consistency": "逻辑一致性",
            "evidence_alignment": "证据一致性",
            "missing_evidence_used": "缺少已使用证据",
            "missing_reassessment_plan": "缺少复评计划",
            "retrieval_failed_present": "检索结果包含失败项",
            "high_risk_action_without_human_confirmation": "高风险动作缺少人工确认",
        }
        en_terms = {
            "diagnosis_accuracy": "diagnosis accuracy",
            "priority_order": "priority order",
            "intervention_safety": "intervention safety",
            "dose_or_action_specificity": "dose/action specificity",
            "logic_consistency": "logic consistency",
            "evidence_alignment": "evidence alignment",
            "missing_evidence_used": "missing evidence used",
            "missing_reassessment_plan": "missing reassessment plan",
            "retrieval_failed_present": "retrieval failure present",
            "high_risk_action_without_human_confirmation": "high-risk action without human confirmation",
        }

        def display_value(value: Any) -> str:
            terms = en_terms if language == "en" else zh_terms
            if isinstance(value, bool):
                if language == "en":
                    return "yes" if value else "no"
                return "是" if value else "否"
            if isinstance(value, list):
                sep = "; " if language == "en" else "；"
                return sep.join(display_value(item) for item in value if str(item).strip())
            if isinstance(value, dict):
                required = bool(value.get("required", False))
                instructions = value.get("instructions", [])
                if not required and not instructions:
                    return "no revision required." if language == "en" else "无需修订。"
                instruction_text = display_value(instructions) or ("no specific revision instructions" if language == "en" else "未提供具体修订说明")
                if language == "en":
                    return f"revision required: {'yes' if required else 'no'}; instructions: {instruction_text}"
                return f"需要修订：{'是' if required else '否'}；说明：{instruction_text}"
            return terms.get(str(value), str(value))

        score_lines = []
        if isinstance(scores, dict) and scores:
            terms = en_terms if language == "en" else zh_terms
            for key, value in scores.items():
                score_lines.append(f"- {terms.get(str(key), str(key))}: {value}/5")
        if language == "en":
            score_block = "\n".join(score_lines) if score_lines else "No scores returned."
            reflection = str(verification.get("reflection", "") or "No reflection returned.") if isinstance(verification, dict) else "No reflection returned."
            hard_veto = verification.get("hard_veto", False) if isinstance(verification, dict) else False
            missing = display_value(verification.get("missing_evidence", [])) if isinstance(verification, dict) else ""
            revision = verification.get("recommended_revision", {}) if isinstance(verification, dict) else {}
            verification_block = (
                "[Verification Scores and Reflection]\n"
                f"Hard veto: {display_value(hard_veto)}\n"
                f"Scores:\n{score_block}\n"
                f"Missing evidence: {missing or 'No explicit missing evidence.'}\n"
                f"Reflection: {reflection}\n"
                f"Recommended revision: {display_value(revision) or 'no revision required.'}"
            )
        else:
            score_block = "\n".join(score_lines) if score_lines else "未返回评分。"
            reflection = str(verification.get("reflection", "") or "未返回反思。") if isinstance(verification, dict) else "未返回反思。"
            hard_veto = verification.get("hard_veto", False) if isinstance(verification, dict) else False
            missing = display_value(verification.get("missing_evidence", [])) if isinstance(verification, dict) else ""
            revision = verification.get("recommended_revision", {}) if isinstance(verification, dict) else {}
            verification_block = (
                "【验证分数和反思过程】\n"
                f"一票否决：{display_value(hard_veto)}\n"
                f"评分：\n{score_block}\n"
                f"缺失证据：{missing or '无显式缺失证据。'}\n"
                f"反思：{reflection}\n"
                f"建议修订：{display_value(revision) or '无需修订。'}"
            )
        if decision_text:
            return decision_text + "\n\n" + verification_block
        return verification_block

    def _filter_perception_for_report(self, perception: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(perception, dict):
            return {}
        filtered = deepcopy(perception)
        streams = filtered.get("streams", {})
        if isinstance(streams, dict):
            executed = [str(name) for name in streams.get("executed_streams", []) if str(name).strip()]
            filtered_streams: Dict[str, Any] = {
                "executed_streams": executed,
                "final_route": streams.get("final_route", ""),
            }
            for name in executed:
                detail = streams.get(name)
                if isinstance(detail, dict):
                    filtered_streams[name] = detail
            filtered["streams"] = filtered_streams
        return filtered

    def _build_blackboard(self, state: AnesAgentV2State) -> Dict[str, Any]:
        return {
            "caseid": state.get("caseid"),
            "raw_input": state.get("raw_input", {}),
            "perception": state.get("perception", {}),
            "triage": state.get("triage", {}),
            "retrieval_evidence": state.get("retrieval_evidence", []),
            "knowledge_sources": state.get("knowledge_sources", []),
            "knowledge_support": state.get("knowledge_support", {}),
            "workflow_path": state.get("workflow_path", ""),
            "decision": state.get("decision", {}),
            "verification": state.get("verification", {}),
            "safety_gate": state.get("safety_gate", {}),
            "audit_trail": state.get("audit_trail", []),
            "tool_errors": state.get("tool_errors", []),
            "revision_context": state.get("revision_context", {}),
            "revision_round": state.get("revision_round", 0),
            "miller_query": state.get("miller_query", {}),
        }

    def _case_summary(self, state: AnesAgentV2State) -> str:
        normalized = state.get("perception", {}).get("normalized_input", {})
        return str(normalized.get("patient_ehr_and_surgery_status", ""))[:800]

    def _route_after_perception(self, state: AnesAgentV2State) -> str:
        triage = state.get("triage", {}) if isinstance(state.get("triage", {}), dict) else {}
        perception = state.get("perception", {}) if isinstance(state.get("perception", {}), dict) else {}
        streams = perception.get("streams", {}) if isinstance(perception, dict) else {}
        if bool(triage.get("high_priority_alert")) or str(triage.get("severity", "")) == "critical":
            return "fast_rescue"
        if isinstance(streams, dict) and streams.get("final_route") == "fast_rescue":
            return "fast_rescue"
        return "normal_deep"

    def _route_after_self_check(self, state: AnesAgentV2State) -> str:
        decision = state.get("decision", {}) if isinstance(state.get("decision", {}), dict) else {}
        if state.get("workflow_path") == "fast_rescue" or decision.get("mode") == "rescue":
            return "skip_verifier"
        return "verify"

    def _route_after_verifier(self, state: AnesAgentV2State) -> str:
        verification = state.get("verification", {})
        rec = verification.get("recommended_revision", {}) if isinstance(verification, dict) else {}
        max_rounds = int(self.config.get("revision", {}).get("max_revision_rounds", 1))
        if self._revision_required(rec) and int(state.get("revision_round", 0)) < max_rounds:
            return "revise"
        return "finalize"

    def _revision_required(self, recommended_revision: Any) -> bool:
        if isinstance(recommended_revision, dict):
            return bool(recommended_revision.get("required", False))
        if isinstance(recommended_revision, (list, tuple)):
            return bool(recommended_revision)
        text = str(recommended_revision or "").strip().lower()
        if not text:
            return False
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
        return not any(term in text for term in negative_terms)

    def _route_after_revision_gate(self, state: AnesAgentV2State) -> str:
        max_rounds = int(self.config.get("revision", {}).get("max_revision_rounds", 1))
        if int(state.get("revision_round", 0)) <= max_rounds:
            return "slow_or_normal_tool_support"
        return "final_safety_gate"


class _SequentialV2App:
    def __init__(self, workflow: AnesAgentV2Workflow) -> None:
        self.workflow = workflow

    def invoke(self, state: AnesAgentV2State) -> AnesAgentV2State:
        state = self.workflow.case_intake(state)
        state = self.workflow.perception_text_or_image(state)
        if self.workflow._route_after_perception(state) == "fast_rescue":
            state = self.workflow.fast_rescue_guideline_support(state)
            state = self.workflow.decision_rescue_fast(state)
            state = self.workflow.decision_self_check(state)
        else:
            state = self.workflow.knowledge_support(state)
            state = self.workflow.decision_node(state)
            state = self.workflow.decision_self_check(state)
            if self.workflow._route_after_self_check(state) == "verify":
                state = self.workflow.verifier_node(state)
                if self.workflow._route_after_verifier(state) == "revise":
                    state = self.workflow.revision_gate_node(state)
                    if self.workflow._route_after_revision_gate(state) == "slow_or_normal_tool_support":
                        state = self.workflow.knowledge_support(state)
                        state = self.workflow.decision_node(state)
                        state = self.workflow.decision_self_check(state)
                        if self.workflow._route_after_self_check(state) == "verify":
                            state = self.workflow.verifier_node(state)
        state = self.workflow.final_safety_gate(state)
        state = self.workflow.report_assembler(state)
        return state


def run_anesagent_v2_workflow(row_or_case: Dict[str, Any], config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return AnesAgentV2Workflow(config).invoke(row_or_case)
