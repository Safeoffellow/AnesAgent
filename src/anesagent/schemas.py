"""Runtime schema contracts for AnesAgent v2 structured outputs."""

DECISION_OUTPUT_FIELDS = [
    "mode",
    "primary_diagnosis",
    "differential_diagnoses",
    "root_cause_rationale",
    "clinical_reasoning",
    "strategy",
    "priority_order",
    "immediate_interventions",
    "interventions_to_avoid",
    "drug_or_action_constraints",
    "reassessment_plan",
    "evidence_queries",
    "evidence_used",
    "confidence",
    "human_review_required",
]

VERIFIER_OUTPUT_FIELDS = [
    "hard_veto",
    "veto_reasons",
    "scores",
    "missing_evidence",
    "unsafe_or_unsupported_actions",
    "reflection",
    "recommended_revision",
    "human_review_required",
]

VERIFIER_SCORE_FIELDS = [
    "diagnosis_accuracy",
    "priority_order",
    "intervention_safety",
    "dose_or_action_specificity",
    "logic_consistency",
    "evidence_alignment",
]
