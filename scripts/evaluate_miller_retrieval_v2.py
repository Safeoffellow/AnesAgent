#!/usr/bin/env python3
"""Evaluate Miller v2 retrieval on AnesAgent dataset.

This script does not claim clinician-labeled accuracy unless gold labels are
provided. For the current llm_output_question_parts.jsonl, it reports proxy
metrics: retrieval success, event-keyword hit@k, and thoracic-context hit@k.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from anesagent.agents.decision import DecisionAgent
from anesagent.agents.perception import PerceptionAgent
from anesagent.io import dump_json, load_config
from anesagent.tool.llm_client import LLMClient, LLMConfig

EVENT_KEYWORDS = {
    "hypoxemia": ["hypoxemia", "oxygenation", "one-lung", "one lung", "airway", "atelectasis", "pneumothorax"],
    "ventilation_etco2": ["capnography", "carbon dioxide", "end-tidal", "etco2", "circuit", "sampling", "airway obstruction"],
    "arrhythmia": ["arrhythmia", "ventricular", "tachycardia", "fibrillation", "ecg", "electrolyte"],
    "hypotension": ["hypotension", "blood pressure", "vasopressor", "fluid", "hemodynamic", "bleeding"],
    "hypertension": ["hypertension", "blood pressure", "sympathetic", "stimulation", "analgesia"],
    "hemorrhage_or_volume": ["hemorrhage", "bleeding", "volume", "fluid responsiveness", "stroke volume variation", "pulse pressure variation"],
    "depth_of_anesthesia": ["bis", "anesthetic depth", "awareness", "propofol", "remifentanil", "volatile"],
    "temperature": ["hypothermia", "temperature", "warming", "coagulation"],
    "internal_environment": ["cerebral oximetry", "blood gas", "acidosis", "perfusion", "lactate"],
    "general_warning": ["thoracic", "lung", "one-lung", "one lung", "anesthesia", "monitoring", "propofol", "remifentanil"],
}
THORACIC_KEYWORDS = ["thoracic", "lung", "one-lung", "one lung", "lobectomy", "resection", "bronchial"]


def _load_rows(path: Path, limit: int | None) -> Iterable[tuple[int, Dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if limit is not None and idx >= limit:
                break
            if not line.strip():
                continue
            yield idx, json.loads(line)


def _haystack(evidence: List[Dict[str, Any]], k: int) -> str:
    parts: List[str] = []
    for item in evidence[:k]:
        if not isinstance(item, dict):
            continue
        parts.extend([
            str(item.get("title", "")),
            str(item.get("section", "")),
            str(item.get("snippet", "")),
            str(item.get("source_quote", "")),
            str(item.get("citation", "")),
        ])
    return " ".join(parts).lower()


def _hit(text: str, keywords: List[str]) -> bool:
    return any(keyword.lower() in text for keyword in keywords)


def _event_hit(event: str, evidence: List[Dict[str, Any]], k: int) -> bool:
    return _hit(_haystack(evidence, k), EVENT_KEYWORDS.get(event, EVENT_KEYWORDS["general_warning"]))


def _thoracic_expected(row: Dict[str, Any]) -> bool:
    text = f"{row.get('patient_ehr_and_surgery_status', '')} {row.get('vital_sequence', '')}".lower()
    return any(token in text for token in ["thoracic", "胸外", "lung", "肺", "lobectomy", "resection"])


def _thoracic_hit(evidence: List[Dict[str, Any]], k: int) -> bool:
    return _hit(_haystack(evidence, k), THORACIC_KEYWORDS)



def _deepseek_client(cfg: Dict[str, Any]) -> LLMClient:
    judge_cfg = dict(cfg.get("judge", {}) or cfg.get("verifier", {}) or cfg.get("decision", {}) or {})
    judge_cfg.setdefault("provider", "deepseek_api")
    judge_cfg.setdefault("api_base", "https://api.deepseek.com")
    judge_cfg.setdefault("api_key_env", "DEEPSEEK_API_KEY")
    judge_cfg.setdefault("model", "deepseek-v4-flash")
    judge_cfg.setdefault("temperature", 0.0)
    judge_cfg.setdefault("max_tokens", 900)
    judge_cfg.setdefault("timeout_s", 60)
    judge_cfg.setdefault("retries", 2)
    judge_cfg.setdefault("response_format", {"type": "json_object"})
    return LLMClient(LLMConfig.from_agent_config(judge_cfg))


def _judge_relevance(
    client: LLMClient,
    *,
    row: Dict[str, Any],
    triage: Dict[str, Any],
    query_obj: Dict[str, Any],
    evidence: List[Dict[str, Any]],
) -> Dict[str, Any]:
    top_results = []
    for item in evidence:
        if not isinstance(item, dict) or item.get("retrieval_failed"):
            continue
        top_results.append(
            {
                "rank": item.get("rank"),
                "title": item.get("title") or item.get("section") or item.get("chapter_title"),
                "page": item.get("page") or item.get("pdf_page"),
                "citation": item.get("citation"),
                "snippet": str(item.get("snippet") or item.get("source_quote") or "")[:1200],
            }
        )
    payload = {
        "case_question": {
            "ehr_and_surgery_status": row.get("patient_ehr_and_surgery_status", ""),
            "vital_sequence": row.get("vital_sequence", ""),
            "anesthesia_maintenance_status": row.get("anesthesia_maintenance_status", ""),
            "waveform_image_path": row.get("waveform_image_path", ""),
        },
        "triage": triage,
        "rewritten_query": query_obj,
        "retrieval_results": top_results,
    }
    system = (
        "You are an independent anesthesiology retrieval evaluator. "
        "Score whether the Miller's Anesthesia retrieval results are relevant to the case question and current event. "
        "Do not judge the final clinical decision; judge only retrieval relevance. Return strict JSON only."
    )
    user = (
        "Evaluate the relevance of the retrieved Miller textbook snippets to this anesthesia case.\n"
        "Use this 0-5 scale:\n"
        "0 = irrelevant or misleading;\n"
        "1 = only generic anesthesia content, not useful for this case;\n"
        "2 = partially related to anesthesia but misses the current event/problem;\n"
        "3 = generally relevant to the procedure or drugs but not directly focused on the event;\n"
        "4 = relevant and useful for the event/decision, though not ideal;\n"
        "5 = highly directly relevant to the event, physiology, and decision support need.\n\n"
        "Return JSON with fields: score, rationale, best_result_rank, relevant_terms_found, missing_evidence.\n\n"
        + json.dumps(payload, ensure_ascii=False)
    )
    obj = client.chat_json(system, user)
    try:
        score = float(obj.get("score", 0))
    except (TypeError, ValueError):
        score = 0.0
    obj["score"] = max(0.0, min(5.0, score))
    return obj


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="Anes_Dataset_Thoracic/datasets/llm_output_question_parts.jsonl")
    parser.add_argument("--config", default="configs/anesagent_v2_workflow.json")
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--embedding-backend", default="hash", choices=["hash", "auto", "openai"])
    parser.add_argument("--use-decision-model", action="store_true", help="Use configured Decision LLM for query rewrite if credentials are available.")
    parser.add_argument("--judge-with-deepseek", action="store_true", help="Use DeepSeek-v4-flash to score retrieval relevance from 0 to 5.")
    parser.add_argument("--progress", action="store_true", help="Print per-sample and per-stage progress to diagnose slow API calls.")
    parser.add_argument("--decision-timeout-s", type=int, default=20, help="Timeout for Decision query rewrite calls during evaluation.")
    parser.add_argument("--decision-retries", type=int, default=1, help="Retries for Decision query rewrite calls during evaluation.")
    parser.add_argument("--judge-timeout-s", type=int, default=20, help="Timeout for DeepSeek judge calls during evaluation.")
    parser.add_argument("--judge-retries", type=int, default=1, help="Retries for DeepSeek judge calls during evaluation.")
    parser.add_argument("--embedding-timeout-s", type=float, default=20.0, help="Timeout for Miller query embedding calls during evaluation.")
    parser.add_argument("--embedding-retries", type=int, default=1, help="Retries for Miller query embedding calls during evaluation.")
    parser.add_argument("--out", default="results/miller_retrieval_v2_eval.json")
    args = parser.parse_args()

    cfg = load_config(REPO_ROOT / args.config)
    cfg.setdefault("retrieval", {})["miller_top_k"] = args.top_k
    cfg.setdefault("retrieval", {})["miller_embedding_backend"] = args.embedding_backend
    cfg.setdefault("perception", {})["enabled"] = False
    cfg.setdefault("perception", {})["analyze_waveform_image_before_triage"] = False
    cfg.setdefault("retrieval", {})["miller_embedding_timeout_s"] = args.embedding_timeout_s
    cfg.setdefault("retrieval", {})["miller_embedding_retries"] = args.embedding_retries
    cfg.setdefault("decision", {})["timeout_s"] = args.decision_timeout_s
    cfg.setdefault("decision", {})["retries"] = args.decision_retries
    cfg.setdefault("verifier", {})["timeout_s"] = args.judge_timeout_s
    cfg.setdefault("verifier", {})["retries"] = args.judge_retries
    cfg.setdefault("judge", {})["timeout_s"] = args.judge_timeout_s
    cfg.setdefault("judge", {})["retries"] = args.judge_retries
    if not args.use_decision_model:
        cfg.setdefault("decision", {})["enabled"] = False

    if args.progress:
        print(
            f"[eval] limit={args.limit} top_k={args.top_k} embedding_backend={args.embedding_backend} "
            f"decision_model={args.use_decision_model} deepseek_judge={args.judge_with_deepseek}",
            flush=True,
        )

    perception = PerceptionAgent(cfg)
    decision = DecisionAgent(cfg)
    judge_client = _deepseek_client(cfg) if args.judge_with_deepseek else None
    dataset_path = REPO_ROOT / args.input
    records: List[Dict[str, Any]] = []
    latencies: List[float] = []

    for ordinal, (idx, row) in enumerate(_load_rows(dataset_path, args.limit), start=1):
        started = time.perf_counter()
        stage_ms: Dict[str, float] = {}
        if args.progress:
            print(f"[eval] sample {ordinal}/{args.limit} index={idx} start", flush=True)

        t0 = time.perf_counter()
        p_out = perception.run(row)
        stage_ms["perception_ms"] = round((time.perf_counter() - t0) * 1000, 3)
        if args.progress:
            triage_dbg = p_out.get("triage", {}) if isinstance(p_out.get("triage", {}), dict) else {}
            print(
                f"[eval] sample {ordinal} perception done "
                f"event={triage_dbg.get('primary_event')} severity={triage_dbg.get('severity')} "
                f"{stage_ms['perception_ms']}ms",
                flush=True,
            )

        blackboard = {
            "raw_input": row,
            "perception": p_out.get("perception", {}),
            "triage": p_out.get("triage", {}),
            "decision": {},
            "verification": {},
            "revision_context": {},
        }

        t0 = time.perf_counter()
        query_obj = decision.rewrite_miller_query(blackboard)
        stage_ms["query_rewrite_ms"] = round((time.perf_counter() - t0) * 1000, 3)
        blackboard["miller_query"] = query_obj
        if args.progress:
            print(
                f"[eval] sample {ordinal} query rewrite done "
                f"method={query_obj.get('query_rewrite_method')} {stage_ms['query_rewrite_ms']}ms",
                flush=True,
            )

        t0 = time.perf_counter()
        evidence = decision.retrieve_evidence(blackboard)
        stage_ms["retrieval_ms"] = round((time.perf_counter() - t0) * 1000, 3)
        if args.progress:
            failed_dbg = any(isinstance(item, dict) and item.get("retrieval_failed") for item in evidence)
            dense_backend = next((item.get("dense_backend") for item in evidence if isinstance(item, dict) and item.get("dense_backend")), "")
            print(
                f"[eval] sample {ordinal} retrieval done failed={failed_dbg} "
                f"dense_backend={dense_backend} {stage_ms['retrieval_ms']}ms",
                flush=True,
            )

        event = str(p_out.get("triage", {}).get("primary_event", "general_warning"))
        failed = any(isinstance(item, dict) and item.get("retrieval_failed") for item in evidence)
        judge_result: Dict[str, Any] = {}
        if judge_client is not None:
            t0 = time.perf_counter()
            try:
                judge_result = _judge_relevance(
                    judge_client,
                    row=row,
                    triage=p_out.get("triage", {}),
                    query_obj=query_obj,
                    evidence=evidence,
                )
            except Exception as exc:  # noqa: BLE001
                judge_result = {"score": None, "error": str(exc)}
            stage_ms["judge_ms"] = round((time.perf_counter() - t0) * 1000, 3)
            if args.progress:
                print(
                    f"[eval] sample {ordinal} judge done score={judge_result.get('score')} "
                    f"{stage_ms['judge_ms']}ms",
                    flush=True,
                )
        elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
        latencies.append(elapsed_ms)
        if args.progress:
            print(f"[eval] sample {ordinal} complete total={elapsed_ms}ms", flush=True)
        records.append({
            "index": idx,
            "event": event,
            "severity": p_out.get("triage", {}).get("severity"),
            "query_en": query_obj.get("query_en"),
            "query_rewrite_method": query_obj.get("query_rewrite_method"),
            "retrieval_failed": failed,
            "event_hit_at_1": False if failed else _event_hit(event, evidence, 1),
            "event_hit_at_k": False if failed else _event_hit(event, evidence, args.top_k),
            "thoracic_expected": _thoracic_expected(row),
            "thoracic_hit_at_k": False if failed else _thoracic_hit(evidence, args.top_k),
            "latency_ms": elapsed_ms,
            "stage_durations_ms": stage_ms,
            "top_results": [
                {
                    "rank": item.get("rank"),
                    "title": item.get("title"),
                    "page": item.get("page"),
                    "score": item.get("score"),
                    "citation": item.get("citation"),
                    "snippet": str(item.get("snippet", ""))[:300],
                }
                for item in evidence
                if isinstance(item, dict) and not item.get("retrieval_failed")
            ],
            "error": next((item.get("error") for item in evidence if isinstance(item, dict) and item.get("retrieval_failed")), ""),
            "deepseek_relevance_judge": judge_result,
        })

    n = len(records) or 1
    ok = [r for r in records if not r["retrieval_failed"]]
    thoracic_expected = [r for r in records if r["thoracic_expected"]]
    judged_scores = [float(r["deepseek_relevance_judge"].get("score")) for r in records if isinstance(r.get("deepseek_relevance_judge"), dict) and r["deepseek_relevance_judge"].get("score") is not None]
    summary = {
        "dataset": str(dataset_path),
        "limit": args.limit,
        "evaluated": len(records),
        "top_k": args.top_k,
        "embedding_backend": args.embedding_backend,
        "query_rewrite": "decision_model_if_enabled" if args.use_decision_model else "deterministic_fallback",
        "metric_type": "proxy_without_clinician_gold_labels",
        "retrieval_success_rate": round(len(ok) / n, 4),
        "event_keyword_hit_at_1": round(sum(1 for r in records if r["event_hit_at_1"]) / n, 4),
        "event_keyword_hit_at_k": round(sum(1 for r in records if r["event_hit_at_k"]) / n, 4),
        "thoracic_context_hit_at_k": round(sum(1 for r in thoracic_expected if r["thoracic_hit_at_k"]) / max(1, len(thoracic_expected)), 4),
        "mean_latency_ms": round(statistics.mean(latencies), 3) if latencies else 0,
        "median_latency_ms": round(statistics.median(latencies), 3) if latencies else 0,
        "deepseek_judged_count": len(judged_scores),
        "deepseek_mean_relevance_score_0_5": round(statistics.mean(judged_scores), 3) if judged_scores else None,
        "deepseek_median_relevance_score_0_5": round(statistics.median(judged_scores), 3) if judged_scores else None,
        "deepseek_score_distribution": {str(i): sum(1 for score in judged_scores if int(round(score)) == i) for i in range(6)} if judged_scores else {},
        "notes": [
            "No gold Miller page/section labels exist in llm_output_question_parts.jsonl, so these are proxy metrics, not clinician-validated retrieval accuracy.",
            "event_keyword_hit checks whether top-k title/snippet contains event-specific terms.",
            "thoracic_context_hit checks whether thoracic/lung/one-lung context appears for thoracic cases.",
        ],
    }
    output = {"summary": summary, "records": records}
    dump_json(REPO_ROOT / args.out, output)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[ok] saved: {REPO_ROOT / args.out}")


if __name__ == "__main__":
    main()
