# AnesAgent v2.0

AnesAgent v2.0 is a research-oriented anesthesia decision-support workflow for single perioperative case reasoning. It models the operating-room collaboration pattern as a three-agent system:

- **Perception Agent**: extracts and normalizes case inputs, vital-sign sequences, and optional waveform images.
- **Decision Agent**: performs rescue or routine clinical reasoning, rewrites Miller retrieval queries, retrieves evidence, and generates structured recommendations.
- **Verifier Agent**: reviews the decision, checks safety concerns, and determines whether human review is required.

The project is designed for anesthesia AI research, workflow prototyping, retrieval evaluation, and human-in-the-loop clinical reasoning experiments. It is **not** an automated medical order system, automatic drug administration system, closed-loop controller, or replacement for anesthesiologists.

## Repository Layout

```text
.
├── configs/
│   └── anesagent_v2_workflow.json
├── scripts/
│   ├── run_anesagent_v2.py
│   ├── evaluate_miller_retrieval_v2.py
│   ├── build_miller_index.py
│   ├── test.sh
│   └── vllm_imploy.sh
└── src/
    └── anesagent/
        ├── graph.py
        ├── state.py
        ├── schemas.py
        ├── agents/
        │   ├── perception.py
        │   ├── decision.py
        │   └── verifier.py
        └── tool/
            ├── llm_client.py
            ├── miller_rerriever_v2.py
            ├── monitoring_rules.py
            ├── registry.py
            ├── vision_interfaces.py
            └── yaml_loader.py
```

The following local directories are intentionally ignored by git:

- `data/`: local rules, guidelines, Miller indexes, and other knowledge assets.
- `docs/`: local design notes and internal documents.
- `Anes_Dataset_Thoracic/`: local case data and waveform/image assets.
- `results/`: generated reports, workflow diagrams, and evaluation outputs.

## Workflow

The main workflow is implemented in `src/anesagent/graph.py` with LangGraph when available, and a sequential fallback when LangGraph is unavailable.

Current workflow path:

```text
case_intake
  -> perception_pretriage_agent
  -> fast_rescue_guideline_support
      -> decision_rescue_fast
      -> decision_self_check
      -> final_safety_gate
      -> report_assembler

or

case_intake
  -> perception_pretriage_agent
  -> slow_or_normal_tool_support
      -> decision_normal_deep
      -> decision_self_check
      -> verifier_agent
      -> revision_gate
      -> final_safety_gate
      -> report_assembler
```

### Perception Agent

The Perception Agent consumes one case record and produces:

- normalized EHR and surgical context
- vital-sign summary
- optional waveform image interpretation
- triggered threshold alerts
- primary event label
- severity level
- route decision: `fast_rescue` or `normal_deep`

It supports an optional local vLLM-compatible VLM service for waveform/image analysis. The default local VLM model path is configured as:

```text
/data/checkpoints/Qwen/Qwen3-VL-8B-Instruct
```

### Decision Agent

The Decision Agent has two modes:

- `fast_rescue`: deterministic low-latency rescue pathway using local guideline evidence.
- `normal_deep`: LLM-assisted reasoning pathway with Miller evidence retrieval.

In routine mode, the Decision Agent can rewrite the case context into an English Miller query and then call the Miller hybrid retriever:

```text
case context
  -> query rewrite
  -> BM25 retrieval
  -> text-embedding-3-small semantic retrieval when configured
  -> reciprocal-rank fusion
  -> citation/snippet evidence
```

### Verifier Agent

The Verifier Agent independently reviews the decision output. It scores or flags:

- diagnosis accuracy
- priority order
- intervention safety
- dose or action specificity
- logic consistency
- evidence alignment

High-risk, uncertain, or conflicting outputs are forced into human review.

## Models

The workflow supports local vLLM deployment and OpenAI-compatible API services.

Default configuration:

- Perception VLM: local vLLM, `Qwen3-VL-8B-Instruct`
- Decision Agent: DeepSeek-compatible API, `deepseek-v4-flash`
- Verifier Agent: DeepSeek-compatible API, `deepseek-v4-flash`
- Miller semantic query embedding: OpenAI-compatible `text-embedding-3-small`

Model settings are defined in:

```text
configs/anesagent_v2_workflow.json
```

## Required Local Assets

This repository does not include private or large local assets. Before running the full workflow, prepare the local ignored directories:

```text
data/
├── rules/
│   ├── vital_threshold_alerts.yaml
│   └── event_trigger_rules.yaml
├── guidelines/
│   └── clinical_guidelines.yaml
└── indexes/
    ├── miller_anesthesia_hybrid_index.json.gz
    └── miller_anesthesia_embeddings.jsonl

Anes_Dataset_Thoracic/
└── datasets/
    └── llm_output_question_parts.jsonl
```

The workflow can still be imported without these assets, but full evidence retrieval and case execution require them.

## Environment Variables

Set API keys through environment variables. Do not write keys into source files or commit them to git.

```bash
export DEEPSEEK_API_KEY="your_deepseek_key"
export MILLER_EMBEDDING_API_KEY="your_embedding_key"
```

The local VLM endpoint uses the configured vLLM service and does not require a real API key when served locally.

## Installation

Create or activate a Python environment with the project dependencies. The development environment used for this repository is named `AnesAgent`.

Typical dependencies include:

```bash
pip install langgraph pyyaml httpx joblib scikit-learn numpy
```

If you use local VLM deployment:

```bash
pip install vllm
```

If you rebuild indexes from PDF sources, install the PDF parsing dependencies required by the index builder.

## Start Local Perception VLM

Start the local Qwen3-VL vLLM server:

```bash
bash scripts/vllm_imploy.sh
```

The default service endpoint is:

```text
http://127.0.0.1:8001/v1
```

## Run One Workflow Case

The smoke script runs one selected case from the local dataset and writes a JSON report:

```bash
bash scripts/test.sh
```

Equivalent explicit command:

```bash
python scripts/run_anesagent_v2.py \
  --input Anes_Dataset_Thoracic/datasets/llm_output_question_parts.jsonl \
  --index 300 \
  --config configs/anesagent_v2_workflow.json \
  --language zh \
  --out results/anesagent_v2/report.json
```

Use English terminal labels with:

```bash
ANESAGENT_TERMINAL_LANGUAGE=en bash scripts/test.sh
```

## Evaluate Miller Retrieval

Evaluate Miller retrieval on 30 local cases with query rewrite and DeepSeek relevance judging:

```bash
python scripts/evaluate_miller_retrieval_v2.py \
  --input Anes_Dataset_Thoracic/datasets/llm_output_question_parts.jsonl \
  --config configs/anesagent_v2_workflow.json \
  --limit 30 \
  --top-k 3 \
  --embedding-backend auto \
  --use-decision-model \
  --judge-with-deepseek \
  --progress \
  --decision-timeout-s 20 \
  --decision-retries 1 \
  --judge-timeout-s 20 \
  --judge-retries 1 \
  --embedding-timeout-s 20 \
  --embedding-retries 1 \
  --out results/miller_retrieval_v2_eval_deepseek_judged.json
```

For a local smoke test without external API calls:

```bash
python scripts/evaluate_miller_retrieval_v2.py \
  --input Anes_Dataset_Thoracic/datasets/llm_output_question_parts.jsonl \
  --config configs/anesagent_v2_workflow.json \
  --limit 3 \
  --top-k 3 \
  --embedding-backend hash \
  --progress \
  --out results/miller_retrieval_v2_eval_smoke.json
```

## Clinical Safety Notice

AnesAgent v2.0 is a research prototype. Outputs may be incomplete, wrong, poorly calibrated, or unsupported by sufficient evidence. Any generated diagnosis, intervention, drug adjustment, ventilation change, airway action, vasoactive recommendation, or sedation-depth adjustment must be reviewed and approved by qualified clinicians before use.

The system is intended for:

- offline case reasoning
- workflow research
- retrieval and verification experiments
- human-review assistance

The system is not intended for:

- autonomous medical orders
- automatic drug administration
- closed-loop anesthesia control
- replacement of licensed clinicians

## License

No license has been specified yet. Add a license before public release if redistribution or external use is intended.

