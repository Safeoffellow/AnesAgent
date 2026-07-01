#!/usr/bin/env bash
set -euo pipefail

ANESAGENT_TERMINAL_LANGUAGE="${ANESAGENT_TERMINAL_LANGUAGE:-zh}"

python scripts/run_anesagent_v2.py \
  --input Anes_Dataset_Thoracic/datasets/llm_output_question_parts.jsonl \
  --index 300 \
  --config configs/anesagent_v2_workflow.json \
  --language "${ANESAGENT_TERMINAL_LANGUAGE}" \
  --out results/anesagent_v2/report.json
