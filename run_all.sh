#!/bin/bash
# Run the whole project from any folder:   bash ~/Downloads/llm-prediction-market/run_all.sh
# Safe to run again at any time: finished markets are skipped and answered LLM calls are cached.
# Model A = claude, Model B = gpt (change below if needed).

cd "$(dirname "$0")" || exit 1
PY=.venv/bin/python

echo "== Tests =="
$PY -m pytest -q || { echo "Tests failed; stopping."; exit 1; }

echo "== Experiment 1: calibration =="
caffeinate -i $PY -m experiments.run e1_calibration --model-a claude --yes
echo "== Experiment 2: framing =="
caffeinate -i $PY -m experiments.run e2_framing --model-a claude --yes
echo "== Experiment 3: composition =="
caffeinate -i $PY -m experiments.run e3_composition --model-a claude --model-b gpt --yes

if [ ! -s data/kalshi_calibration.csv ]; then
  echo "== Kalshi human benchmark =="
  caffeinate -i $PY -m src.kalshi
fi

echo "== Figures and summary =="
$PY -m analysis.make_figures
echo
echo "All done. Summary: results/summary.md   Figures: figures/"
