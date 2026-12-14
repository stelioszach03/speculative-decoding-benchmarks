#!/usr/bin/env bash
# Separate provisioning, asset-cache and offline execution steps.
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-help}" in
  provision)
    python3 -m venv .venv
    .venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu128 'torch==2.8.0+cu128'
    .venv/bin/python -m pip install -r requirements-study1.txt
    ;;
  prepare)
    # Only needed on the input preparation host.
    .venv/bin/python -m pip install pyarrow==24.0.0
    .venv/bin/python prepare_study1.py --cache "${CACHE:?set CACHE}" --inputs "${INPUTS:?set INPUTS}" --download
    ;;
  models)
    .venv/bin/python prepare_study1.py --cache "${CACHE:?set CACHE}" --weights --download
    ;;
  measure)
    export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
    timeout --kill-after=20s 1850s .venv/bin/python -u study1.py --execute --cache "${CACHE:?set CACHE}" \
      --inputs "${INPUTS:?set INPUTS}" --out "${OUT:?set OUT}" --wall-seconds 1800
    ;;
  analyze)
    .venv/bin/python analyze_study1.py "${OUT:?set OUT}" --out "${ANALYSIS:?set ANALYSIS}"
    ;;
  *) echo 'Use provision, prepare, models, measure or analyze. See STUDY1.md.' ;;
esac
