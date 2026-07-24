#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"

CONDA_ENV=""
ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --conda-env) CONDA_ENV="$2"; shift 2 ;;
    *) ARGS+=("$1"); shift 1 ;;
  esac
done

cd "$PROJECT_ROOT"
if [[ -n "$CONDA_ENV" ]]; then
  conda run -n "$CONDA_ENV" python -m training.run_customer_world_model "${ARGS[@]}"
else
  python -m training.run_customer_world_model "${ARGS[@]}"
fi
