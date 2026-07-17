#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"

CONDA_ENV=""
CONFIG=""
ROUND_ID="0"
DRY_RUN=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --conda-env) CONDA_ENV="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    --round-id) ROUND_ID="$2"; shift 2 ;;
    --dry-run) DRY_RUN="--dry-run"; shift 1 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "$CONFIG" ]]; then
  CONFIG="${PROJECT_ROOT}/training/configs/tau3_retail_wm_sft.yaml"
fi

cd "$PROJECT_ROOT"
if [[ -n "$CONDA_ENV" ]]; then
  conda run -n "$CONDA_ENV" python -m training.run_co_evolution --config "$CONFIG" --round-id "$ROUND_ID" $DRY_RUN
else
  python -m training.run_co_evolution --config "$CONFIG" --round-id "$ROUND_ID" $DRY_RUN
fi
