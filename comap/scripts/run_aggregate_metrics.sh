#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"

CONDA_ENV=""
OUTPUT_DIR=""
SAVE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --conda-env) CONDA_ENV="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --save) SAVE="--save $2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "$OUTPUT_DIR" ]]; then
  OUTPUT_DIR="${PROJECT_ROOT}/outputs/coevolution_run"
fi

cd "$PROJECT_ROOT"
if [[ -n "$CONDA_ENV" ]]; then
  conda run -n "$CONDA_ENV" python -m training.aggregate_metrics --output-dir "$OUTPUT_DIR" $SAVE
else
  python -m training.aggregate_metrics --output-dir "$OUTPUT_DIR" $SAVE
fi
