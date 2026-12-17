#!/usr/bin/env bash
# Run a revised-study script in the correct Python environment for a model.
#   ./run.sh MODEL train.py MODEL --seed 42 [...]
#   ./run.sh MODEL any_script.py [...]
#   ./run.sh tools status.py     (helper scripts, panoptic_core environment)
# Environment roots can be overridden with AQUATIC_ENVS (default: the laptop
# runtime under models/training/environments/.runtime).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENVS="${AQUATIC_ENVS:-$HERE/../training/environments/.runtime}"
MODEL="$1"; shift
case "$MODEL" in
  panoptic_fpn_r50|panoptic_deeplab_r52|maskformer_swin_tiny) ENV=panoptic_core ;;
  mask2former_swin_tiny|mask2former_r50) ENV=mask2former ;;
  tools) ENV=panoptic_core ;;   # helper scripts (status, benchmark, evaluate, lock)
  *) echo "Unknown model: $MODEL" >&2; exit 2 ;;
esac
PY="$ENVS/$ENV/bin/python"
[ -x "$PY" ] || { echo "Python not found: $PY" >&2; exit 2; }
cd "$HERE"
exec "$PY" "$@"
