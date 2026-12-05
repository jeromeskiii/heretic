#!/bin/bash
# PYTORCH_MPS_* / allocator env matrix for pytorch/pytorch#208206.
# Each probe is time-bounded (25 s) so the intermittent 200%-CPU hang cannot block the matrix.
cd /Users/ohmskiii/heretic/diagnostics/mps-device-map || exit 1
L="${LOG:-/tmp/env_matrix.log}"
PY="${PY:-/Users/ohmskiii/.venvs/sgaa/bin/python}"
: > "$L"

run() {
  local name="$1" envs="$2"
  echo "== $name [${envs:-no override}]" >> "$L"
  ( env $envs "$PY" repro.py >> "$L" 2>&1 ) &
  local pid=$!
  local t=0
  while kill -0 "$pid" 2>/dev/null && [ "$t" -lt 25 ]; do sleep 1; t=$((t + 1)); done
  if kill -0 "$pid" 2>/dev/null; then
    kill -9 "$pid" 2>/dev/null
    wait "$pid" 2>/dev/null
    echo "== $name RESULT: HANG (killed after ${t}s)" >> "$L"
  else
    wait "$pid"
    echo "== $name RESULT: exit $?" >> "$L"
  fi
}

run control ""
run watermark "PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0"
run prefer_metal "PYTORCH_MPS_PREFER_METAL=1"
run fallback "PYTORCH_ENABLE_MPS_FALLBACK=1"
echo MATRIX_DONE >> "$L"
