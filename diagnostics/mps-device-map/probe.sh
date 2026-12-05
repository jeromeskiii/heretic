#!/bin/bash
# Probe matrix for pytorch/pytorch#208206.
# Run from the repo root: bash diagnostics/mps-device-map/probe.sh
cd "$(dirname "$0")/../.." || exit 1
L="${LOG:-/tmp/mps_probe.log}"
: > "$L"

probe() {
  local name="$1" kwargs="$2"
  echo "== $name START" >> "$L"
  uv run python - "$name" "$kwargs" >> "$L" 2>&1 <<'PY'
import sys
from transformers import AutoModelForCausalLM

name, kwargs = sys.argv[1], sys.argv[2]
model_id = "tiny-random/qwen3.5-moe"

if kwargs == "mps_explicit":
    m = AutoModelForCausalLM.from_pretrained(model_id, device_map={"": "mps"})
elif kwargs == "auto":
    m = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto")
elif kwargs == "cpu_then_to":
    m = AutoModelForCausalLM.from_pretrained(model_id)
    m.to("mps")
print("RESULT", name, "OK on", next(m.parameters()).device, flush=True)
PY
  echo "== $name EXIT $?" >> "$L"
}

probe qwen35_mps_explicit mps_explicit
probe qwen35_auto auto
probe qwen35_cpu_then_to cpu_then_to
echo PROBE_DONE >> "$L"
