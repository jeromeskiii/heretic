# Minimal reproduction for pytorch/pytorch#208206.
# Expected: prints the device and exits 0.
# Actual:   SIGSEGV/SIGBUS (exit 138/139) or a ~200% CPU hang during placement.

from transformers import AutoModelForCausalLM

m = AutoModelForCausalLM.from_pretrained(
    "tiny-random/qwen3.5-moe",
    device_map="auto",
)
print("OK on", next(m.parameters()).device)
