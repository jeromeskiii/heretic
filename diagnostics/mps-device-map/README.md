# MPS `device_map="auto"` crash diagnostics (macOS arm64)

Evidence bundle for **[pytorch/pytorch#208206](https://github.com/pytorch/pytorch/issues/208206)**:
SIGSEGV/SIGBUS (or 200%-CPU hang) inside `at::native::mps::copy_cast_kernel_mps` when loading a
tiny MoE model via `from_pretrained(..., device_map="auto")` on macOS/arm64 with torch 2.14.1.

Captured on: Apple M4 Pro (24 GB), macOS 27.2.1 arm64, Python 3.12.3,
torch 2.14.1 (`USE_MPS=1`), transformers 5.18.0, accelerate 1.15.0, safetensors 0.8.0.

## Files

- `repro.py` — minimal reproduction (crashes or hangs; never prints the final line).
- `probe.sh` — probe matrix; appends results to `/tmp/mps_probe.log`.
- `crash_frames.txt` — faulting thread frames from the macOS crash report.

## Probe matrix (model `tiny-random/qwen3.5-moe`, ~10 MB)

| Load method | Result |
|---|---|
| `device_map="auto"` | crash (SIGSEGV/SIGBUS) or ~200% CPU hang |
| `device_map={"": "mps"}` | OK, model on `mps:0` |
| CPU load, then `.to("mps")` | OK, model on `mps:0` |
| safetensors `safe_open` mmap read | OK |
| CPU-only `from_pretrained` | OK |

## Reproduce locally

```sh
cd diagnostics/mps-device-map
uv run --project ../.. python repro.py        # dies with SIGSEGV/SIGBUS (exit 138/139) or hangs
bash probe.sh                                  # full matrix
```

Crash reports land in `~/Library/Logs/DiagnosticReports/python3.12-*.ips`
(`EXC_BAD_ACCESS (SIGSEGV)`, `KERN_INVALID_ADDRESS at 0x9`).

## Additional data maintainers may request

```sh
# Full backtrace under lldb:
uv run --project ../.. lldb -o run -o "bt all" -o quit -- python repro.py

# Environment matrix:
for v in "" "PYTORCH_MPS_PREFER_METAL=1" "PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0" "TORCHDYNAMO_DISABLE=1"; do
  echo "== $v"; env $v uv run --project ../.. python repro.py; echo "exit $?";
done
```

## Workaround (used by this repo's test harness on this machine)

`HERETIC_DEVICE_MAP=cpu` forces CPU placement for all models:

```sh
HERETIC_DEVICE_MAP=cpu uv run tests/run_tests.py
```
