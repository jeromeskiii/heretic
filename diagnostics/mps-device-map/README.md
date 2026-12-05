# MPS `device_map="auto"` crash diagnostics (macOS arm64)

Evidence bundle for **[pytorch/pytorch#208206](https://github.com/pytorch/pytorch/issues/208206)**:
SIGSEGV/SIGBUS (or 200%-CPU hang) inside `at::native::mps::copy_cast_kernel_mps` when loading a
tiny MoE model via `from_pretrained(..., device_map="auto")` on macOS/arm64 with torch 2.14.1.

Captured on: Apple M4 Pro (24 GB), macOS 27.2.1 arm64, Python 3.12.3,
torch 2.14.1 (`USE_MPS=1`), transformers 5.18.0, accelerate 1.15.0, safetensors 0.8.0.

## Files

- `repro.py` — minimal reproduction (crashes or hangs; never prints the final line).
- `probe.sh` — probe matrix; appends results to `/tmp/mps_probe.log`.
- `env_matrix.sh` — `PYTORCH_MPS_*` env matrix runner (time-bounded probes).
- `env_matrix_results.txt` — captured results of the env matrix.
- `lldb_bt.txt` — full `thread backtrace all` from the lldb capture at crash.
- `crash_frames.txt` — faulting thread frames from the macOS crash report.

## Probe matrix (model `tiny-random/qwen3.5-moe`, ~10 MB)

| Load method | Result |
|---|---|
| `device_map="auto"` | crash (SIGSEGV/SIGBUS) or ~200% CPU hang |
| `device_map={"": "mps"}` | OK, model on `mps:0` |
| CPU load, then `.to("mps")` | OK, model on `mps:0` |
| safetensors `safe_open` mmap read | OK |
| CPU-only `from_pretrained` | OK |

## lldb capture (thread-race signature)

`lldb --batch -o run -k 'thread backtrace all' -- python repro.py` stops with
`EXC_BAD_ACCESS (code=1, address=0x400)` on a **worker thread** that entered
`Tensor.to("mps")` from a Python loader thread; at the same instant a second worker
thread is inside the same shader-map insertion:

- thread #7: `__do_rehash` (merged `std::__hash_table` code) ← `__hash_table<std::string>::__emplace_unique_key_args` ← `MetalShaderLibrary::exec_unary_kernel` ← `copy_cast_kernel_mps` ← `mps_copy_` ← `copy_` ← `_to_copy` ← `to_device` ← `THPVariable_to` ← `thread_run`
- thread #4: `__hash_table<std::string>::__emplace_unique_key_args` ← `MetalShaderLibrary::exec_unary_kernel` ← `copy_cast_kernel_mps` … ← `THPVariable_to`
- thread #5: malloc freelist; thread #6: `memmove`

Interpretation: concurrent lazy shader-library registration in
`at::native::mps::MetalShaderLibrary` during parallel placement (`device_map="auto"`),
i.e. an unsynchronized shared map race. Full log: `lldb_bt.txt`.

## Environment matrix (`env_matrix.sh`)

| Env | Result |
|---|---|
| (none) | exit 139 (SIGSEGV) |
| `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0` | OK, model on `mps:0` |
| `PYTORCH_ENABLE_MPS_FALLBACK=1` | OK, model on `mps:0` |
| `PYTORCH_MPS_PREFER_METAL=1` | exit 139 (SIGSEGV) |

Posted as [follow-up comment](https://github.com/pytorch/pytorch/issues/208206#issuecomment-7429390097).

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
