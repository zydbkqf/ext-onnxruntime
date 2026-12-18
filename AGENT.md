# Agent guide — ext-onnxruntime

Instructions for AI agents (and contributors) working in this repository. Read this
before changing C/C++, the public PHP surface, the cross-module ABI, or the CI
release gates.

## What this is

Native PHP extension (`onnxruntime`) that loads ONNX models and runs inference
through the Zend C API, C++, and the ONNX Runtime native library. No FFI, no
Python. Public namespace `OnnxRuntime\`. Targets PHP 8.0–8.6; rejects older
PHP at compile time.

Public PHP surface:

- `Runtime`, `Session`, `SessionOptions`, `Tensor`, `OrtValue`, `Task`,
  `IoBinding`, `EpDevice`, `DeviceTensor`
- `OnnxRuntime\Exception` (wraps ORT `Ort::Exception`);
  `OnnxRuntime\ConversionException` extends it and extends `\RuntimeException`.

## Repository layout

- `src/` — Zend/C++ source. Session/run lifecycle (`session.cpp`, `runtime.cpp`,
  `session_options.cpp`), tensors (`onnx_tensor.cpp`), ORT value conversion
  (`ort_value_converter.cpp`, `zval_converter.cpp`), I/O binding
  (`io_binding.cpp`), EP device (`ep_device.cpp`), device tensors
  (`device_tensor.cpp`), async engine (`async_engine.cpp`), environment
  (`ort_environment.cpp`), and the public C table (`core_api.cpp`).
- `include/php_ort_core_api.h` — the versioned cross-module C ABI that satellite
  extensions (vision / speech / text) consume at runtime. This is a stability
  contract; see the ABI rules below.
- `tests/*.phpt` — PHPT suite. `tests/abi_probe/` builds a throwaway satellite
  probe so the cross-module table PHPTs exercise the real ABI; the probe is
  git-ignored and not packaged. `tests/fixtures/` holds the committed
  `identity.onnx` smoke model.
- `tests/build-smoke.sh` — clean `phpize`, configure, make, load the module, run
  an identity inference smoke, build the ABI probe, then run the full PHPT suite
  through a `-n` wrapper that loads the module and probe.
- `tests/run-sanitizers.sh`, `run-async-sanitizers.sh`,
  `run-io-binding-sanitizers.sh` — Zend-free native harnesses for tensor
  ownership, async lifecycle and I/O binding under ASan/UBSan/LSan (Valgrind where
  available).
- `tests/check-package-contents.sh` — fails when `package.xml` and the tracked
  tree drift apart.
- `docs/` — per-EP and per-platform build/verification notes; `benchmarks/` —
  workload and measured results; `examples/` — worked pipelines.
- `config.m4`, `config.w32`, `package.xml`, `composer.json` — build and release
  metadata. `third_party/nuget` is a convenience symlink to the cached SDK.

## Build (local)

```sh
phpize
./configure                      # CPU NuGet package (Microsoft.ML.OnnxRuntime 1.32.0)
make -j8
```

Common configure modes:

- `./configure --with-onnxruntime=DIR` — explicit SDK root with `include/` + `lib/`.
- `./configure --with-onnxruntime` — search system headers/libs.
- `./configure --with-cuda13` / `--with-cuda12` — Linux x86_64 GPU packages only.
- `./configure --with-coreml` — macOS arm64 assertion that the bundled CoreML EP is present.

Switching between SDK modes (system / NuGet / cuda12 / cuda13): run
`make clean` after `./configure`; the generated `config.h` must not be reused.

The NuGet SDK cache lives outside the source tree
(`~/.cache/ext-onnxruntime/nuget/`, override with `ONNXRUNTIME_NUGET_DIR`), so
`make clean` does not delete it. On macOS the smoke script codesigns the module.

## Test

```sh
bash tests/build-smoke.sh                 # build + load + full PHPT + ABI probe
bash tests/run-sanitizers.sh              # tensor ownership ASan/LSan/Valgrind
bash tests/run-async-sanitizers.sh        # async native stress
bash tests/run-io-binding-sanitizers.sh   # I/O binding native stress
bash tests/check-package-contents.sh      # package.xml <-> tree agreement
```

PHPT that depend on a platform-specific provider (CoreML, CUDA, no-CUDA/
TensorRT, OpenVINO plugin) skip cleanly when that provider is absent. A skip is
expected on the wrong platform; a real failure is not.

## CI gates (`.github/workflows/`)

- `ci.yml` — `smoke` (Linux + macOS, PHP 8.6, full PHPT + sanitizers),
  `compat` (8.0 / 8.4 build-only), `windows` (advisory, NTS), `freebsd`
  (FreeBSD 14.5 VM, pkg PHP 8.5 + onnxruntime 1.30).
- `release-windows*.yml` — on release, build the Windows x64 matrix across PHP
  versions in **both NTS and ZTS** and upload PIE zips.

The push/PR Linux/mac matrix runs NTS. ZTS Linux/mac results in the README were
verified on real source-built PHP, not by this CI.

## ABI contract (`include/php_ort_core_api.h`)

Treat this header as public API. Rules that keep the ABI stable:

- Handles are opaque; nothing outside core dereferences them.
- Allocation and freeing stay on the same side: core allocates an output handle
  and its error string, core frees them through the release pointers.
- No C++ object, exception, Zend class entry, or zval layout crosses the
  boundary. Session resolution takes a `zval *` as `void *`; everything else is
  plain C scalars, raw bytes, and borrowed buffers.
- A call never throws across modules: failures return a non-zero code and an
  allocated human-readable message in `*err`.
- The table is extended by appending fields after `struct_size`. v1 keeps the
  original layout; later revisions add function pointers at the end. A satellite
  must only touch fields covered by its `struct_size`.

When changing this table: bump `PHP_ORT_CORE_ABI_VERSION` only for an
incompatible v1 change; new optional fields go at the end, and every field access
is guarded by the `struct_size` coverage check.

## Architecture notes

- A `Session` is process-bound: it owns an `Ort::Session`, ORT thread pools, and
  the process-wide Env. It is not meant to survive `fork()`; create the Session
  inside the worker. `Task` and `IoBinding` hold `shared_ptr<SessionState>`.
- Async (`runAsync`) validates and deep-copies inputs on the PHP thread, then
  submits native inference; the returned `Task` is not shareable across PHP
  threads.
- EP entry points differ: `appendExecutionProvider()` calls the built-in ORT
  provider appenders; `appendEpDevice()` resolves an `EpDevice` from
  `Runtime::getEpDevices()` and appends through `SessionOptionsAppendExecutionProvider_V2`.
- Without an appended EP, ORT defaults are preserved; this project does not
  promise "CPU only by default".

## Conventions

- PHP-facing code follows PSR; class/method names should be self-explanatory.
  Comments are short; reserve a paragraph comment for distinct functional blocks.
- C++/Zend: validate every input before allocating; guard size products against
  overflow; keep refcount ownership explicit and free on every error path.
- Shared mutable state that must survive across threads uses `thread_local`;
  prefer per-thread state over a global.
- Do not hand an owned PHP object to a background thread without a deep copy;
  borrow the caller's buffer only for the duration of the call.

## Before claiming support

The README "Support Status" table is the source of truth for verified
platforms/PHP/thread modes. Rows are re-run per release, not per commit.

- An EP, GPU/NPU path, ZTS build, or async/threading combination is not
  "supported" until it has run on the real target; a smoke run on one device is a
  smoke result, not general acceptance across providers, platforms, unload
  sequences, and failure modes.
- int8 speedup depends on the CPU int8 kernels *and* the EP using them;
  benchmark fp32 vs int8 on the real machine before claiming a quantized-model
  win.
- Long synchronous inference blocks the PHP worker; deployment guidance must
  steer users to a dedicated CLI/queue worker, not a shared FPM pool.

## Release checklist

1. Clean `phpize`/`configure`/`make`; PHPT pass; sanitizers clean;
   `check-package-contents.sh` agrees.
2. Verify the affected EP/platform path on a real device; update the README
   status table with the recorded counts and skips.
3. Tag only after the Release CI is green.
