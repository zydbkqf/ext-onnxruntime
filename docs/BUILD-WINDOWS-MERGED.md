# Windows merged ORT build (CPU + DML + DNNL) — spike notes

Goal: one Windows x64 PHP extension ZIP whose bundled ONNX Runtime carries
DirectML (DML) and the standalone oneDNN (DNNL) EP next to the CPU EP.
OpenVINO stays an external runtime-loaded plugin and is not part of this build.

Evidence is read against upstream `rel-1.32.0` (matching the CPU SDK version the
extension currently pins).

## Spike verdict

At the CMake level DML and DNNL are **not mutually exclusive**:

- `onnxruntime_USE_DML` and `onnxruntime_USE_DNNL` are independent `option(... OFF)`
  declarations; both append to `ONNXRUNTIME_PROVIDER_NAMES` on their own.
- DML is gated to Windows (`FATAL_ERROR` otherwise); DNNL has no platform gate.

The two providers are assembled differently:

| EP | ORT CMake target | Linkage into `onnxruntime.dll` | Runtime dependencies shipped |
| --- | --- | --- | --- |
| DML | `onnxruntime_providers_dml` (`add_static_library`) | Static provider, listed in `onnxruntime_INTERNAL_PROVIDER_LIBRARIES` and linked into the shared `onnxruntime` target | `DirectML.dll` (redist 1.15.4), delay-loaded `d3d12/dxgi/dxcore`; `DirectML.lib` link-time |
| DNNL | `onnxruntime_providers_dnnl` (`add_shared_library_module`) | Standalone shared module, loaded through `onnxruntime_providers_shared.dll`; **not** in the internal provider list | `onnxruntime_providers_dnnl.dll`, `dnnl.dll` (oneDNN shared, ExternalProject clone `v3.0.1`) |

### DML global exports are present in a source build

The shared `onnxruntime.dll` builds its export table from per-EP `symbols.txt`.
`onnxruntime/core/providers/dml/symbols.txt` lists both:

- `OrtSessionOptionsAppendExecutionProvider_DML`
- `OrtSessionOptionsAppendExecutionProviderEx_DML`

So a source build with `--use_dml` exports the global symbol the extension's
`PHP_ORT_WITH_DIRECTML` path references. The official DML NuGet already proves
the same layout.

### Merged Windows x64 runtime file set

```
onnxruntime.dll                 # CPU EP + static-linked DML
onnxruntime_providers_shared.dll
onnxruntime_providers_dnnl.dll  # standalone DNNL provider
dnnl.dll                        # oneDNN shared runtime
DirectML.dll                    # DirectML redist 1.15.4
```

## CI shape

Implemented as:

- `.github/actions/build-onnxruntime-source/action.yml` — Stage 1 source build.
- `.github/workflows/release-windows-source.yml` — Stage 2 matrix build and
  packaging.

Stage 1 — source-build an ORT SDK on the Windows runner:

- Check out upstream `onnxruntime` at `rel-1.32.0` (recursive submodules).
- `build.py` with `--build_shared_lib --use_dml --use_dnnl`, Release, skip
  tests, parallel.
- Public DML path restores `Microsoft.AI.DirectML 1.15.4` via NuGet (upstream
  default; no custom DirectML source build).
- Stage an SDK directory the extension already consumes: `include/` (session
  headers, flattened), `lib/onnxruntime.lib` (import lib). Runtime DLLs are
  copied by an explicit allow-list (the merged file set above); the source
  build tree also produces test/fixture DLLs that must not ship.

Stage 2 — build the PHP extension against that SDK:

- `php-windows-builder/extension` with `--with-onnxruntime=DIR --with-directml`.
- Package the PHP `php_onnxruntime.dll` plus every runtime DLL in the merged
  file set above. Assets carry the `-source` suffix.

### First runner run (workflow run 49931574729, dispatch on `main`)

What the green run confirmed:

- The source build completed on `windows-2022` in about 14 minutes end to end
  (checkout + configure + compile + stage); `onnxruntime.lib`, the five
  runtime DLLs in the merged file set, and the session headers staged.
- The DML provider built as a static `onnxruntime_providers_dml.lib` linked
  into `onnxruntime.dll`; no separate DML provider DLL.
- All 14 PHP matrix entries (8.0–8.6, x64, nts/ts) linked against the staged
  `onnxruntime.lib` and produced `php_onnxruntime.dll`; no LNK failures.

What that run still did **not** prove:

- Runtime provider load. CI compiles and links only; a session-create with
  DML and with DNNL selected still needs a real Windows check (device
  enumeration, provider resolution, CPU fallback).
- The allow-list was tightened after this run: the first staging pass copied
  every `*.dll` in the build tree, pulling in custom-op samples, probe
  fixtures, telemetry fakes and `libclang.dll`. The packaged ZIP contents
  should be re-inspected on the next run.
- Any VC++/OpenMP runtime DLL missing from the list. On MSVC oneDNN uses the
  system OpenMP (`-openmp`, `vcomp140.dll` from the VC++ redist); no separate
  OpenMP DLL was staged.

### Second-run audit (run 49946527422, success)

The staged SDK `lib/` held exactly the allow-list: `onnxruntime.dll`,
`onnxruntime_providers_shared.dll`, `onnxruntime_providers_dnnl.dll`,
`dnnl.dll`, `DirectML.dll`, `onnxruntime.lib`; no custom-op/probe/telemetry
fixture or `libclang` leaked. The four ORT-built DLLs are PE32+ x64.

One packaging defect was found: the DirectML NuGet restores one runtime DLL per
architecture under `bin/<arch>-win` (`x64-win`, `x86-win`, `arm-win`,
`arm64-win`), and the plain recursive first match staged the **arm-win**
`DirectML.dll` (PE ARMv7, 16,401,440 bytes), which cannot load on x64 Windows.
The staging step now filters `DirectML.dll` to the `x64-win` folder (commit
`cc2fcfb`); the x64-win copy is PE32+ x64 (18,527,776 bytes). Re-run
49961548637 succeeded: the source build, the 14-entry PHP matrix, and the
release repackage all pass, and the staged `lib/` holds the five allow-listed
runtime DLLs plus `onnxruntime.lib`. The ORT-built DLLs are x64 by
construction (`-A x64 -T host=x64`, DNNL `DNNL_TARGET_ARCH: X64`); DirectML
comes from the NuGet `x64-win` copy.

## OpenVINO is deliberately not compiled in

The existing OpenVINO support is the **external runtime-loaded plugin**
(`registerExecutionProviderLibrary`, package `Intel.ML.OnnxRuntime.EP.OpenVINO`),
which needs no source build. The upstream **built-in** OpenVINO EP
(`--use_openvino`) is a different artifact: it is a standalone module that
`find_package(OpenVINO REQUIRED COMPONENTS Runtime ONNX)` and, at `rel-1.32.0`,
requires OpenVINO **2026.0+**, forces full protobuf, and links the OpenVINO
Python libraries. The ORT vcpkg manifest does not provision this toolkit, so a
stock Windows runner cannot self-serve it. Keep OpenVINO as the external plugin
until a separate OpenVINO toolkit provisioning is set up; do not add
`--use_openvino` to the source build yet.

## Remaining risks

1. **Runner capacity.** Observed about 14 minutes on `windows-2022` for the
   first source build (possibly warm runner cache); a cold build pulling
   protobuf / eigen / onnx / abseil / flatbuffers plus the oneDNN
   ExternalProject may be longer. Keep the job timeout and watch disk free.
2. **DNNL provider load against the same build.** The OrtApi Dnnl append must
   resolve to the standalone provider at session creation; verify device
   enumeration and a session create with DNNL selected.
3. **ABI/version alignment.** Keep the source ORT on `rel-1.32.0` so its headers
   and `onnxruntime.lib` match the vendored ORT headers; do not float to a newer
   ORT without a header bump.
4. **DML-only fallback.** If DML graph partitioning fails at session create, the
   runtime should fall back to CPU EP cleanly (same behavior as the official
   DML package).

## Lighter path for DNNL (separate spike, optional)

DNNL is a standalone shared module loaded via the shared-provider ABI — the
same mechanism the extension already exposes through
`Runtime::registerExecutionProviderLibrary` (used by the OpenVINO/CUDA plugins).
It may be possible to load a source-built `onnxruntime_providers_dnnl.dll`
against the **official CPU ORT 1.32.0** runtime, avoiding an ORT rebuild for
DNNL alone. This needs a Windows ABI-compat check; DML has no standalone provider
DLL and cannot be plugin-loaded, so DML still requires the ORT source build (or
the official DML NuGet).
