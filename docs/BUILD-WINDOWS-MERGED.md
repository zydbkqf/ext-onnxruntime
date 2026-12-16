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

## CI shape (first cut, not yet run on a runner)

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
  headers, flattened), `lib/onnxruntime.lib` (import lib); collect runtime DLLs
  from the build tree.

Stage 2 — build the PHP extension against that SDK:

- `php-windows-builder/extension` with `--with-onnxruntime=DIR --with-directml`.
- Package the PHP `php_onnxruntime.dll` plus every runtime DLL in the merged
  file set above. Assets carry the `-source` suffix.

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

## Open risks that need a real Windows runner

Cannot be settled from macOS; each must be confirmed on first CI run:

1. **Runner capacity.** ORT source build pulls protobuf / eigen / onnx / abseil /
   flatbuffers via FetchContent, plus the oneDNN ExternalProject and DirectX
   headers. Check Windows runner disk free and link time against the 6 h job
   limit.
2. **oneDNN OpenMP runtime.** The DNNL provider is compiled with `DNNL_OPENMP`;
   identify which OpenMP runtime ships with `dnnl.dll` on MSVC and make sure it
   is packaged next to the provider DLL.
3. **DNNL provider load against the same build.** The OrtApi Dnnl append must
   resolve to the standalone provider at session creation; verify device
   enumeration and a session create with DNNL selected.
4. **ABI/version alignment.** Keep the source ORT on `rel-1.32.0` so its headers
   and `onnxruntime.lib` match the vendored ORT headers; do not float to a newer
   ORT without a header bump.
5. **DML-only fallback.** If DML graph partitioning fails at session create, the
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
