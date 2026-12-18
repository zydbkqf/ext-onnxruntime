# Linux oneDNN (DNNL) EP — source build and extension integration

This walkthrough covers building ONNX Runtime from source with the standalone
oneDNN EP on x86_64 Linux, staging an SDK the PHP extension consumes, and
running a benchmark against it. Background and provider semantics are in
[EP-DNNL.md](EP-DNNL.md); this file is the Linux build recipe.

The official Microsoft prebuilt Linux artifacts (NuGet package, pip wheel,
GitHub release tarball) do **not** ship the DNNL EP. On Linux the standalone
`DNNLExecutionProvider` is only available from a source build with
`--use_dnnl`. The CPU EP already links oneDNN internally as its x86 GEMM
backend; the standalone DNNL EP is a separate subgraph partitioner on top of
that.

## Prerequisites

| Tool | Version / note |
| --- | --- |
| Toolchain | `gcc` / `g++` (tested 13.3), `make`, `git` |
| CMake | 3.31+; Ninja is optional but faster |
| Python | 3.x for `tools/ci_build/build.py`; numpy is only needed by tests |
| ORT source | The matching `rel-1.32.0` tag, recursive submodules |

Memory headroom matters: a parallel source build on a small 4 vCPU / 7 GiB
guest uses `--parallel 2`; leave swap available.

## 1. Build ORT with the DNNL EP

Clone the matching ORT tag recursively, then configure and build the shared
library with the oneDNN EP enabled:

```bash
git clone --recursive --branch rel-1.32.0 \
  https://github.com/microsoft/onnxruntime.git ort-dnnl-src
cd ort-dnnl-src

python3 tools/ci_build/build.py \
  --build_dir /opt/ort-dnnl/build \
  --config Release \
  --build_shared_lib --use_dnnl \
  --allow_running_as_root --no_telemetry \
  --skip_tests --skip_submodule_sync \
  --parallel 2
```

Equivalent `build.sh` invocation on a normal network:

```bash
./build.sh --config Release --build_shared_lib --use_dnnl \
  --skip_tests --parallel 2
```

`--allow_running_as_root` is only needed when the build runs as root (for
example inside a container). `--skip_tests` drops the unit-test targets; the
build still compiles some test utilities by default, which add time but do not
affect the shipped runtime.

### Expected runtime artifacts

Under `build/Release/`:

| File | Role |
| --- | --- |
| `libonnxruntime.so.1.32.0` | Main shared library; exports `OrtSessionOptionsAppendExecutionProvider_Dnnl` |
| `libonnxruntime_providers_shared.so` | Shared-provider bridge loaded by optional EPs |
| `libonnxruntime_providers_dnnl.so` | Standalone DNNL provider module; `DT_NEEDED libdnnl.so.3`, exports `GetProvider` |
| `dnnl/install/lib/libdnnl.so.3(.0)` | oneDNN v3.0.1 shared runtime, built by the ORT oneDNN ExternalProject |

The main library references the DNNL provider module by basename and loads it
at runtime; `libdnnl.so.3` must be resolvable when that module loads.

## 2. Stage an SDK directory for the extension

The extension's `--with-onnxruntime=DIR` expects `DIR/include` with the public
headers and `DIR/lib` with the shared libraries. The ORT source keeps public
headers under `include/onnxruntime/core/session/`; flatten them into the SDK
include directory.

```bash
SDK=/opt/ort-dnnl/sdk
mkdir -p "$SDK/include" "$SDK/lib"

# Public C/C++ headers (session group plus the two provider factory headers)
cp ort-dnnl-src/include/onnxruntime/core/session/*.h  "$SDK/include/"
cp ort-dnnl-src/include/onnxruntime/core/session/*.inc "$SDK/include/" 2>/dev/null || true
cp ort-dnnl-src/include/onnxruntime/core/providers/cpu/cpu_provider_factory.h "$SDK/include/"
cp ort-dnnl-src/include/onnxruntime/core/framework/provider_options.h "$SDK/include/"

# Runtime libraries and the oneDNN runtime
cp -a build/Release/libonnxruntime.so*            "$SDK/lib/"
cp -a build/Release/libonnxruntime_providers_shared.so "$SDK/lib/"
cp -a build/Release/libonnxruntime_providers_dnnl.so   "$SDK/lib/"
cp -a build/Release/dnnl/install/lib/libdnnl.so.3*      "$SDK/lib/"
```

## 3. Build the PHP extension against that SDK

From the extension source tree:

```bash
phpize
./configure --with-onnxruntime=/opt/ort-dnnl/sdk
make -j2
```

`--with-onnxruntime=DIR` is the external-SDK path shared by every non-NuGet
build; there is no DNNL-only configure flag. The extension does not download a
DNNL package because none is published.

The configure stage records the SDK include/lib dirs, but the built extension
does **not** embed an rpath to the SDK lib dir by default. At runtime, put the
SDK lib dir on `LD_LIBRARY_PATH` so `libonnxruntime.so.1`, the provider modules,
and `libdnnl.so.3` all resolve:

```bash
export LD_LIBRARY_PATH=/opt/ort-dnnl/sdk/lib:$LD_LIBRARY_PATH
php -d extension=modules/onnxruntime.so -r '
  var_dump(OnnxRuntime\Runtime::default()->getAvailableProviders());
'
```

`getAvailableProviders()` should list `DnnlExecutionProvider` alongside
`CPUExecutionProvider`.

## 4. Use the provider in a session

```php
$options = new OnnxRuntime\SessionOptions();
$options->setIntraOpNumThreads(1);
$options->appendExecutionProvider('DNNL', ['use_arena' => '1']);
$session = new OnnxRuntime\Session('model.onnx', $options);
```

`appendExecutionProvider('DNNL')` and `('oneDNN')` are routed to
`SessionOptionsAppendExecutionProvider_Dnnl`. The only widely used option key
is `use_arena`. If the loaded ORT build does not expose the DNNL slots, the
OrtApi function pointers are null and the extension throws a clear error at
session creation instead of calling a null function:

> the oneDNN (DNNL) execution provider is not available in this ONNX Runtime build

## 5. Verify partitioning and output parity

Enable verbose session logging (`setLogSeverityLevel(0)`) and inspect the
`VerifyEachNodeIsAssignedToAnEp` block to count nodes placed on each EP. To
confirm the DNNL result is numerically consistent, run the same feed through
the CPU EP and a DNNL EP session and compare the output tensors. Normal GEMM
kernel floating-point variance is expected; a large or structured divergence
means the DNNL partition is falling back on an unsupported path.

## Reference measurements (bge-m3, Linux guest)

Host: Intel Xeon Platinum KVM VM, 4 vCPU, AVX2/AVX512F/DQ/CD/BW/VL, no AMX,
7.1 GiB RAM; PHP 8.5.12 NTS; ORT 1.32.0 source-built with `--use_dnnl`. Model:
bge-m3 (XLM-RoBERTa, hidden 1024, 24 layers), batch 1, sequence 8, warmup 3,
20 measured runs.

| Threads | CPU mean | DNNL mean | OpenVINO mean |
| --- | ---: | ---: | ---: |
| 1 | 148.7 ms | 3072.2 ms | 86.6 ms |
| 4 | 220.3 ms | 3054.7 ms | 89.1 ms |

Partition (81 nodes): DNNL takes 29 MatMul subgraphs, 52 fall back to CPU; the
OpenVINO 1.8.1 plugin captures only 1 node against ORT 1.32, so its wall-time
edge comes from its own TBB pool rather than a full graph offload.

CPU vs DNNL output parity on this model: `sentence_embedding` max abs diff
0.0010 (norm 1.00); `token_embeddings` max abs diff 0.0144 (norm 52.57) —
normal GEMM variance, not an error.

### Why DNNL can be slower here

- The standalone DNNL EP covers few transformer ops; the 29 MatMul partitions
  carry layout reorder and data-transfer overhead between subgraphs.
- This guest has no AMX, so BRGEMM falls back to AVX512/AVX2.
- The DNNL EP historically favors Conv/CNN workloads; on BERT/GEMM-dense
  transformers the CPU EP's MLAS backend is usually at least as fast.
- CPU at 4 threads is slower than 1 thread on this guest because of vCPU
  oversubscription and thread-pool overhead, not a regression in the CPU EP.

These are single-machine samples for the fixed batch above; rerun on the
deployment hardware before drawing conclusions about production performance.

## Troubleshooting: flaky dependency downloads

The ORT configure step fetches abseil, protobuf, eigen, onnx, re2, flatbuffers,
mp11, GSL, SafeInt, date, nlohmann_json, cpuinfo, and the oneDNN archive. On a
network with intermittent GitHub CDN resets (`FetchContent` status 56 / early
EOF), pre-download the archives into a local mirror and point the build at it:

1. Layout the mirror by URL path: `$MIRROR/<host>/<path>` (for example
   `$MIRROR/github.com/protocolbuffers/protobuf/releases/download/v33.6/protobuf-33.6.tar.gz`).
   CMake rewrites `https://<host>/<path>` to the mirror copy when
   `--cmake_deps_mirror_dir` is passed.
2. oneDNN is pulled by an `ExternalProject` with `GIT_REPOSITORY` /
   `GIT_TAG` in `cmake/external/dnnl.cmake`. To avoid the git link, replace
   those two lines with a local `URL` pointing at the pre-fetched
   `onednn-v3.0.1.tar.gz` in the mirror:

   ```cmake
   URL /opt/ort-dnnl/mirror/github.com/oneapi-src/onednn/archive/refs/tags/v3.0.1.tar.gz
   ```

3. Pass `--cmake_deps_mirror_dir $MIRROR` to `build.py`.

Verify each downloaded archive opens (`zip -t` / `tar tzf`) and matches the
digest recorded in `cmake/deps.txt` before building.

## Related docs

- [EP-DNNL.md](EP-DNNL.md) — provider semantics, options, and caveats
- [EP-OPENVINO.md](EP-OPENVINO.md) — OpenVINO external plugin
- [BUILD-WINDOWS-MERGED.md](BUILD-WINDOWS-MERGED.md) — Windows merged CPU+DML+DNNL build
