# oneDNN (DNNL) execution provider

The standalone oneDNN provider (`DNNLExecutionProvider`, also reachable as
`oneDNN`) is **not** shipped in Microsoft's prebuilt ONNX Runtime packages.
Neither the NuGet packages nor the GitHub Release Linux tarballs carry it; the
CPU EP already uses oneDNN internally as its x86 optimization backend, while the
standalone DNNL EP is a separate subgraph partitioner you only get from a
source build.

Related docs: [EP-CPU.md](EP-CPU.md), [EP-OPENVINO.md](EP-OPENVINO.md),
[EP-CUDA.md](EP-CUDA.md), [BUILD-LINUX-DNNL.md](BUILD-LINUX-DNNL.md)
(step-by-step Linux source build, SDK staging, and benchmark walkthrough).

## What you need installed

| Requirement | Detail |
| --- | --- |
| Platform | Windows x64 via the source-build merged variant; x86_64 / arm64 Linux via a self-built ORT. The extension itself is platform-agnostic. |
| ONNX Runtime | A self-built ORT compiled with the oneDNN EP enabled. Microsoft does not publish a prebuilt DNNL artifact for this. |
| Runtime libraries | Linux: `libonnxruntime.so`, `libonnxruntime_providers_dnnl.so`, `libonnxruntime_providers_shared.so` in the same directory or on `LD_LIBRARY_PATH`. Windows: the merged DLL set listed in [EP-DIRECTML.md](EP-DIRECTML.md). |

## Building ONNX Runtime with the DNNL EP

Build ORT from the matching release branch with the oneDNN EP enabled, for
example (upstream command; see the ONNX Runtime build docs for the current
requirements: cmake, protobuf, NASM, toolchain):

```bash
./build.sh --config Release --update --build --parallel \
  --build_shared_lib --use_dnnl --skip_tests
```

Then build the extension against that SDK directory:

```bash
phpize
./configure --with-onnxruntime=/opt/ort-dnnl
make -j8
```

`--with-onnxruntime=DIR` is the external-SDK path shared by every non-NuGet
build; there is no DNNL-only configure flag. The extension does not download a
DNNL package because none is published.

## Using the provider

```php
$options = new OnnxRuntime\SessionOptions();
$options->appendExecutionProvider('DNNL', ['use_arena' => '1']);
$session = new OnnxRuntime\Session('model.onnx', $options);
```

`appendExecutionProvider('DNNL')` and `('oneDNN')` are routed to
`SessionOptionsAppendExecutionProvider_Dnnl`. The options map is applied
through the DNNL provider options; the only widely used key is `use_arena`.

If the loaded ORT build does not expose the DNNL EP, the OrtApi slots are
null and the extension throws a clear error at Session creation instead of
calling a null function:

> the oneDNN (DNNL) execution provider is not available in this ONNX Runtime
> build

## Caveats

- The standalone DNNL EP is a legacy partitioner. On Intel x86 the CPU EP
  already benefits from oneDNN primitives; measure end to end before assuming
  the standalone provider is faster for a given model.
- Unsupported nodes fall back to the CPU EP, so a DNNL session can still be
  mostly CPU-bound on a graph DNNL does not cover.
- The provider plugin must match the ORT version it is loaded into; there is
  no compatibility negotiation across releases.
- The Windows source-build CI (`release-windows-source.yml`) ships a merged ORT
  with the standalone DNNL EP next to DML; on Linux the standalone DNNL EP
  still needs a self-built ORT, since Microsoft publishes no prebuilt DNNL
  artifact.
