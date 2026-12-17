# DirectML execution provider (Windows x64)

DirectML (DML) is a Windows x64 GPU provider. In this extension it ships
inside the source-built merged ORT (CPU + DML + DNNL): the DML provider is
static-linked into `onnxruntime.dll`, and the standalone
`Microsoft.ML.OnnxRuntime.DirectML` NuGet variant is no longer released.

Related docs: [EP-CPU.md](EP-CPU.md), [EP-DNNL.md](EP-DNNL.md),
[EP-CUDA.md](EP-CUDA.md).

## What you need installed

| Requirement | Detail |
| --- | --- |
| OS / arch | Windows x64. The DML path does not publish arm64 or Linux builds. |
| ONNX Runtime | A source-built ORT at `rel-1.32.0` with `--use_dml`; see [BUILD-WINDOWS-MERGED.md](BUILD-WINDOWS-MERGED.md). |
| Redist | `DirectML.dll` (redist 1.15.4, restored from NuGet by the source build), staged next to the extension. |
| Graphics driver | A DirectML-capable driver on the target GPU (integrated or discrete). |

## Build and package

The `release-windows-source.yml` workflow builds ORT from source with DML +
DNNL, compiles the PHP extension against that SDK, and packages every runtime
DLL next to the extension:

```text
onnxruntime.dll                  # CPU EP + static-linked DML
onnxruntime_providers_shared.dll
onnxruntime_providers_dnnl.dll
dnnl.dll
DirectML.dll
```

The build passes `--with-directml` to the Windows configure path
(`config.w32`), which records `PHP_ORT_WITH_DIRECTML` and lets the extension
link the DML append export. Without that flag a DirectML build reports that the
provider needs a DirectML-enabled ORT build.

## Using the provider

```php
$options = new OnnxRuntime\SessionOptions();
$options->appendExecutionProvider('DirectML', ['device_id' => '0']);
$session = new OnnxRuntime\Session('model.onnx', $options);
```

`appendExecutionProvider('DirectML')` and `('DML')` are routed to the DML
append export. The only option forwarded here is `device_id` (adapter ordinal,
default `0`).

## Caveats

- DirectML is **sustained engineering** on the ORT side; Microsoft recommends
  WinML (`Microsoft.AI.MachineLearning`) for new Windows projects.
- The source ORT is pinned to `rel-1.32.0` so its headers and import lib match
  the vendored ORT headers; do not float to a newer ORT without a header bump.
- Unsupported nodes fall back to the CPU EP, so a DML session can still be
  mostly CPU-bound on a graph DML does not cover.
- Put `DirectML.dll` next to `onnxruntime.dll` (and the PHP extension), not
  only on `PATH`; on Windows the runtime resolves side-by-side DLLs before
  system paths.
