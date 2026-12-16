# DirectML execution provider (Windows x64)

DirectML (DML) is a Windows x64 GPU provider. The ORT side ships as the
`Microsoft.ML.OnnxRuntime.DirectML` NuGet package, which bundles the DML EP
together with the CPU EP; the separate `Microsoft.AI.DirectML` redist supplies
`DirectML.dll`.

Related docs: [EP-CPU.md](EP-CPU.md), [EP-CUDA.md](EP-CUDA.md),
[EP-DNNL.md](EP-DNNL.md).

## What you need installed

| Requirement | Detail |
| --- | --- |
| OS / arch | Windows x64. The DML package does not publish arm64 or Linux builds. |
| ONNX Runtime | `Microsoft.ML.OnnxRuntime.DirectML` 1.24.4 — the latest DML release. DirectML is in sustained engineering, so there is no 1.32.0 DML package; the CPU/CUDA variants stay on 1.32.0. |
| Redist | `Microsoft.AI.DirectML` 1.15.4, providing `DirectML.dll`. |
| Graphics driver | A DirectML-capable driver on the target GPU (integrated or discrete). |

## Build and package

The Windows release workflow `release-windows-directml.yml` builds against the
DML SDK and packages every runtime DLL next to the extension:

```text
onnxruntime.dll
onnxruntime_providers_shared.dll
DirectML.dll
```

The build passes `--with-directml` to the Windows configure path (`config.w32`),
which records `PHP_ORT_WITH_DIRECTML` and lets the extension link the DML
append export. Without that flag a DirectML build reports that the provider
needs a DirectML-enabled ORT build.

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
- The DML variant pins ORT 1.24.4, older than the 1.32.0 CPU/CUDA builds. Keep
  ABI expectations and any version-specific behavior in line with 1.24.4.
- Unsupported nodes fall back to the CPU EP, so a DML session can still be
  mostly CPU-bound on a graph DML does not cover.
- Put `DirectML.dll` next to `onnxruntime.dll` (and the PHP extension), not
  only on `PATH`; on Windows the runtime resolves side-by-side DLLs before
  system paths.
