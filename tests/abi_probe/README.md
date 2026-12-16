# Satellite core ABI probe

Throwaway stand-in for the future ext-vision extension. It resolves the core
module the way a second PHP extension would and validates the versioned core
table. It does not call any inference function and is not packaged into the
release.

## Resolution tiers

1. **Module registry** — look up the loaded `onnxruntime` entry in
   `module_registry`, then `dlsym` its captured dlopen handle.
2. **Global symbol** — `dlsym(RTLD_DEFAULT, …)` when the core entry is absent
   or its handle was not captured. (On Windows this tier uses `GetProcAddress`
   on the loaded module.)
3. **Degrade** — if neither tier resolves the entry, the probe records a clear
   unavailable state instead of crashing.

## Build

```sh
bash tests/abi_probe/build-probe.sh
```

This produces `tests/abi_probe/satellite_probe.so` (git-ignored).

## Run

```sh
export DYLD_LIBRARY_PATH="$HOME/.cache/ext-onnxruntime/nuget/microsoft.ml.onnxruntime.1.32.0/lib"
php -d extension=modules/onnxruntime.so \
    -d extension=tests/abi_probe/satellite_probe.so \
    -r 'var_dump(satellite_probe_report());'
```

Expected on this build: tier `1`, `struct_size_ok`, `abi_ok`, and the base /
binding / device pointer groups all true.

Without the core extension loaded the probe reports tier `0` with all checks
false and degrades cleanly.

The matching PHPT is `tests/050-satellite-core-abi-probe.phpt`; it skips when
the probe module is not built or loaded.
