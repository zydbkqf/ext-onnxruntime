# CLAUDE.md

Canonical agent instructions live in [AGENT.md](AGENT.md); follow it.

Quick reference:

- Build: `phpize && ./configure && make -j8` (system/NuGet/CUDA/CoreML modes in
  `AGENT.md`; `make clean` after switching configure modes).
- Test: `bash tests/build-smoke.sh` (full PHPT + ABI probe); native harnesses
  `bash tests/run-sanitizers.sh`, `run-async-sanitizers.sh`,
  `run-io-binding-sanitizers.sh`; `bash tests/check-package-contents.sh`.
- Keep the cross-module ABI in `include/php_ort_core_api.h` stable: opaque
  handles, same-side allocation/free, no C++/zval across the boundary, append
  fields after `struct_size`.
- Do not claim an EP, GPU/NPU path, ZTS build, or threading combination as
  supported until it has run on the real target. Tag only after Release CI is
  green.
