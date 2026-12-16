#!/usr/bin/env bash
# Build the satellite ABI probe extension.
#
# Usage:
#   bash tests/abi_probe/build-probe.sh
#
# The probe is a throwaway stand-in for the future ext-vision extension; it is
# not packaged.  Build it before running the ABI probe PHPT, which skips when
# the built module is absent.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
src="$root/tests/abi_probe/satellite_probe.c"
out="$root/tests/abi_probe/satellite_probe.so"

includes="$(php-config --includes)"
os="$(uname -s)"

if [[ "$os" == "Darwin" ]]; then
    # PHP extensions on macOS are MH_BUNDLE images; let the PHP process supply
    # the Zend/PHP symbols at load time.
    link=(-bundle -undefined dynamic_lookup)
else
    link=(-shared -fPIC)
fi

cc -std=gnu11 -g -O2 -fPIC -D_GNU_SOURCE -DZEND_ENABLE_STATIC_TSRMLS_CACHE=1 \
    $includes -I"$root/include" \
    "${link[@]}" "$src" -o "$out" -ldl

echo "built $out"
