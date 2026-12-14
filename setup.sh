#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
dest=${1:-"$root/basalt"}
if [ -e "$dest" ]; then printf '%s\n' "Destination already exists: $dest" >&2; exit 1; fi
git init "$dest"
git -C "$dest" remote add origin https://github.com/jesdga95/basalt.git
git -C "$dest" fetch --no-tags --depth=1 origin 7e8de8d2789489b3d27710851edc809abe1d0547
git -C "$dest" switch -c qwen4-runtime-lora FETCH_HEAD
git -C "$dest" apply --index "$root/patches/qwen4-runtime-lora.patch"
printf 'Patched Basalt checkout: %s\n' "$dest"
