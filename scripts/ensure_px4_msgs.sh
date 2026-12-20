#!/usr/bin/env bash
# Initialize the pinned submodule without switching an existing checkout.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
path=src/px4_msgs
if [[ -e .git ]]; then
    expected=$(git rev-parse --verify ":$path")
    if [[ ! -e "$path/.git" ]]; then
        git submodule update --init -- "$path"
    fi
    if [[ $(git -C "$path" rev-parse HEAD) != "$expected" ]]; then
        echo "$path must match $expected. Check local changes before running git submodule update --init -- $path." >&2
        exit 1
    fi
fi
if [[ ! -f "$path/package.xml" ]]; then
    echo "Missing $path/package.xml. Clone FPV-Intercept with --recurse-submodules or include the pinned px4_msgs sources." >&2
    exit 1
fi
