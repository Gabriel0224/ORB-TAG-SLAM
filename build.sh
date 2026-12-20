#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

jobs=${CMAKE_BUILD_PARALLEL_LEVEL:-2}
if [[ ! "$jobs" =~ ^[1-9][0-9]*$ ]]; then
    echo "CMAKE_BUILD_PARALLEL_LEVEL must be a positive integer" >&2
    exit 2
fi

# Configure the whole tree first so missing OpenCV features fail before compilation.
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release "$@"
tar -xzf Vocabulary/ORBvoc.txt.tar.gz -C Vocabulary
cmake --build build --parallel "$jobs"
