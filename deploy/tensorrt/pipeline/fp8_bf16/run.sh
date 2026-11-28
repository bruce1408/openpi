#!/usr/bin/env bash
# Independent entry: configure OpenPI's existing environment, then run the new CLI.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
py="${root}/.venv/bin/python"
[[ -x "$py" ]] || { echo "Missing OpenPI Python: $py" >&2; exit 1; }
export PYTHONPATH="${root}/src:${root}${PYTHONPATH:+:$PYTHONPATH}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export TRT_ROOT="${TRT_ROOT:-/share_data/bruce/software/TensorRT-11.2.1.2}"
nvlibs="$("$py" -c 'import pathlib,sys; p=pathlib.Path(sys.prefix)/"lib"/f"python{sys.version_info.major}.{sys.version_info.minor}"/"site-packages"/"nvidia"; print(":".join(str(x) for x in sorted(p.glob("*/lib"))))')"
export LD_LIBRARY_PATH="${nvlibs}:${TRT_ROOT}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$root"
exec "$py" -u deploy/tensorrt/pipeline/fp8_bf16/pipeline.py "$@"
