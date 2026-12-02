#!/usr/bin/env bash
# =============================================================================
# run.sh: run the tests, the benchmark or any script, with the Julia and the
# package store that setup.sh installed. Run `bash setup.sh` once first.
#
#     bash run.sh test                         # full test suite (GPU tests too, if a GPU works)
#     bash run.sh benchmark                    # CPU vs GPU timings -> data/benchmark.csv
#     bash run.sh figures [--device gpu]       # every figure in figures/ (options go to every script)
#     bash run.sh <script> [options]           # one script, e.g.  bash run.sh jam_velocity --vmax 5
#     bash run.sh <script> --help              # options of a script
#     bash run.sh julia                        # a Julia session with the scripts environment
#     bash run.sh list                         # list the scripts
# =============================================================================
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
[ -f .env.sh ] || { echo "Please run 'bash setup.sh' first."; exit 1; }
# shellcheck disable=SC1091
source .env.sh

FIGURE_SCRIPTS=(asep_spacetime asep_fundamental_diagram asep_open_profiles asep_open_phase_diagram
                nasch_spacetime "nasch_spacetime --model vdr" nasch_fundamental_diagram jam_velocity)

# exFAT/FAT32 install drive: load the chmod fix (see tools/nopermissions_chmod.jl)
FIX=()
if [ "${TF_NOPERM:-0}" = 1 ]; then
    if command -v cygpath >/dev/null 2>&1; then FIX=(-L "$(cygpath -m "$HERE/tools/nopermissions_chmod.jl")")
    else FIX=(-L "$HERE/tools/nopermissions_chmod.jl"); fi
fi
jl() { "$JULIA" --startup-file=no ${FIX[@]+"${FIX[@]}"} "$@"; }
cmd="${1:-help}"; [ $# -gt 0 ] && shift

case "$cmd" in
    help|-h|--help) sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//' ;;
    list) ls scripts/*.jl | xargs -n1 basename | sed 's/\.jl$//' | grep -v '^common$' ;;
    test) jl --project=scripts test/runtests.jl ;;
    julia) jl --project=scripts "$@" ;;
    benchmark) jl --project=scripts scripts/benchmark.jl "$@" ;;
    figures)
        opts=("$@")                                   # the user's options go to every script
        for entry in "${FIGURE_SCRIPTS[@]}"; do
            read -r -a parts <<< "$entry"             # script name plus its own options
            echo; echo "=== $entry"
            jl --project=scripts "scripts/${parts[0]}.jl" "${parts[@]:1}" ${opts[@]+"${opts[@]}"}
        done ;;
    *)
        [ -f "scripts/$cmd.jl" ] || { echo "No script scripts/$cmd.jl. Try: bash run.sh list"; exit 1; }
        jl --project=scripts "scripts/$cmd.jl" "$@" ;;
esac
