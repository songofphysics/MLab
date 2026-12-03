#!/usr/bin/env bash
# =============================================================================
# setup.sh: install everything the Quantum Circuit Emulator needs. Run it from bash
# (Git Bash on Windows, or any Linux/macOS terminal):
#
#     bash setup.sh                      # install into D:\Software (Windows) or ~/Software
#     bash setup.sh --prefix /e/Tools    # somewhere else
#     bash setup.sh --cpu-only           # skip the GPU checks and the CUDA download
#
# It checks each requirement and installs only what is missing, so it is safe
# to run again at any time (e.g. after pulling new code):
#
#   1. Julia 1.10 (the long-term-support release). An existing Julia >= 1.10 on
#      your PATH is used; otherwise the official portable build is downloaded,
#      checked against its published SHA-256, and unpacked into the prefix.
#   2. All Julia packages, listed with version bounds in Project.toml and
#      scripts/Project.toml. They go into a package store ("depot") inside the
#      prefix, not into C:\Users\<you>\.julia.
#   3. GPU: checks the NVIDIA driver, then lets CUDA.jl download the CUDA 12.6
#      toolkit into the same depot. The NVIDIA *driver* itself cannot be
#      installed from a script; if it is missing or too old you get a link.
#
# Nothing is written to C: except Julia's temporary files.
# Afterwards use ./run.sh (see `bash run.sh help`).
# =============================================================================
set -euo pipefail

JULIA_VERSION="1.10.14"          # current LTS release
JULIA_MIN="1.10"
PREFIX=""
CPU_ONLY=0

usage() { sed -n '2,26p' "$0" | sed 's/^# \{0,1\}//'; }
while [ $# -gt 0 ]; do
    case "$1" in
        --prefix) PREFIX="$2"; shift 2 ;;
        --prefix=*) PREFIX="${1#*=}"; shift ;;
        --cpu-only) CPU_ONLY=1; shift ;;
        --julia-version) JULIA_VERSION="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1"; usage; exit 1 ;;
    esac
done

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
say()  { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
ok()   { printf '    \033[32mok\033[0m  %s\n' "$*"; }
warn() { printf '    \033[33m!!\033[0m  %s\n' "$*"; }
die()  { printf '\n\033[31mError:\033[0m %s\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------------------
# Where are we?
case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*) OS=windows ;;
    Linux)                OS=linux ;;
    Darwin)               OS=mac ;;
    *) die "unsupported system $(uname -s)" ;;
esac
ARCH="$(uname -m)"

# Paths handed to Julia must be native Windows paths (D:/Software/...) on Windows.
native() { if [ "$OS" = windows ] && command -v cygpath >/dev/null 2>&1; then cygpath -m "$1"; else printf '%s' "$1"; fi; }

if [ -z "$PREFIX" ]; then
    if [ "$OS" = windows ]; then
        [ -d /d ] || die "drive D: was not found. Choose a folder with: bash setup.sh --prefix /e/Software"
        PREFIX="/d/Software"
    else
        PREFIX="$HOME/Software"
    fi
fi
mkdir -p "$PREFIX"
PREFIX="$(cd "$PREFIX" && pwd)"
say "Installing into $(native "$PREFIX")"

# On Windows, Julia's chmod also edits access-control lists (ACLs). Drives
# formatted exFAT or FAT32 have none, so chmod fails with EINVAL when Julia
# unpacks downloaded libraries. On Windows every Julia started by setup.sh and
# run.sh therefore loads a small fix (tools/nopermissions_chmod.jl) that skips
# exactly that error; it changes nothing on a drive where chmod works.
NOPERM=0
if [ "$OS" = windows ]; then
    NOPERM=1
    drive="$(native "$PREFIX" | cut -c1)"
    fs="$(powershell.exe -NoProfile -Command "[System.IO.DriveInfo]::new('$drive').DriveFormat" 2>/dev/null | tr -d '\r' || true)"
    case "$fs" in
        NTFS|ReFS) ok "drive $drive: is $fs" ;;
        "")        warn "could not tell the file system of drive $drive: (the exFAT/FAT32 fix is on)" ;;
        *)         warn "drive $drive: is $fs, which has no file permissions (the exFAT/FAT32 fix is on)" ;;
    esac
fi
COPYDEREF=""
if [ "$NOPERM" = 1 ] && [ "${fs:-}" != NTFS ] && [ "${fs:-}" != ReFS ]; then
    COPYDEREF=true
    export BINARYPROVIDER_COPYDEREF=true      # unpack symbolic links as copies (exFAT/FAT32 have no links)
fi

# ---------------------------------------------------------------------------
# 1. Julia
say "1/4  Julia"
EXE=""; [ "$OS" = windows ] && EXE=".exe"
JULIA_HOME="$PREFIX/julia-$JULIA_VERSION"
JULIA=""

version_ok() {   # is "$1" (e.g. 1.10.4) >= $JULIA_MIN ?
    [ "$(printf '%s\n%s\n' "$JULIA_MIN" "$1" | sort -t. -k1,1n -k2,2n | head -n1)" = "$JULIA_MIN" ]
}

if [ -x "$JULIA_HOME/bin/julia$EXE" ]; then
    JULIA="$JULIA_HOME/bin/julia$EXE"
    ok "found Julia $JULIA_VERSION in $(native "$JULIA_HOME")"
elif command -v julia >/dev/null 2>&1; then
    v="$(julia --startup-file=no -e 'print(VERSION)' 2>/dev/null || true)"
    if [ -n "$v" ] && version_ok "${v%%-*}"; then
        JULIA="$(command -v julia)"
        ok "using the Julia $v already on your PATH ($JULIA)"
    else
        warn "Julia ${v:-?} on your PATH is older than $JULIA_MIN; installing $JULIA_VERSION alongside it"
    fi
fi

if [ -z "$JULIA" ]; then
    minor="${JULIA_VERSION%.*}"
    base="https://julialang-s3.julialang.org/bin"
    case "$OS-$ARCH" in
        windows-*)            file="julia-$JULIA_VERSION-win64.zip";            url="$base/winnt/x64/$minor/$file" ;;
        linux-x86_64)         file="julia-$JULIA_VERSION-linux-x86_64.tar.gz";  url="$base/linux/x64/$minor/$file" ;;
        linux-aarch64)        file="julia-$JULIA_VERSION-linux-aarch64.tar.gz"; url="$base/linux/aarch64/$minor/$file" ;;
        mac-arm64)            file="julia-$JULIA_VERSION-macaarch64.tar.gz";    url="$base/mac/aarch64/$minor/$file" ;;
        mac-x86_64)           file="julia-$JULIA_VERSION-mac64.tar.gz";         url="$base/mac/x64/$minor/$file" ;;
        *) die "no official Julia build for $OS/$ARCH" ;;
    esac
    command -v curl >/dev/null 2>&1 || die "curl is needed to download Julia"
    tmp="$PREFIX/.download-julia"; rm -rf "$tmp"; mkdir -p "$tmp"
    echo "    downloading $url"
    curl -fL --retry 3 --progress-bar -o "$tmp/$file" "$url" || die "download failed: $url"

    # Verify the download against the official checksum list.
    if curl -fsSL --retry 3 -o "$tmp/sums" "$base/checksums/julia-$JULIA_VERSION.sha256"; then
        want="$(grep " $file\$" "$tmp/sums" | awk '{print $1}')"
        if command -v sha256sum >/dev/null 2>&1; then got="$(sha256sum "$tmp/$file" | awk '{print $1}')"
        else got="$(shasum -a 256 "$tmp/$file" | awk '{print $1}')"; fi
        [ -n "$want" ] && [ "$want" = "$got" ] || die "checksum mismatch for $file (expected $want, got $got)"
        ok "checksum verified"
    else
        warn "could not download the checksum list; skipping verification"
    fi

    echo "    unpacking into $(native "$JULIA_HOME")"
    mkdir -p "$tmp/x"
    case "$file" in
        *.zip)
            if command -v unzip >/dev/null 2>&1; then unzip -q "$tmp/$file" -d "$tmp/x"
            else powershell.exe -NoProfile -Command "Expand-Archive -LiteralPath '$(native "$tmp/$file")' -DestinationPath '$(native "$tmp/x")'"; fi ;;
        *) tar -xzf "$tmp/$file" -C "$tmp/x" ;;
    esac
    top="$(find "$tmp/x" -mindepth 1 -maxdepth 1 -type d | head -n1)"
    [ -x "$top/bin/julia$EXE" ] || die "unexpected archive layout in $file"
    rm -rf "$JULIA_HOME"; mv "$top" "$JULIA_HOME"; rm -rf "$tmp"
    JULIA="$JULIA_HOME/bin/julia$EXE"
    ok "installed Julia $("$JULIA" --startup-file=no -e 'print(VERSION)')"
fi

# Package store inside the prefix. The trailing separator keeps Julia's
# bundled standard-library caches visible (no recompilation of the stdlib).
DEPOT="$PREFIX/julia-depot"
mkdir -p "$DEPOT"
SEP=":"; [ "$OS" = windows ] && SEP=";"
export JULIA_DEPOT_PATH="$(native "$DEPOT")$SEP"
export JULIA_NUM_THREADS=auto
ok "packages will be stored in $(native "$DEPOT")"

# Remember the settings for run.sh.
cat > "$HERE/.env.sh" <<EOF
# Written by setup.sh on $(date). Sourced by run.sh.
export JULIA="$JULIA"
export JULIA_DEPOT_PATH="$JULIA_DEPOT_PATH"
export JULIA_NUM_THREADS=auto
export QE_GPU=$([ "$CPU_ONLY" = 1 ] && echo 0 || echo 1)
export QE_NOPERM=$NOPERM
export BINARYPROVIDER_COPYDEREF=$COPYDEREF
EOF

FIX=()
[ "$NOPERM" = 1 ] && FIX=(-L "$(native "$HERE/tools/nopermissions_chmod.jl")")
jl() { "$JULIA" --startup-file=no ${FIX[@]+"${FIX[@]}"} "$@"; }

# ---------------------------------------------------------------------------
# 2. NVIDIA driver
say "2/4  GPU"
GPU=0
if [ "$CPU_ONLY" = 1 ]; then
    ok "--cpu-only: skipping the GPU"
elif command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    name="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)"
    drv="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n1)"
    cuda="$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9][0-9.]*\).*/\1/p' | head -n1)"
    ok "$name, driver $drv (supports CUDA ${cuda:-?})"
    major="${cuda%%.*}"; minor="${cuda#*.}"; minor="${minor%%.*}"
    if [ -n "$cuda" ] && { [ "$major" -lt 12 ] || { [ "$major" -eq 12 ] && [ "${minor:-0}" -lt 6 ]; }; }; then
        warn "this driver supports CUDA $cuda, but the code uses CUDA 12.6 (the toolkit is pinned there"
        warn "because CUDA 13 dropped GTX 10xx cards). Update the driver from https://www.nvidia.com/Download/index.aspx"
        warn "then run setup.sh again. Continuing with the CPU only for now."
    else
        GPU=1
    fi
else
    warn "no NVIDIA GPU driver found (nvidia-smi is missing). Everything will run on the CPU."
    warn "If this computer has an NVIDIA GPU, install the driver from https://www.nvidia.com/Download/index.aspx"
fi
sed -i.bak "s/^export QE_GPU=.*/export QE_GPU=$GPU/" "$HERE/.env.sh" && rm -f "$HERE/.env.sh.bak"

# ---------------------------------------------------------------------------
# 3. Julia packages (Pkg only downloads what is not there yet)
say "3/4  Julia packages (the first run downloads and compiles a lot: allow 10-30 minutes)"
cd "$HERE"
export JULIA_PKG_PRECOMPILE_AUTO=0      # precompile explicitly below, after the downloads
jl --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'
ok "QuantumEmulator package"
jl --project=scripts -e '
    using Pkg
    # Refresh the package registry first: develop resolves against the local copy
    # without updating it, and fails with "no method matching abspath(::Nothing)"
    # when that copy is older than the versions pinned in Manifest.toml.
    try Pkg.Registry.update() catch err; @warn "could not update the package registry" err end
    # Link the scripts environment to the package in this folder (needed on
    # Julia 1.10, which ignores [sources]); a no-op when already linked.
    Pkg.develop(path=".")
    Pkg.instantiate()
    # Fetch the CUDA toolkit (a few GB, only when an NVIDIA driver is present)
    # in this process, where the Windows chmod fix is loaded, before the
    # precompile workers (which do not get the fix) would try to download it.
    using CUDA_Runtime_jll, CUDA_Compiler_jll
    Pkg.precompile()'
ok "scripts environment (plotting, CUDA.jl)"

# ---------------------------------------------------------------------------
# 4. CUDA toolkit (CUDA.jl downloads its own copy, pinned to 12.6 by scripts/LocalPreferences.toml)
say "4/4  CUDA toolkit"
if [ "$GPU" = 1 ]; then
    if jl --project=scripts -e '
        using CUDA
        CUDA.functional() || (println(stderr, "CUDA.functional() is false"); exit(1))
        CUDA.versioninfo()
        using QuantumEmulator
        println("QuantumEmulator sees the GPU: ", gpu_available(), " (", gpu_name(), ")")
        # Compile and run one small evolution on the GPU, so that every part of
        # the CUDA toolkit that is downloaded on first use is fetched now.
        ψ = all_up(10; batch=2, device=:gpu)
        st = TrotterStepper(IsingChain(10; hx=[0.25, 0.5], hz=0.3), 0.1, ψ)
        evolve!(ψ, st, 10)
        println("magnetisation: ", magnetisation(ψ)[1, :], ", entropy: ", entanglement_entropy(ψ))
        println("test simulation on the GPU: ok")'; then
        ok "GPU ready"
    else
        warn "CUDA.jl could not use the GPU; the code will still run on the CPU."
        sed -i.bak "s/^export QE_GPU=.*/export QE_GPU=0/" "$HERE/.env.sh" && rm -f "$HERE/.env.sh.bak"
    fi
else
    ok "skipped (no usable GPU)"
fi

say "Done."
cat <<EOF
    Julia:     $(native "$JULIA")
    Packages:  $(native "$DEPOT")

    Next steps (from this folder, in bash):
      bash run.sh test                       # run the test suite
      bash run.sh benchmark                  # CPU vs GPU timings
      bash run.sh figures                    # make every figure (add --device gpu to force the GPU)
      bash run.sh meson_spectrum --help      # options of one script
EOF
