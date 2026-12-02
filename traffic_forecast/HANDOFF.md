# Hand-off: traffic_forecast (state on 2 Dec 2026)

Notes for whoever continues this work on Song's laptop (for example Claude Code
in VS Code). Read `README.md` first; this file only records the state and the
open items. Delete it once everything below is done.

## Ground rules (Song's)

- Song commits and pushes personally. Do not add AI attribution to commits.
- Julia, packages and the CUDA toolkit live under `D:\Software` (`julia-1.10.14`,
  `julia-depot`), never on C:. `setup.sh` and `run.sh` take care of this; run
  everything through them from Git Bash, or `source .env.sh` first.
- Plots: clean, light, colourblind-safe (`src/plot_style.jl`).
- When done, copy this folder to `MLab/traffic_forecast` and move the old
  notebooks (`ASEP_OBC.ipynb`, `NaSch.ipynb`) to `MLab/legacy/`.

## State

- All CPU tests pass (Linux, Julia 1.10.4). Figures in `figures/` and data in
  `data/` were made on the CPU.
- Laptop: Windows 11, GTX 1050 4 GB (Pascal, sm_61), driver 566.14 (CUDA 12.7),
  NTFS `D:`. `setup.sh` now gets to step 4: CUDA.jl 5.11.3 loads, sees the GPU,
  uses the 12.6 runtime, and `gpu_available()` is true.
- The parallel kernel already ran on the GPU. The sequential kernel failed to
  compile because of checked integer conversions (`Int32(x::Int64)` can throw,
  and GPU code cannot). Fixed by `% Int32` in `src/rng.jl` and `src/road.jl`;
  `tools/check_gpu_kernels.jl` reproduces the old failure and passes now, but
  the fix has not run on a real GPU yet.

## Next steps on the laptop

1. `bash setup.sh` (step 4 should end with "test simulation on the GPU: ok").
2. `bash run.sh test`: with a GPU this also runs `test/test_gpu.jl`, which
   checks that CPU and GPU give bit-identical results for every scheme and
   boundary.
3. `bash run.sh benchmark`: paste the Markdown table into README "Timings"
   (currently CPU only). Expect the GPU to win for parallel updates on many
   roads, and less so for the sequential schemes (one thread per road).
4. Optionally `bash run.sh figures --device gpu` and compare with `figures/`.

If a kernel fails with `InvalidIRError` again, run `tools/check_gpu_kernels.jl`
(instructions inside); it shows the same error without launching anything.

## Known Windows issues (all handled or harmless)

- `chmod ... invalid argument (EINVAL)` under `D:\Software\julia-depot`: Julia
  1.10's Windows `chmod` rewrites ACLs and fails there. `tools/nopermissions_chmod.jl`
  is loaded with `-L` on every Windows run and ignores exactly that error. It is
  not loaded in Julia's precompile workers, so `setup.sh` downloads the CUDA
  toolkit in the main process (`using CUDA_Runtime_jll, CUDA_Compiler_jll`)
  before precompiling.
- Harmless warnings: `Tree Hash Mismatch ... cannot create symlinks` (Developer
  Mode off), `failed to remove pidfile on close` (same chmod issue, in workers),
  `NVML_ERROR_UNKNOWN` (GPU monitoring only), `AdaptiveArrayPoolsCUDAExt
  requires Julia 1.12+`.
- CUDA toolkit pinned to 12.6 in `scripts/LocalPreferences.toml`. This only
  works because `CUDA_Runtime_jll` and `CUDA_Compiler_jll` are direct deps in
  `scripts/Project.toml`; keep them there. CUDA 13 dropped Pascal.
- CUDA.jl is held at 5.x (`compat CUDA = "5.8"`): 6.x segfaulted while
  precompiling on Julia 1.10.

## Still to do after this code

- The Traffic project page on the al-folio site (projects section placeholder),
  using the figures and the README's "differences from the report".
