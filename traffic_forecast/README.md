# Traffic Forecast

Agent-based traffic models on a lattice, written in Julia, running on the CPU or on an NVIDIA GPU:

- the **asymmetric simple exclusion process (ASEP)**, the "Ising model of traffic";
- the **Nagel–Schreckenberg model (NaSch)**, and its slow-to-start variant with **velocity-dependent randomisation (VDR)**;
- on **ring roads** (periodic boundaries) and **open roads** (cars enter with probability α and leave with probability β);
- with five **update schemes**: parallel, sequential, backward sequential, shuffle and random sequential.

This folder replaces `ASEP_OBC.ipynb` and `NaSch.ipynb` (MLab, Computational Physics, Univ. of Cologne, 2023) and reproduces every figure of the report `MLab_Agent.pdf`. Several bugs in the notebooks were fixed along the way (see [What changed](#what-changed-compared-with-the-notebooks)).

---

## Quick start

You need **bash**. On Windows, that is **Git Bash**, which comes with [Git for Windows](https://git-scm.com/download/win). Nothing else has to be installed beforehand: `setup.sh` installs Julia and every package it needs.

```bash
cd /d/path/to/MLab/traffic_forecast      # Git Bash writes D:\path as /d/path
bash setup.sh                            # install what is missing (first run: 10–30 min)
bash run.sh test                         # run the tests
bash run.sh benchmark                    # CPU vs GPU timings
bash run.sh figures                      # make every figure in figures/
```

### What `setup.sh` does

It checks each requirement and installs only what is missing, so it is safe to run again (for example after pulling new code).

| Step | Checks for | If missing, installs | Where |
|---|---|---|---|
| 1 | Julia ≥ 1.10, first in the install folder, then on your `PATH` | the official portable Julia 1.10.14 (the LTS release), after checking its SHA-256 | `D:\Software\julia-1.10.14` |
| 2 | an NVIDIA driver (`nvidia-smi`) supporting CUDA 12 | nothing (drivers cannot be installed by a script; you get a link) | |
| 3 | the Julia packages in `Project.toml` and `scripts/Project.toml` | exactly the versions in the `Manifest.toml` files | `D:\Software\julia-depot` |
| 4 | a working CUDA setup (if there is a GPU) | the CUDA 12.6 toolkit, downloaded by CUDA.jl | `D:\Software\julia-depot` |

- **Install folder.** The default is `D:\Software` on Windows (`~/Software` on Linux and macOS). Change it with `bash setup.sh --prefix /e/Tools`. Nothing is installed under `C:`, and Julia's package store ("depot") is in the install folder too, not in `C:\Users\<you>\.julia`.
- **`chmod ... invalid argument (EINVAL)` on Windows.** Julia 1.10's `chmod` on Windows rewrites the file's access-control list, and this fails on some drives (seen on an NTFS `D:` as well as on exFAT/FAT32). Every Julia that `setup.sh` and `run.sh` start on Windows therefore loads `tools/nopermissions_chmod.jl`, which skips exactly that error. The CUDA toolkit is downloaded in that process before precompiling starts, because the precompile workers do not load the fix.
- **Warnings you can ignore on Windows.** `Tree Hash Mismatch! ... user cannot create symlinks` (Windows without Developer Mode; Julia stores a copy instead of a link), `failed to remove pidfile on close` (a leftover lock file, from the same chmod issue), and `Cannot use NVML ... NVML_ERROR_UNKNOWN` (only the GPU-monitoring library; computing is unaffected). Turning on Developer Mode in Windows settings removes the first.
- **No GPU?** Everything runs on the CPU. `bash setup.sh --cpu-only` skips the GPU steps.
- **Uninstall.** Delete `D:\Software\julia-1.10.14` and `D:\Software\julia-depot`.
- The settings are saved in `.env.sh`, which `run.sh` reads. Don't commit it (it is in `.gitignore`).

### `run.sh`

```bash
bash run.sh test                          # full test suite (GPU tests run automatically when a GPU works)
bash run.sh benchmark                     # CPU vs GPU timings, saved to data/benchmark.csv
bash run.sh figures                       # all figures; options are passed to every script:
bash run.sh figures --device gpu          #   ... force the GPU
bash run.sh list                          # list the scripts
bash run.sh asep_spacetime --help         # options of one script
bash run.sh jam_velocity --vmax 5         # run one script with options
bash run.sh julia                         # interactive Julia with everything loaded
```

### Without the scripts (Julia already installed, any terminal)

```bash
julia --project=. -e "using Pkg; Pkg.instantiate()"
julia --project=scripts -e "using Pkg; Pkg.develop(path=\".\"); Pkg.instantiate()"
julia --project=. -e "using Pkg; Pkg.test()"
julia -t auto --project=scripts scripts/asep_spacetime.jl --device auto
```

---

## Requirements

All requirements are listed, with version bounds, in two files. Their exact tested versions are pinned in the matching `Manifest.toml`.

| File | Used for | Packages |
|---|---|---|
| `Project.toml` | the `TrafficForecast` package and its tests | KernelAbstractions (CPU/GPU kernels), Random, Statistics; CUDA (tests only, optional) |
| `scripts/Project.toml` | the scripts | TrafficForecast, CairoMakie (plots), CUDA (GPU), DelimitedFiles, Printf |
| `LocalPreferences.toml`, `scripts/LocalPreferences.toml` | the CUDA toolkit version | pins CUDA **12.6** |

- **Julia 1.10** (the long-term-support release) or newer.
- **CUDA.jl 5.x.** CUDA.jl 6.x failed to precompile on Julia 1.10 in testing (December 2026), so `[compat]` holds it at 5.x.
- **CUDA 12.x toolkit.** CUDA 13 dropped Pascal GPUs (GTX 10xx, compute capability 6.x). The toolkit is pinned to 12.6, which supports every NVIDIA GPU from Maxwell (GTX 9xx) on. It needs an NVIDIA driver that supports CUDA 12.6 or newer (version 560 or newer; `nvidia-smi` shows the supported CUDA version).
- **GPU memory.** The code uses about 22 bytes per site (two copies of the road at 1 byte each, 16 bytes of measurements and 4 bytes of scratch space). A batch of 10⁷ sites therefore needs about 220 MB, far below the 4 GB of a GTX 1050. Recording space-time diagrams adds 1 byte per site per recorded step. There is no floating-point state: positions and velocities are integers, and the random numbers are Float32, which is fast on every GPU.

---

## The scripts and their figures

Each script writes `figures/<name>.svg` (vector) and `figures/<name>.png` (300 dpi), the numbers behind the plot to `data/<name>.csv`, and a short summary to the terminal. Every script takes `--help`, `--device cpu|gpu|auto` and `--seed`.

| Script | Figure | Report |
|---|---|---|
| `asep_spacetime.jl` | space-time diagrams of the ASEP on a ring, one figure per update scheme (3 × 3: q × ρ) | Figs 1.1–1.4 |
| `asep_fundamental_diagram.jl` | measured J(ρ) for all five schemes, each with its exact result where one exists | Fig 1.5 |
| `asep_open_profiles.jl` | density profiles on an open road, α × β grid, with the exact bulk density | Fig 1.6 |
| `asep_open_phase_diagram.jl` | heatmaps of density, current and Δρ over 40 × 40 (α, β) points, with the exact phase boundaries | Fig 1.7 |
| `nasch_spacetime.jl` | NaSch (`--model nasch`, vmax 5) or VDR (`--model vdr`, vmax 7, p0 = 0.8) space-time diagrams | Figs 2.1, 2.4 |
| `nasch_fundamental_diagram.jl` | J(ρ) of NaSch and VDR for p = 0.2, 0.5, 0.8, with the exact p = 0 line | Figs 2.3, 2.5 |
| `jam_velocity.jl` | measured jam speed against p, and the p that gives a realistic jam speed | Fig 2.2 |
| `benchmark.jl` | CPU vs GPU timings | |

Error bars and bands are ±1 standard error of the mean over independent replicas (independent roads with different random numbers).

## The update rules

`--scheme` (or the `scheme` argument in Julia) chooses how cars are updated in one time step:

| Scheme | Rule | GPU mapping |
|---|---|---|
| `Parallel()` | all cars at once, from the old configuration (standard for NaSch) | one thread per site |
| `Sequential()` | cars one after another, rear car first, so each car moves before the car ahead | one thread per road |
| `BackwardSequential()` | front car first, so platoons can move as a block | one thread per road |
| `Shuffle()` | every car once, in a new random order each step | one thread per road |
| `RandomSequential()` | L random picks per step (L + 1 on an open road, the extra slot being the entry), with repetition | one thread per road |

On an open road, a car enters at rest on site 1 with probability α if that site is free, and the car on site L leaves with probability β. Cars must stop at site L before they can leave. For vmax = 1 these are the standard ASEP rules. In the sequential schemes the entry is one more "agent" in the update order: it comes first for sequential, last for backward sequential, and at a random place for shuffle.

**Defaults.** The ring-road scripts use the parallel update, which is the standard for NaSch, as in the report. The open-road scripts use random sequential, the scheme whose phase diagram is known exactly. Every scheme works with every model and boundary.

## Using the package from Julia

```julia
using TrafficForecast
using CUDA                       # optional: enables the GPU

b = RoadBatch(1000;                                   # 1000 sites per road
              model    = [ASEP(0.75), NaSch(vmax=5, p=0.2), VDR(vmax=7, p=0.2, p0=0.8)],
              boundary = Periodic(),                  # or Open(α, β), or a vector of them
              density  = 0.05:0.05:0.95,
              replicas = 16,
              device   = select_device(:auto; work=1000 * 3 * 19 * 16))
run!(b, 5000, Parallel(); burnin=2000)                # or Sequential(), Shuffle(), ...
s = summarize(b, current(b))                          # mean and standard error per parameter set
frames = run!(b, 100; record=true)                    # lattice snapshots for space-time diagrams
```

Every combination of model × boundary × density × replica is one column of the batch, and one kernel launch advances all of them. Start reading the code at `src/models.jl` (the three types: model, boundary, scheme) and `src/road.jl` (the engine).

| File | Contents |
|---|---|
| `src/models.jl` | `NaSch`, `ASEP(q)`, `VDR(...)`; `Periodic`, `Open`; the five schemes |
| `src/road.jl` | `RoadBatch`, the kernels, `step!`, `run!`, observables (`current`, `density_profile`, `mean_density`, `mean_velocity`, `summarize`) |
| `src/rng.jl` | the counter-based random numbers (see below) |
| `src/device.jl`, `ext/` | CPU/GPU selection; the CUDA extension loads only when CUDA.jl is loaded |
| `src/theory.jl` | exact results used in tests and plots |
| `src/analysis.jl` | jam-speed measurement |
| `src/plot_style.jl` | the shared figure style (colourblind-safe palette, sizes, export) |
| `tools/nopermissions_chmod.jl` | the Windows chmod fix (loaded by `setup.sh` and `run.sh` on Windows) |
| `tools/check_gpu_kernels.jl` | compiles both GPU kernels for sm_61 without a GPU and validates them (instructions inside) |

**Random numbers.** Each random number is a hash of (seed, road, time step, slot), so no generator state is shared between threads. As a result, the **CPU and the GPU produce bit-identical results** for the same seed (`test/test_gpu.jl` checks this for every scheme and boundary).

**`--device auto`** uses the GPU only when CUDA.jl loads, a GPU works, and the batch has at least 2¹⁸ ≈ 260 000 site updates per step. Smaller batches are faster on the CPU, because launching a GPU kernel has a fixed cost. Use `bash run.sh benchmark` to see where the crossover is on your machine.

## Tests

`bash run.sh test` runs `test/runtests.jl` in the scripts environment (or use `Pkg.test()`). It checks:

- **Invariants after every single step, for every scheme and both boundaries:** no car is created or destroyed (the old "ghost car"); velocities stay in 0…vmax; no car moves more than vmax sites; on a ring each car's velocity equals the distance it just moved.
- **The ASEP_OBC aliasing bug:** with a left-to-right sequential sweep, each particle moves at most one site per step.
- **Exact results:**
  - parallel ASEP current (1 − √(1 − 4qρ(1 − ρ)))/2;
  - random-sequential qN(L − N)/(L(L − 1));
  - backward-sequential qρ(1 − ρ)/(1 − qρ);
  - deterministic NaSch min(vmax ρ, 1 − ρ);
  - the open ASEP's bulk density and current in its low-density, high-density and maximal-current phases;
  - jam speed exactly −1 site per step without dawdling.
- **Reproducibility** (same seed, same result), the random-number generator, device selection and edge cases.
- **On a GPU:** CPU and GPU agree exactly.

## Timings

`bash run.sh benchmark` prints this table. It was measured on a laptop with an Intel Core i5-8300H (2.30 GHz, 8 Julia threads) and an NVIDIA GeForce GTX 1050 (4 GB), Julia 1.10.14, CUDA 12.6 toolkit. "Updates/s" means site updates per second.

| workload | roads × sites | CPU (updates/s) | GPU (updates/s) | GPU speed-up |
|:--|--:|--:|--:|--:|
| parallel NaSch, ring | 16 × 1000 | 2.91e+08 | 5.02e+07 | 0.2× |
| parallel NaSch, ring | 256 × 1000 | 2.95e+08 | 8.65e+08 | 2.9× |
| parallel NaSch, ring | 4096 × 1000 | 3.81e+08 | 1.17e+09 | 3.1× |
| random-sequential NaSch, ring | 16 × 1000 | 7.5e+07 | 8.71e+06 | 0.1× |
| random-sequential NaSch, ring | 256 × 1000 | 7.34e+07 | 9.97e+07 | 1.4× |
| random-sequential NaSch, ring | 4096 × 1000 | 1.69e+08 | 3.18e+08 | 1.9× |
| random-sequential ASEP, open | 16 × 1000 | 6.69e+07 | 1.3e+07 | 0.2× |
| random-sequential ASEP, open | 256 × 1000 | 7.91e+07 | 1.43e+08 | 1.8× |
| random-sequential ASEP, open | 4096 × 1000 | 1.81e+08 | 3.31e+08 | 1.8× |

On a 4-core cloud machine (Intel Xeon, 2.1 GHz, no GPU), every figure script finishes in under about a minute on the CPU (`asep_open_phase_diagram.jl`, the largest, takes about 30 s of simulation).

---

## What changed compared with the notebooks

**Bugs fixed** (each has a test that would have caught it):

| Notebook | Bug | Effect | Fix |
|---|---|---|---|
| ASEP_OBC | `temp = container` aliases the array instead of copying it, and the sweep runs left to right | one particle could hop many sites in one step | proper sequential and parallel updates |
| ASEP_OBC, NaSch | the "current" plotted was the formula qρ(1 − ρ), not a measurement | the fundamental diagrams showed theory, not simulation | the current is measured from the distance travelled |
| NaSch | the last car is overwritten by a copy of the first (a "ghost car") | one car too many: ρ and ⟨v⟩ are inflated | the car number is conserved, and this is tested |
| NaSch | positions mix 0…L−1 (`%`) and 1…L | a car can sit on site 0, which does not exist | one convention, sites 1…L |
| NaSch | the open-boundary branch uses undefined `i` and `δ`, and `ρ_site .+= ρ_site` discards the running sum | the open-boundary code could not run | rewritten, with exact-result tests |
| NaSch | no burn-in | the start-up transient biases the averages | `--burnin` in every script (default 1000–3000 steps; 0 for the space-time diagrams, which show the start-up on purpose) |
| NaSch | the parallel-update diagrams were compared with qρ(1 − ρ) | wrong theory curve | each scheme is compared with its own exact result |

**Results that differ from the report** (for the project page):

| Report | New | Cause |
|---|---|---|
| Fig 1.5 caption: theory "J = qρ(ρ − 1)" for all schemes | J = qρ(1 − ρ) is exact only for random-sequential update. Parallel and sequential follow (1 − √(1 − 4qρ(1 − ρ)))/2, which is higher (0.146 against 0.125 at q = ρ = 0.5). Backward sequential follows qρ(1 − ρ)/(1 − qρ). | wrong reference formula (and a sign typo) |
| Fig 1.5: "random sequential closest to theory" | every scheme matches its own exact result | as above |
| Fig 1.5: q = 1 curves | backward sequential at q = 1 saturates at J = 1/2 for ρ > 1/2. The site where each sweep starts splits platoons, a finite-ring effect of ordered updates. | new observation |
| Fig 2.2: realistic p ≈ 0.2, from a line drawn by eye | jam speed measured from the simulation. The −4 m/s target is reached at **p ≈ 0.14** with the report's conversion (vmax = 10, 2 s per step), and at **p ≈ 0.47** with vmax = 5 (1 s per step), the value actually simulated. | the report mixed the two vmax values; c in sites per step depends only on p |
| §1.2 parameter table (q = 0.9, α ∈ {0.1, 0.3, 0.8}, β ∈ {0.2, 0.4, 0.7}) | q = 0.95, α ∈ {0.1, 0.4, 1.0}, β ∈ {0.1, 0.6, 1.0}, which is what the code and Fig 1.6 used | the table did not match the code |
| §2 parameter table p ∈ {0.2, 0.5, 0.7} | p ∈ {0.2, 0.5, 0.8}, as in the code and figures | the table did not match the code |

---

## Moving this into the MLab repository

1. Copy this folder to `MLab/traffic_forecast/`.
2. Run `bash setup.sh`, then `bash run.sh test`, then `bash run.sh benchmark`, and paste the benchmark table into **Timings** above.
3. Once the results look right, move `ASEP_OBC.ipynb` and `NaSch.ipynb` into `MLab/legacy/`.
4. Commit everything except `.env.sh`. That includes `Project.toml`, both `Manifest.toml` files, both `LocalPreferences.toml` files, and `figures/` and `data/` if you want the outputs versioned.
