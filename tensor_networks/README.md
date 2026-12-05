# Tensor Networks: quantum phase transitions in spin chains

Matrix product states (MPS) and the density-matrix renormalisation group (DMRG), in Julia with [ITensors.jl](https://itensor.org), running on the CPU or on an NVIDIA GPU. Two quantum phase transitions are studied:

- the **transverse-field Ising chain** (spin 1/2, open ends)

  $$H = -\sum_{i=1}^{L-1} S^z_i S^z_{i+1} \;-\; g\sum_{i=1}^{L} S^x_i ,$$

  with an ordered phase for g < g_c = 1/2 and a disordered one above, and
- the **bilinear-biquadratic spin-1 chain**

  $$H = \sum_{i=1}^{L-1}\Big[\cos\theta\; \mathbf S_i\cdot\mathbf S_{i+1} \;+\; \sin\theta\,\big(\mathbf S_i\cdot\mathbf S_{i+1}\big)^2\Big],$$

  with the AKLT point tan θ = 1/3, its hidden (string) order, edge spins, and the critical point θ_c = −π/4.

A warm-up cuts random states into MPS by hand to show why they do not compress.

This folder replaces the notebooks now in `legacy/Tensor Nets Source/` (MLab, Computational Physics, Univ. of Cologne, 2023; tasks from the course manual *Tensor Networks: Quantum phase transitions* by M. Rizzi and M. Schmitt). Every task of the manual's Section 3 has a script and a figure. Several bugs in the notebooks were fixed along the way (see [What changed](#what-changed-compared-with-the-notebooks)).

---

## Quick start

You need **bash**. On Windows, that is **Git Bash**, which comes with [Git for Windows](https://git-scm.com/download/win). Nothing else has to be installed beforehand: `setup.sh` installs Julia and every package it needs.

```bash
cd /d/path/to/MLab/tensor_networks       # Git Bash writes D:\path as /d/path
bash setup.sh                            # install what is missing (first run: 10–30 min)
bash run.sh test                         # run the tests (about 5 minutes, mostly compilation)
bash run.sh benchmark                    # CPU vs GPU timings
bash run.sh figures                      # make every figure in figures/ (about 1–2 hours on a laptop CPU)
```

### What `setup.sh` does

Exactly what it does for `traffic_forecast/` and `quantum_emulator/`, and it shares their Julia and package store, so on a machine that already has those it only adds ITensors.

| Step | Checks for | If missing, installs | Where |
|---|---|---|---|
| 1 | Julia ≥ 1.10, first in the install folder, then on your `PATH` | the official portable Julia 1.10.14 (the LTS release), after checking its SHA-256 | `D:\Software\julia-1.10.14` |
| 2 | an NVIDIA driver (`nvidia-smi`) supporting CUDA 12 | nothing (drivers cannot be installed by a script; you get a link) | |
| 3 | the Julia packages in `Project.toml` and `scripts/Project.toml` | exactly the versions in the `Manifest.toml` files | `D:\Software\julia-depot` |
| 4 | a working CUDA setup (if there is a GPU) | the CUDA 12.6 toolkit, downloaded by CUDA.jl, then one small DMRG run on the GPU | `D:\Software\julia-depot` |

- **Install folder.** The default is `D:\Software` on Windows (`~/Software` on Linux and macOS). Change it with `bash setup.sh --prefix /e/Tools`. Nothing is installed under `C:`.
- **Windows quirks** (`chmod ... EINVAL`, symlink and NVML warnings) are handled as in the other two projects: every Julia that `setup.sh` and `run.sh` start on Windows loads `tools/nopermissions_chmod.jl`.
- **No GPU?** Everything runs on the CPU. `bash setup.sh --cpu-only` skips the GPU steps.

### Without the scripts (Julia already installed, any terminal)

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=scripts -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=scripts test/runtests.jl
julia -t auto --project=scripts scripts/tfim_order.jl --help
```

## Requirements

| File | Used for | Packages |
|---|---|---|
| `Project.toml` | the `TensorNets` package and its tests | ITensors 0.9, ITensorMPS 0.4, Adapt, LinearAlgebra, Random, Statistics; CUDA (optional, an extension) |
| `scripts/Project.toml` | the scripts | TensorNets, ITensors, ITensorMPS, CairoMakie (plots), CUDA (GPU), DelimitedFiles, Printf, Statistics |
| `LocalPreferences.toml`, `scripts/LocalPreferences.toml` | the CUDA toolkit version | pins CUDA **12.6** |

- **Julia 1.10** (the long-term-support release) or newer.
- **CUDA.jl 5.x** (6.x failed to precompile on Julia 1.10 in testing, December 2026) and the **CUDA 12.x toolkit** (CUDA 13 dropped Pascal GPUs such as the GTX 10xx).
- **Threads.** Parameter scans run independent blocks of field values on separate Julia threads; `run.sh` starts Julia with `JULIA_NUM_THREADS=auto`.

---

## The scripts and their figures

Each script writes `figures/<name>.svg` and `figures/<name>.png` (300 dpi), the numbers behind the plot to `data/<name>.csv`, and a summary to the terminal. Every script takes `--help`; the DMRG scripts also take `--device cpu|gpu|auto` and `--precision 64|32`.

| Script | Manual task | What it shows | CPU time (4 cores) |
|---|---|---|---|
| `random_state.jl` | 3.1 | entropy of every cut of random states (L = 10, 14, 18, 50 samples each) against Page's formula; the middle-cut Schmidt values against Marchenko–Pastur | 1.5 min |
| `tfim_order.jl` | 3.2.1–3 | ⟨M²⟩ against g, the Binder cumulant U_L for L = 40, 60, 80, 100, crossings, and the scaling collapse that gives ν | 6 min |
| `tfim_gap.jl` | 3.2.4 | the gap ΔE (odd minus even sector) against the exact free-fermion gap, and the collapse that gives z | 14 min |
| `tfim_entropy.jl` | 3.2.5 | half-chain entropy at g = 1/2 for L = 20 … 120 against ln L, and the entropy of every cut of one state against the chord length; both give c | 3.5 min |
| `aklt.jl` | 3.3.1 | the AKLT ground state: χ = 2, exact energy, the edge spins (S^z = 1 sector), exponential spin correlations vs. constant string order −4/9 | 4 min |
| `string_order.jl` | 3.3.2 | the string correlator at distance L/2 against θ for L = 40, 80 (χ ≤ 100); it falls to zero towards θ_c = −π/4, more sharply for the longer chain | 22 min |
| `blbq_entropy.jl` | 3.3.3 | entropy profile at θ = −π/4 (L = 80), even/odd alternation, central charge from sizes L = 20 … 80 and from one state at χ = 64, 128, 256 | 9 min |
| `precision_study.jl` | | Float32 against Float64 for the Ising analysis (energies, gaps, entropies, U_L, ν, z) | 15 min |
| `benchmark.jl` | | seconds per DMRG sweep against χ: CPU vs GPU, Float64 vs Float32, block-sparse vs dense | 10 min (χ ≤ 256) |

(Times are from a 4-core cloud machine; most of the first script run is compilation.)

### Results (CPU, Float64)

| Quantity | Result | Exact / literature |
|---|---|---|
| random states, middle-cut entropy L = 18 | 5.7384 | Page 5.7383 |
| TFIM energies, L ≤ 100 | within 3×10⁻⁸ of exact | free fermions |
| TFIM gaps, L ≤ 100 | within 2×10⁻⁸ of exact | free fermions |
| Binder crossings of neighbouring sizes | g = 0.4991, 0.4996, 0.4997 | g_c = 1/2 |
| ν (Binder collapse, L = 40 … 100) | 1.005 ± 0.079 | 1 |
| z (gap collapse, ν = 1) | 0.983 ± 0.023 (exact gaps give the same) | 1 |
| c, TFIM, half-chain entropies L = 20 … 120 | 0.519 ± 0.002 (exact entropies give the same) | 1/2 (the excess is a finite-size correction) |
| c, TFIM, one state L = 120 | 0.515 | 1/2 |
| AKLT energy L = 100 | −62.6130976713 = −(2/3)(L−1) cos θ | exact |
| AKLT string order, r = 2 … 30 | −0.444444 | −4/9 |
| AKLT edge magnetisation (S^z = 1) | 0.5000 per half of the chain | 1/2 |
| c, spin-1 chain at θ = −π/4, one state L = 80 | 1.499 (χ = 64), 1.588 (χ = 128), 1.596 (χ = 256) | 3/2 (logarithmic corrections at this point make finite chains overshoot) |
| c, spin-1 chain, half-chain entropies L = 20 … 80 | 1.655 ± 0.009 | 3/2 |
| string order at the AKLT point, L = 40 and 80 | −0.444444 | −4/9 |

## How it works

**Models with symmetries.** ITensors stores tensors block by block when a quantum number is conserved, which saves time and memory and lets DMRG target one symmetry sector. The spin-1 chain conserves total S^z. The Ising chain conserves the spin-flip parity Π σˣ; to use it, `tfim_mpo` builds the same Hamiltonian with the spin axes turned by 90° (coupling S^x S^x, field along z), so the order parameter is Σ S^x / L in the code and Σ S^z / L in the physics. Energies, gaps and entropies do not depend on the axes.

**Gap from two ground states.** With the parity sector fixed, the gap is E(odd) − E(even), two ordinary ground-state runs. The manual's method (the lowest state orthogonal to the ground state, `ground_state(H, ψ0, set; ortho=[ψ], weight)`) is kept and tested to give the same number, but the sector method does not need a penalty weight and cannot converge to the wrong state.

**Warm starts and threads.** `scan` cuts a list of field values into one block per thread; inside a block each DMRG run starts from the previous ground state, which usually needs 2–5 sweeps instead of 10–20. BLAS is switched to one thread meanwhile.

**Exact references.** The Ising chain with open ends maps to free fermions (Jordan–Wigner). `tfim_free_fermion` and `tfim_entropy_profile` give the exact energy, gap and the entanglement entropy of every cut from a 2L × 2L matrix, for any L, so DMRG is checked at the sizes actually used. `tfim_dense` and `blbq_dense` diagonalise small chains exactly. `aklt_mps` builds the exact AKLT state from the manual's construction (Eqs. 17–23).

**Observables.** Schmidt values come from one SVD at the orthogonality centre. ⟨M²⟩ uses the MPO of (Σ S/L)² (bond dimension 3) and ⟨M⁴⟩ = ‖M²ψ‖² is contracted exactly, with no truncated MPO products. The string correlator is a product MPO between two bulk sites, centred in the chain so that the edge spins of the AKLT state do not enter.

**Fits.** `collapse_nu` and `collapse_z` minimise the Bhattacharjee–Seno measure of how far the rescaled curves lie apart; the error bar is where that measure doubles. The window |g − g_c| ≤ 0.03 keeps the rescaled variable of order one. With a window of 0.1 even the exact gaps give z ≈ 0.85, because the ordered-side gaps are far outside the scaling regime. `central_charge_profile` fits S(l) against ln[(2L/π) sin(πl/L)] (Calabrese–Cardy for open ends), skipping a few cuts at each end; for the spin-1 chain it uses even cuts only, because the entropy alternates between even and odd cuts.

**GPU and precision.** `on_device(x, :gpu)` moves an ITensor, MPS or MPO to the GPU (keeping the element type), `with_eltype(Float32, x)` changes the precision, and DMRG then runs every contraction, SVD and eigensolver step on the GPU. `--device auto` uses the GPU only when the bond dimension may reach 1024: on the GTX 1050 the CPU was faster at every χ up to 256 (see Timings), so in practice `auto` runs on the CPU and the GPU is used only with `--device gpu`.

### Float32 or Float64?

`scripts/precision_study.jl` runs the Ising analysis (L = 40, 60, 80, g = 0.40 … 0.60) in three ways. Largest differences:

| | energy error | gap error | entropy error | max ‖U − U₆₄‖ | ν (window 0.03) | z (window 0.03) |
|---|---|---|---|---|---|---|
| Float64, cutoff 10⁻¹⁰ | 1.2×10⁻⁸ | 3×10⁻⁹ | 2×10⁻⁶ | 0 | 1.027 | 0.997 |
| Float32, cutoff 10⁻⁷ | 1.5×10⁻⁴ | 8×10⁻⁵ | 5×10⁻⁴ | 1.7×10⁻³ | 1.025 | 1.000 |
| Float32 + 2 Float64 sweeps | 1.2×10⁻⁸ | 3×10⁻⁹ | 3×10⁻⁶ | 1×10⁻⁵ | 1.027 | 0.997 |

So Float32 is good enough for ν and z here: the exponents agree with Float64 to about 0.003. It is about 10⁴ times less accurate in the energies, and its energies can even fall slightly *below* the exact ground state (rounding breaks the variational bound). On the CPU a Float32 sweep is about twice as fast at large χ (see Timings), but with its looser tolerance it needs more sweeps, so overall the scans took longer and the CPU default stays Float64. On the GTX 1050 Float32 did not help either: with block-sparse tensors a GPU sweep takes as long as in Float64, and the critical spin-1 run needed up to three times as many sweeps (4 h 10 min against 2 h 10 min). Two Float64 sweeps after a Float32 run recover full accuracy.

## Using the package from Julia

```julia
using TensorNets, ITensors, ITensorMPS
using CUDA                                         # optional: enables the GPU

L, g = 80, 0.5
s  = tfim_sites(L)                                 # spin 1/2 with spin-flip parity conserved
H  = tfim_mpo(s, g)
set = DMRGSettings(maxdim=[10, 20, 40, 80, 200], cutoff=1e-10)
gs = ground_state(H, tfim_product_state(s, :even), set)
ex = ground_state(H, tfim_product_state(s, :odd), set)
gap = ex.energy - gs.energy                        # compare: tfim_free_fermion(L, g).gap
S  = entanglement_profile(gs.psi)                  # compare: tfim_entropy_profile(L, g)
m  = moments(gs.psi, magnetisation_mpo(s, TFIM_ORDER_OP))
U  = binder(m.M2, m.M4)

# the same on the GPU in single precision
Hg = on_device(with_eltype(Float32, H), :gpu)
ψg = on_device(with_eltype(Float32, tfim_product_state(s, :even)), :gpu)
ground_state(Hg, ψg, DMRGSettings(maxdim=[200], cutoff=1e-7))
```

| File | Contents |
|---|---|
| `src/random_state.jl` | `random_state`, `mps_decomposition` (successive SVDs on plain arrays, CPU or GPU), `vn_entropy`, `page_entropy`, `marchenko_pastur_ranked` |
| `src/models.jl` | `tfim_sites`, `tfim_mpo`, `tfim_product_state`, `blbq_sites`, `blbq_mpo`, `blbq_product_state`, `aklt_mps`, `θ_AKLT` |
| `src/dmrg.jl` | `DMRGSettings`, `ground_state` (with convergence stop and optional orthogonal states), `energy_variance`, `scan` |
| `src/observables.jl` | `schmidt_probabilities`, `entanglement_entropy`, `entanglement_profile`, `magnetisation_mpo`, `moments`, `binder`, `string_correlator`, `bulk_pairs` |
| `src/exact.jl` | free-fermion TFIM (`tfim_free_fermion`, `tfim_entropy_profile`), dense Hamiltonians for small L, `aklt_energy` |
| `src/analysis.jl` | `linear_fit`, `crossing`, `collapse_nu`, `collapse_z`, `central_charge_sizes`, `central_charge_profile`, `chord_length` |
| `src/device.jl`, `ext/` | CPU/GPU selection and precision; the CUDA extension loads only when CUDA.jl is loaded |
| `src/plot_style.jl` | the shared figure style (same colourblind-safe palette as the other MLab projects) |

## Tests

`bash run.sh test` runs 97 checks (about 5 minutes on 4 cores, mostly compilation):

- **Exact references:** free fermions against exact diagonalisation (energies, gaps, entropy of every cut, L = 8, five fields including the degenerate g = 0); the AKLT energy against exact diagonalisation.
- **Random states:** the MPS contracts back to the state, its tensors are left-orthogonal, its Schmidt values match a direct SVD of each cut, bond dimensions are d^min(l, L−l), and the average entropy of 40 states matches Page's formula.
- **DMRG, Ising chain:** energies (10⁻⁹), gaps (10⁻⁷) and entropy profiles (10⁻⁶) against free fermions at L = 20; the orthogonal-state gap equals the parity gap; ⟨M²⟩, ⟨M⁴⟩ against exact diagonalisation; energy variance; a threaded warm-started scan.
- **DMRG, spin-1 chain:** ground energies at five θ against exact diagonalisation, with and without S^z conservation; the exact AKLT MPS (all four edge states) has χ = 2, the exact energy and string order −4/9; DMRG reproduces energy, string order and the two Schmidt weights 1/2.
- **Analysis:** fits, crossings and collapses recover known exponents and central charges from synthetic data.
- **Float32** DMRG on the CPU stays within 10⁻⁵ (relative) of the exact energy.
- **On a GPU** (`test/test_gpu.jl`, runs automatically when CUDA works): GPU SVDs of the warm-up, Ising DMRG in Float64 and Float32 against free fermions, AKLT DMRG.

## Timings

`bash run.sh benchmark --chis 32,64,128,256` (critical spin-1 chain θ = −π/4, L = 60, seconds for one sweep at full χ). Laptop with an Intel Core i5-8300H (2.30 GHz, 4 cores, 8 Julia threads) and an NVIDIA GeForce GTX 1050 (4 GB), Julia 1.10.14, CUDA 12.6 toolkit, ITensors 0.9.32:

| χ | CPU Float64 block-sparse | CPU Float32 block-sparse | GPU Float64 block-sparse | GPU Float32 block-sparse | CPU Float64 dense | CPU Float32 dense | GPU Float64 dense | GPU Float32 dense |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 32 | 1.60 s | 1.53 s | 96.82 s | 108.80 s | 2.24 s | 1.73 s | 4.00 s | 3.95 s |
| 64 | 3.38 s | 2.45 s | 116.50 s | 117.79 s | 9.44 s | 5.76 s | 8.56 s | 9.84 s |
| 128 | 7.25 s | 5.56 s | 123.98 s | 123.53 s | 34.65 s | 19.99 s | 27.21 s | 20.85 s |
| 256 | 33.43 s | 24.73 s | 166.94 s | 149.98 s | 144.46 s | 80.13 s | 231.74 s | 95.89 s |

- **On this GPU the CPU always wins.** The fastest GPU option (dense, Float32) takes 96 s per sweep at χ = 256, about 4 times longer than the CPU with block-sparse tensors in Float32 (25 s).
- **Block-sparse tensors do not suit the GPU.** A block-sparse sweep takes 100–170 s on the GPU at every χ: the time goes into handling many small blocks one at a time, not into arithmetic. Switching to dense tensors on the GPU (`conserve_qns=false`) does not help either, because dense tensors cost so much more work that the CPU with blocks stays ahead.
- **Float64 is slow on a GTX 1050** (consumer cards compute in Float64 at 1/32 of their Float32 speed): at χ = 256 dense Float64 takes 232 s on the GPU and 144 s on the CPU.
- **Quantum numbers pay off on the CPU.** With S^z conserved, a sweep at χ = 256 is 3–4 times faster than with dense tensors.
- **Float32 saves about a quarter of the time per sweep** at χ ≥ 64 on the CPU with block-sparse tensors (about 40 % with dense ones). In the precision study it still took longer overall, because with its looser tolerance it needed more sweeps to settle, so the CPU default stays Float64.
- A larger GPU with fast Float64 might change this at χ ≥ 512; `select_device` therefore keeps the GPU for `--device auto` only at χ ≥ 1024, a size no script uses, so on this laptop `auto` always means the CPU.

Earlier measurement on a 4-core cloud machine (Intel Xeon, 2.1 GHz, no GPU), Julia 1.10.4:

| χ | CPU Float64 block-sparse | CPU Float32 block-sparse | CPU Float64 dense | CPU Float32 dense |
|--:|--:|--:|--:|--:|
| 32 | 1.8 s | 1.9 s | 1.0 s | 0.9 s |
| 64 | 3.3 s | 2.5 s | 4.3 s | 2.4 s |
| 128 | 6.9 s | 4.2 s | 19.6 s | 10.5 s |
| 256 | 21.5 s | 11.5 s | 120.7 s | 53.3 s |

---

## What changed compared with the notebooks

**Bugs fixed** (each now covered by a test or by an exact reference):

| Notebook | Bug | Effect | Fix |
|---|---|---|---|
| Task 3.1 | the entropy loop started at bond 2, a fake 0 was prepended, and the last "cut" (after site L) is no cut at all | the left end of the entropy plot showed 0 instead of ≈ ln 2, and a trivial 0 was appended | entropy of every real cut l = 1 … L−1; tested against direct SVDs |
| Task 3.1 | one random state per size, entropy not averaged | noisy curves, no comparison | 50 samples per size, against Page's formula |
| Task 3.2B | `nu()` read the undefined globals `sizes` and `g`, and ignored its argument (it used the global `BC`) | worked only by accident in the notebook session | `collapse_nu(g, U, Ls; ...)` with explicit arguments |
| Task 3.2B/C | collapse window \|g − g_c\| up to 0.15 (ν) and a hand-picked index range (z) | biased exponents (the window alone moves z from 1.0 to 0.85 for exact data) | window 0.03, documented |
| Task 3.2B | ⟨M⁴⟩ from truncated MPO products `apply(M², M²)` | uncontrolled error | exact contraction ‖M²ψ‖² |
| Task 3.2C | excited state by a penalty weight 20g + 20 and random restarts | fragile; can converge to the wrong state | gap from the two parity sectors; orthogonal-state method kept as a cross-check |
| Task 3.3A | string correlator between sites 1…5 and 96…100 | the AKLT edge spins sit exactly there, so the "bulk" order was not measured | bulk sites, centred, distance L/2 |
| Task 3.3B | central-charge fit against sin(π(l−1)/L) instead of sin(πl/L), including the trivial point l = L, with bond dimension capped at 40 at the critical point | c came out wrong (report 1.71, the notebook's own fit 1.45) | correct chord length, real cuts only, even cuts, χ up to 400 and a χ-convergence check |
| Report Eq. 2.1 | the Hamiltonian is printed with S^z S^z and a minus sign | typo only; the code was right | |
| all | everything serial, random restarts at every g, `.jld2` files not in the repo | slow, results not reproducible | warm starts, threads, CSV data in `data/` |

**Results that differ from the report** (for the project page notes, not for the page itself):

| Report | New | Cause |
|---|---|---|
| ν ≈ 1.05 | 1.005 ± 0.079 | narrower window, larger L, exact ⟨M⁴⟩ |
| z ≈ 0.99 | 0.983 ± 0.023 | |
| c ≈ 0.48 (TFIM) | 0.519 (sizes 20 … 120), 0.515 (one state); the exact free-fermion entropies give the same | the old sizes 61 … 80 mixed odd and even L |
| c ≈ 1.71 (spin-1; the notebook's own fit prints 1.45) | 1.60 (one state L = 80, χ = 256), 1.66 (sizes 20 … 80) | chord-length bug, trivial point, χ = 40; the remaining excess over 3/2 is the known slow convergence at this point and is the place where larger L and χ on the GPU would help |
| random MPS entropy "symmetric", left end 0 | symmetric including the ends (≈ ln 2 at l = 1) | Task 3.1 loop bug |

---

## Moving this into the MLab repository

1. Copy this folder to `MLab/tensor_networks/`.
2. `bash setup.sh`, then `bash run.sh test`, then `bash run.sh benchmark`, and paste the benchmark table into **Timings** above.
3. Optionally `bash run.sh blbq_entropy --device gpu` (and `--precision 32`) and compare with the CPU result.
4. Move the folder `Tensor Nets Source/` into `MLab/tensor_networks/legacy/`. Keep the course manual PDF out of the public repo unless the authors agree.
5. Commit everything except `.env.sh` and `logs/`. That includes `Project.toml`, both `Manifest.toml` files, both `LocalPreferences.toml` files, and `figures/` and `data/` if you want the outputs versioned.
