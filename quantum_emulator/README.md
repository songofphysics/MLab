# Quantum Circuit Emulator

A full-state quantum circuit emulator written in Julia, running on the CPU or on an NVIDIA GPU, and used to simulate the dynamics of the **quantum Ising chain**

$$H = -J\sum_{i=1}^{L} Z_i Z_{i+1} \;-\; h_z\sum_{i=1}^{L} Z_i \;-\; h_x\sum_{i=1}^{L} X_i \qquad (Z_{L+1}\equiv Z_1)$$

with a second-order **Suzuki–Trotter circuit**. Its main application is **confinement**: with a longitudinal field $h_z>0$, pairs of domain walls bind into "mesons", whose masses show up as the frequencies of the magnetisation after a quench (Kormos, Collura, Takács & Calabrese, *Nat. Phys.* **13**, 246 (2017), [arXiv:1604.03571](https://arxiv.org/abs/1604.03571)).

This folder replaces `QuantumEmulator.ipynb` (MLab, Computational Physics, Univ. of Cologne, 2023; tasks from the course manual *Quantum Circuits: Quantum Dynamics and Circuit Emulator* by M. Schmitt). Every task of the manual's Section 3.1 has a script and a figure. Several bugs in the notebook were fixed along the way (see [What changed](#what-changed-compared-with-the-notebook)).

---

## Quick start

You need **bash**. On Windows, that is **Git Bash**, which comes with [Git for Windows](https://git-scm.com/download/win). Nothing else has to be installed beforehand: `setup.sh` installs Julia and every package it needs.

```bash
cd /d/path/to/MLab/quantum_emulator      # Git Bash writes D:\path as /d/path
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
bash run.sh meson_spectrum --help         # options of one script
bash run.sh quench_dynamics --L 20        # run one script with options
bash run.sh julia                         # interactive Julia with everything loaded
```

### Without the scripts (Julia already installed, any terminal)

```bash
julia --project=. -e "using Pkg; Pkg.instantiate()"
julia --project=scripts -e "using Pkg; Pkg.develop(path=\".\"); Pkg.instantiate()"
julia --project=. -e "using Pkg; Pkg.test()"
julia -t auto --project=scripts scripts/quench_dynamics.jl --device auto
```

---

## Requirements

All requirements are listed, with version bounds, in two files. Their exact tested versions are pinned in the matching `Manifest.toml`.

| File | Used for | Packages |
|---|---|---|
| `Project.toml` | the `QuantumEmulator` package and its tests | KernelAbstractions (CPU/GPU kernels), LinearAlgebra, Random, SpecialFunctions (Bessel functions), Statistics; CUDA (tests only, optional) |
| `scripts/Project.toml` | the scripts | QuantumEmulator, CairoMakie (plots), CUDA (GPU), DelimitedFiles, Printf, Statistics |
| `LocalPreferences.toml`, `scripts/LocalPreferences.toml` | the CUDA toolkit version | pins CUDA **12.6** |

- **Julia 1.10** (the long-term-support release) or newer.
- **CUDA.jl 5.x** with **KernelAbstractions 0.9**. CUDA.jl 6.x failed to precompile on Julia 1.10 in testing (December 2026), so `[compat]` holds it at 5.x.
- **CUDA 12.x toolkit.** CUDA 13 dropped Pascal GPUs (GTX 10xx). The toolkit is pinned to 12.6; it needs an NVIDIA driver that supports CUDA 12.6 or newer (version 560 or newer).
- **Precision.** The GPU uses **Float32** (complex 8 bytes per amplitude): consumer GPUs such as the GTX 1050 run Float64 about 32 times slower. Float32 gate entries are not exactly unitary, so the norm would drift with the number of gates; `evolve!` therefore renormalises Float32 registers at the end of each call (`trotter_step!` does not). The tests check that the amplitudes stay within 5×10⁻⁵ of Float64 after 250 Trotter steps, and the data behind the GPU figures agree with the CPU to about 2×10⁻⁵ or better. The CPU uses Float64. The exact references (Chebyshev evolution, diagonalisation) always use Float64.
- **GPU memory.** A register of B states of L qubits takes 8·B·2^L bytes in Float32, and a measurement workspace takes about twice that again. The default batch of 6 states fits a 4 GB card up to **L = 24** (≈ 0.8 GB per copy); a single state fits up to L = 27.

---

## The scripts and their figures

Each script writes `figures/<name>.svg` (vector) and `figures/<name>.png` (300 dpi), the numbers behind the plot to `data/<name>.csv`, and a short summary to the terminal. Every script takes `--help` and `--device cpu|gpu|auto`, and the quench scripts take `--initial up|down`.

| Script | Manual task | What it shows |
|---|---|---|
| `trotter_timing.jl` | 1 | time per Trotter step versus L, for the literal gate circuit and the fused version, against the expected O(L 2^L) |
| `trotter_accuracy.jl` | 2 | Trotter error of M(t) against the exact evolution for Δt = 0.5 … 0.025; the error ∝ Δt²; picks the largest Δt within `--tol` |
| `quench_dynamics.jl` | 3, 4, 5 | M(t), the correlation heatmaps C(x,t) and the half-chain entanglement entropy S(t), for h_z = 0 with h_x ∈ {0.25, 0.5, 0.75} and for h_x = 0.2 with h_z ∈ {0.15, 0.3, 0.45}, all six in one batch |
| `meson_spectrum.jl` | 6 | power spectrum of M(t) up to t = 200, with the exact meson masses and their differences from diagonalisation |
| `sampled_magnetisation.jl` | 7 | sample means from simulated projective measurements, the error versus the number of shots, and readout errors with and without correction |
| `benchmark.jl` | | CPU vs GPU timings |

**Initial state.** The default is `--initial up`, the state |00…0⟩ with every Z = +1, which is the ground state at h_x = 0, h_z > 0, as the manual asks and as in Kormos et al. (The manual writes |11…1⟩, but with its own convention Z|b⟩ = (1 − 2b)|b⟩ that state points *against* the field.) `--initial down` gives |11…1⟩, the state the notebook used, a "false vacuum" when h_z > 0.

**Default parameters.** J = 1 and Δt = 0.1 (from Task 2) except in `meson_spectrum.jl`, which uses Δt = 0.05 over its much longer time. L = 16 for the quench scripts, L = 12 for the accuracy and sampling scripts.

### Larger runs on the GPU

`figures/` and `data/` also hold two larger GPU (Float32) runs, with the size added to the file names. The scripts always write to the plain names, so rename the outputs of a larger run if you want to keep both.

| Command | Files | Time on the GTX 1050 laptop |
|---|---|---|
| `bash run.sh quench_dynamics --L 20 --device gpu` | `quench_*_L20_gpu.*` | 13 min |
| `bash run.sh meson_spectrum --L 18 --device gpu` | `meson_*_L18_gpu.*` | 45 min: 1 min of evolution on the GPU, the rest on the CPU (26 min of it exact diagonalisation); up to 13 GB of RAM |

- **With confinement** (h_x = 0.2, h_z > 0) L = 16 is already large enough: M(t) at L = 20 agrees with L = 16 within 2×10⁻⁶ and the entropy within 10⁻⁴ up to t = 25. The meson masses at L = 18 equal those at L = 16 to about 10⁻¹¹, and every spectral peak is within 2×10⁻⁴ of its exact mass.
- **Without confinement** (h_z = 0) the curves agree only at early times. Later they differ by up to 0.41 in M(t) and 1.4 in S(t), and the dips and revivals come later on the longer chain (for h_x = 0.75 the first revival of M(t) moves from t ≈ 11 to t ≈ 13.5). The late-time h_z = 0 curves are therefore finite-size effects, as expected when excitations travel around a finite ring.

## How it works

**The register.** A state of L qubits is a vector of 2^L complex amplitudes; a register is a matrix with one state per column, so one kernel launch updates a whole batch (for example the three field values of a task). Qubit i is bit (i − 1) of the basis index n, so qubit 1 is the least significant bit (the manual numbers the qubits the other way round; no result depends on it).

**Gates without matrices.** A single-qubit gate on qubit q only mixes the pairs of amplitudes whose indices differ in bit q − 1, so `apply_1q!` is a loop over the 2^(L−1) pairs (one GPU thread per pair); `apply_2q!` does the same with groups of four. That is the "sparse operator" approach of the manual's Section 1.7.1, with O(2^L) work per gate instead of the O(4^L) of a sparse `kron` matrix.

**The Trotter step as a circuit.** One second-order step e^{−iΔtB/2} e^{−iΔtA} e^{−iΔtB/2} is the circuit

- R_x(−h_xΔt) on every qubit,
- R_zz(−2JΔt) on every bond and R_z(−2h_zΔt) on every qubit,
- R_x(−h_xΔt) on every qubit again.

`TrotterStepper(...; scheme=:gates)` applies exactly these gates. The default `scheme=:fused` uses the fact that the middle layer is diagonal: the phase of basis state n depends only on its number of down spins and of domain walls, which are bit counts (`count_ones`), so the whole layer is one elementwise multiplication computed on the fly. `evolve!` also merges the closing half-step of one step with the opening half-step of the next. Both schemes agree to rounding (tested).

**Measurements from one evolution.** ⟨Z_i⟩ and ⟨Z_iZ_j⟩ are diagonal, so they are sums of |ψ_n|² weighted by bit patterns; the whole correlation profile C(x) needs one pass per distance x, using Σ_i Z_iZ_{i+x} = L − 2·popcount(n ⊻ rot_x(n)). General one- and two-qubit operators use `expect_1q`/`expect_2q`. The entanglement entropy comes from the eigenvalues of the reduced density matrix ΨΨ† (a matrix product on the device, then a small Hermitian eigenproblem in Float64).

**Exact references.** `evolve_exact` computes e^{−iHt}ψ with a Chebyshev expansion that only needs products Hψ (applied without storing H), so it has no Trotter error and runs on the GPU too. `QuenchSpectrum` diagonalises H in the momentum-zero sector (one basis state per necklace of bit strings, about 2^L/L states), which gives the exact M(t) and the meson masses for the translation-invariant quenches used here.

**Shots.** `sample_bitstrings` draws bit strings from |ψ_n|² by a binary search in the cumulative distribution (one GPU thread per shot) with seeded host random numbers; `readout_errors!` misreads each 1 as 0 with probability p_err.

## Using the package from Julia

```julia
using QuantumEmulator
using CUDA                                      # optional: enables the GPU

L = 16
device = select_device(:auto; L, batch=3)
ψ  = all_up(L; batch=3, device)                 # |00…0⟩, three copies (Float32 on the GPU)
ch = IsingChain(L; J=1.0, hx=0.2, hz=[0.15, 0.3, 0.45])
st = TrotterStepper(ch, 0.1, ψ)                 # Δt = 0.1
ws = ObservableWorkspace(ψ)
for step in 1:250
    evolve!(ψ, st, 1)
    M = magnetisation(ψ; ws)                    # L × 3 matrix of ⟨Z_i⟩
    C = correlation_profile(ψ; ws, M)           # C(x) for x = 0 … L-1
end
S = entanglement_entropy(ψ)                     # half-chain entropies
shots = sample_bitstrings(ψ, 1000)              # 1000 measured bit strings per state
```

| File | Contents |
|---|---|
| `src/state.jl` | conventions, basis and product states, norms, fidelity |
| `src/gates.jl` | `apply_1q!`, `apply_2q!`, the standard gates (Pauli, H, CNOT, R_x, R_y, R_z, R_zz) |
| `src/ising.jl` | `IsingChain`, `TrotterStepper`, `trotter_step!`, `evolve!`, matrix-free `apply_hamiltonian!`, `evolve_exact` |
| `src/observables.jl` | `magnetisation`, `zz_expectation`, `correlation_profile`, `expect_1q`, `expect_2q`, `entanglement_entropy` |
| `src/sampling.jl` | `sample_bitstrings`, `readout_errors!`, `sample_magnetisation` |
| `src/spectrum.jl` | momentum-zero exact diagonalisation: `QuenchSpectrum`, `exact_magnetisation`, `meson_masses`, `spectral_lines` |
| `src/analysis.jl` | `power_spectrum` (Hann window, any frequency grid), `find_peaks` |
| `src/device.jl`, `ext/` | CPU/GPU selection; the CUDA extension loads only when CUDA.jl is loaded |
| `src/plot_style.jl` | the shared figure style (the same colourblind-safe palette as traffic_forecast) |
| `tools/nopermissions_chmod.jl` | the Windows chmod fix (loaded by `setup.sh` and `run.sh` on Windows) |
| `tools/check_gpu_kernels.jl` | compiles every GPU kernel for sm_61 without a GPU and validates it (instructions inside) |

**`--device auto`** uses the GPU only when CUDA.jl loads, a GPU works, and the register has at least 2¹⁶ amplitudes (for example L = 16 with one state). Smaller states are faster on the CPU. `bash run.sh benchmark` shows where the crossover is on your machine.

## Tests

`bash run.sh test` (or `Pkg.test()`) runs 206 checks, plus 16 more when a GPU works:

- **Gates** against dense `kron` matrices for random unitaries on every qubit and every ordered pair of qubits; one gate per column; the CNOT truth table; a Bell state; unitarity.
- **Hamiltonian and evolution:** the matrix-free H against the dense H (periodic and open chains); the Chebyshev evolution against the dense matrix exponential (t up to 25); one Trotter step against the product of exponentials; fused against gate-by-gate circuits; merged half-steps; **error ∝ Δt²**; Float32 against Float64, and no norm drift in Float32.
- **Observables** against dense operators: ⟨Z_i⟩, ⟨Z_iZ_j⟩, C(x) on rings and open chains, general one- and two-qubit operators; the entanglement entropy of product states (0), of L/2 Bell pairs across the cut (exactly (L/2) ln 2, which the old loop got wrong) and of random states against an SVD.
- **Sampling:** shot histograms follow the Born rule; sample means fall within their error bars; reproducibility with a seed; the readout-error bias equals p_err(1 − M).
- **Exact spectrum:** the momentum-zero sector covers every bit string once and its energies are part of the full spectrum; the exact M(t) matches time evolution for both initial states; the power spectrum finds known frequencies.
- **On a GPU:** gates, both Trotter schemes, the Chebyshev reference, all observables and the shots agree with the CPU (against Float32 and Float64 CPU runs where rounding matters).

## Timings

`bash run.sh benchmark` prints this table (batch of 6 states; times in ms, median). The CPU runs Float64 and the GPU Float32.

Hardware: CPU Intel(R) Core(TM) i5-8300H CPU @ 2.30GHz (8 Julia threads), GPU NVIDIA GeForce GTX 1050, Julia 1.10.14

| L | task | CPU (ms) | GPU (ms) | GPU speed-up |
|--:|:--|--:|--:|--:|
| 10 | Trotter step | 0.746 | 0.379 | 2.0× |
| 10 | M and C(x) | 0.315 | 2.24 | 0.1× |
| 10 | entropy | 2.16 | 3.69 | 0.6× |
| 14 | Trotter step | 3.99 | 1.23 | 3.2× |
| 14 | M and C(x) | 5.27 | 3.09 | 1.7× |
| 14 | entropy | 15.5 | 11.9 | 1.3× |
| 18 | Trotter step | 106 | 11.9 | 8.9× |
| 18 | M and C(x) | 93.6 | 20.6 | 4.6× |
| 18 | entropy | 691 | 619 | 1.1× |
| 20 | Trotter step | 512 | 51 | 10.1× |
| 20 | M and C(x) | 433 | 74.5 | 5.8× |
| 20 | entropy | 2.49e+03 | 2.66e+03 | 0.9× |
| 22 | Trotter step | 2.25e+03 | 221 | 10.2× |
| 22 | M and C(x) | 1.94e+03 | 308 | 6.3× |
| 22 | entropy | 1.84e+04 | 1.45e+04 | 1.3× |

The GPU is about 10 times faster for Trotter steps and about 6 times faster for M and C(x) from L = 20 on. The entropy gains little, because its eigenproblem is solved on the CPU.

On a 4-core cloud machine (Intel Xeon, 2.1 GHz, no GPU) `quench_dynamics.jl` (L = 16, 250 samples of everything) takes about 30 s, `meson_spectrum.jl` about 30 s of evolution plus 30 s of exact diagonalisation, and every other script a few seconds. The entanglement entropy is the most expensive measurement at large L (a 2^(L/2) × 2^(L/2) eigenproblem per state).

---

## What changed compared with the notebook

**Bugs fixed** (each has a test that would have caught it):

| Notebook | Bug | Effect | Fix |
|---|---|---|---|
| Task 5 | `for m in length(Λ)` loops over one number, the *last* Schmidt value | entanglement entropies of 10⁻⁵ to 10⁻⁸ instead of 0.01 to 1.5 | sum over all Schmidt values; tested with Bell pairs |
| Task 6 | the FFT was plotted against `t/250` instead of the angular frequency ω = 2πk/t_max; meson masses were drawn by hand | the peaks and the "mass" lines sat at meaningless frequencies | direct power spectrum on an ω grid, compared with exact masses from diagonalisation |
| Tasks 3–7 | initial state |11…1⟩ (all spins down), called the "ground state" | with h_z > 0 the state points *against* the field: a false-vacuum quench, not the meson quench of Kormos et al. | default |00…0⟩, the true ground state at h_x = 0; `--initial down` keeps the old choice |
| all | the Hamiltonian rebuilt from `kron` products at every Trotter step, and ⟨Z_i⟩, ⟨Z_iZ_j⟩ built as 2^L × 2^L `kron` matrices | O(4^L) work and memory per measurement | gates and measurements act on the state directly, O(2^L) |
| Tasks 3–4 | C(x,t) re-ran the whole time evolution once for every x | L − 1 times the work | all of C(x,t) from one evolution |
| Task 2 | the overlap scan re-ran n steps for every n = 1…250 (O(n²) steps) and picked the smallest Δt tried | no real accuracy criterion | one run per Δt against the exact evolution; the error ∝ Δt² is checked |
| Task 7 | 2^L sparse basis vectors and 2^L dot products per probability; the samples came from the exact evolution, not the Trotter circuit | slow, and not what a circuit would measure | binary-search sampling from the Trotter state, with error bars |
| Task 1 | the timings included compilation and building the Hamiltonian | misleading scaling | warm-up run, median of repetitions |
| (unused) | `two_qubit_gate` read `row_index[i]` where it should read `row_index[k]` | wrong indices for gates not on the first qubits | replaced by `apply_2q!`, tested on every qubit pair |
| Task 3 text | h_x called the longitudinal field | wrong physics description | h_z is longitudinal, h_x transverse |

**Results that differ from the notebook** (for the project page):

| Notebook | New | Cause |
|---|---|---|
| entanglement entropy ≤ 10⁻⁵ (h_z = 0) and ≤ 10⁻⁸ (h_x = 0.2) | S(t = 25) ≈ 0.32, 0.86, 1.50 for h_x = 0.25, 0.5, 0.75 at h_z = 0; below 0.06 for h_x = 0.2, h_z = 0.15–0.45 (L = 16) | loop bug; the confined case still has far less entanglement than the free one, as in Kormos et al. |
| meson lines at ω ≈ 0.94–0.99 and differences at 0.015–0.065 | masses 3.986, 4.513, 4.904, 5.229 (h_z = 0.15), 4.418, 5.205 (h_z = 0.30), 4.782, 5.823 (h_z = 0.45), each matched by a spectral peak within 2×10⁻⁴ (L = 16, h_x = 0.2) | frequency axis and initial state |
| L = 10 chosen from the timing plot | L = 16 by default; on the GPU up to L ≈ 24 | faster code |
| Task 7: 2^L samples per time point | about 10⁴ shots per time point resolve the oscillations of M(t) (±0.005) to 10%; readout errors bias M by exactly p_err(1 − M) and are harmless below p_err ≈ 0.03–0.05 or after correction | new analysis |

---

## Moving this into the MLab repository

1. Copy this folder to `MLab/quantum_emulator/`.
2. Run `bash setup.sh`, then `bash run.sh test`, then `bash run.sh benchmark`, and paste the benchmark table into **Timings** above.
3. Optionally `bash run.sh figures --device gpu` and compare with `figures/`.
4. Once the results look right, move `QuantumEmulator.ipynb` into `MLab/quantum_emulator/legacy/` (as for traffic_forecast).
5. Commit everything except `.env.sh` and `tools/irenv/`. That includes `Project.toml`, both `Manifest.toml` files, both `LocalPreferences.toml` files, and `figures/` and `data/` if you want the outputs versioned.
