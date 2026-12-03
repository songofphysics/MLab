"""
    QuantumEmulator

A full-state quantum circuit emulator, used to simulate the dynamics of the
quantum Ising chain with a second-order Suzuki–Trotter circuit (MLab
Computational Physics, "Quantum Circuits"). Gates act in place on batches of
state vectors, on CPU threads or on an NVIDIA GPU (load CUDA.jl to enable it).
"""
module QuantumEmulator

using KernelAbstractions
using LinearAlgebra
using Random
using Statistics: mean, std
using SpecialFunctions: besselj

include("device.jl")
include("state.jl")
include("gates.jl")
include("ising.jl")
include("observables.jl")
include("sampling.jl")
include("spectrum.jl")
include("analysis.jl")

export gpu_available, gpu_name, select_device, default_real, on_device, to_host
export nqubits, nbatch, basis_state, product_state, all_up, all_down, norms, fidelity
export apply_1q!, apply_2q!, PAULI_I, PAULI_X, PAULI_Y, PAULI_Z, HADAMARD, CNOT, rx, ry, rz, rzz, stack_gates
export IsingChain, TrotterStepper, trotter_step!, evolve!, apply_hamiltonian!, evolve_exact, spectral_radius_bound
export ObservableWorkspace, magnetisation, zz_expectation, correlation_profile, expect_1q, expect_2q, entanglement_entropy
export sample_bitstrings, readout_errors!, sample_magnetisation
export MomentumZeroSector, sector_hamiltonian, QuenchSpectrum, exact_magnetisation, spectral_lines, meson_masses
export power_spectrum, find_peaks

end
