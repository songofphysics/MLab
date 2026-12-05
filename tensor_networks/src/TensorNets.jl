"""
    TensorNets

Matrix product states for two quantum phase transitions in spin chains: the
transverse-field Ising chain and the bilinear-biquadratic spin-1 chain (with
the AKLT point), plus a warm-up that cuts a random state into an MPS.

Built on ITensors.jl / ITensorMPS.jl. DMRG runs on the CPU, or on an NVIDIA
GPU when CUDA.jl is loaded (see `select_device`). Exact free-fermion and
exact-diagonalisation results are included to check the DMRG numbers.
"""
module TensorNets

using ITensors, ITensorMPS

include("device.jl")
include("random_state.jl")
include("models.jl")
include("dmrg.jl")
include("observables.jl")
include("exact.jl")
include("analysis.jl")

# device
export gpu_available, gpu_name, select_device, with_eltype, on_device
# warm-up
export random_state, mps_decomposition, vn_entropy, page_entropy, marchenko_pastur_ranked
# models
export tfim_sites, tfim_mpo, tfim_product_state, TFIM_ORDER_OP
export blbq_sites, blbq_mpo, blbq_product_state, θ_AKLT, aklt_mps
# DMRG
export DMRGSettings, ground_state, energy_variance, scan
# observables
export schmidt_probabilities, entanglement_entropy, entanglement_profile, shannon
export magnetisation_mpo, moments, binder, string_correlator, bulk_pairs
# exact results
export tfim_free_fermion, tfim_entropy_profile, tfim_dense, blbq_dense, aklt_energy, AKLT_STRING_ORDER
# analysis
export linear_fit, crossing, collapse_cost, best_exponent, collapse_nu, collapse_z
export central_charge_sizes, chord_length, central_charge_profile

end
