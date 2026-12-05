# What we measure on an MPS: entanglement, the order parameter and its
# Binder cumulant, and the string order of the spin-1 chain.

using ITensors, ITensorMPS

"""
    schmidt_probabilities(ψ, l) -> Vector{Float64}

The squared Schmidt coefficients p_a = s_a² of the cut between sites l and
l+1 (sorted, largest first). Moves the orthogonality centre of ψ to site l,
so that everything left of the cut is orthonormal and one SVD of the tensor
at site l gives the Schmidt decomposition.
"""
function schmidt_probabilities(ψ::MPS, l::Integer)
    1 <= l < length(ψ) || throw(ArgumentError("cut l = $l must be between 1 and $(length(ψ) - 1)"))
    orthogonalize!(ψ, l)
    left = l == 1 ? (siteind(ψ, 1),) : (linkind(ψ, l - 1), siteind(ψ, l))
    F = svd(ψ[l], left...)
    p = Float64.(Array(F.spec.eigs))       # eigs = singular values squared
    return sort!(p ./ sum(p); rev=true)
end

"""
    entanglement_entropy(ψ, l) -> Float64

Von Neumann entropy S = -Σ p ln p of the cut between sites l and l+1.
"""
entanglement_entropy(ψ::MPS, l::Integer) = shannon(schmidt_probabilities(ψ, l))

shannon(p) = -sum(x * log(x) for x in p if x > 1e-300; init=0.0)

"""
    entanglement_profile(ψ) -> Vector{Float64}

Entropy of every cut l = 1 … L-1 (the cut after site l).
"""
entanglement_profile(ψ::MPS) = [entanglement_entropy(ψ, l) for l in 1:length(ψ)-1]

"""
    magnetisation_mpo(sites, op) -> MPO

The squared order parameter M² with M = (1/L) Σ_i op_i, written out as
(1/L²) Σ_ij op_i op_j. Its MPO has bond dimension 3, and it commutes with the
symmetry even when `op` itself does not, so it works with quantum numbers.
"""
function magnetisation_mpo(sites, op::AbstractString)
    L = length(sites)
    os = OpSum()
    for i in 1:L, j in 1:L
        if i == j
            os += 1 / L^2, op * " * " * op, i
        else
            os += 1 / L^2, op, i, op, j
        end
    end
    return MPO(os, sites)
end

"""
    moments(ψ, M2) -> (; M2, M4)

⟨M²⟩ = ⟨ψ|M²|ψ⟩ and ⟨M⁴⟩ = ⟨M²ψ|M²ψ⟩, both by exact contraction (no
truncated MPO products).
"""
function moments(ψ::MPS, M2::MPO)
    m2 = real(inner(ψ', M2, ψ))
    m4 = real(inner(M2, ψ, M2, ψ))
    return (; M2=m2, M4=m4)
end

"""
    binder(M2, M4) -> U = 1 - ⟨M⁴⟩ / (3⟨M²⟩²)

Binder cumulant: 2/3 deep in the ordered phase, 0 for a Gaussian
(disordered) order parameter.
"""
binder(M2::Real, M4::Real) = 1 - M4 / (3 * M2^2)

"""
    string_correlator(ψ, i, j) -> Float64

The string order ⟨S^z_i exp(iπ Σ_{i<k<j} S^z_k) S^z_j⟩ of a spin-1 MPS,
from the product operator built site by site (bond dimension 1).
"""
function string_correlator(ψ::MPS, i::Integer, j::Integer)
    i < j || throw(ArgumentError("need i < j"))
    s = siteinds(ψ)
    ops = [k == i || k == j ? "Sz" : (i < k < j ? "ExpiPiSz" : "Id") for k in eachindex(s)]
    O = MPO(s, ops)
    return real(inner(ψ', O, ψ))
end

"""
    bulk_pairs(L, distances) -> Vector{Tuple{Int,Int}}

Site pairs (i, j) with j - i = r for each r in `distances`, placed
symmetrically about the middle of the chain, so both ends of the string
stay away from the edges (where the AKLT state has free spin-1/2's).
"""
bulk_pairs(L::Integer, distances) = [(i = (L - r) ÷ 2 + 1; (i, i + r)) for r in distances]
