# The two spin chains, as ITensor site indices and matrix product operators.

using ITensors, ITensorMPS

# ---------------------------------------------------------------------------
# Transverse-field Ising chain
#
#     H = -Σ_i S^z_i S^z_{i+1} - g Σ_i S^x_i            (spin 1/2, open ends)
#
# Spin flips (σˣ on every site) commute with H, so every eigenstate is even or
# odd under them. To let ITensors use this symmetry, which keeps the tensors
# block-diagonal and lets us pick the even or the odd sector, we turn the spin
# axes by 90° (x → z, z → x) before building the MPO:
#
#     H = -Σ_i S^x_i S^x_{i+1} - g Σ_i S^z_i
#
# This is the same Hamiltonian written in another basis, so energies, gaps and
# entropies are unchanged. In this basis the order parameter is M = Σ S^x / L
# and the symmetry is the parity of the number of down spins.

"""
    tfim_sites(L; conserve_qns=true) -> Vector{Index}

Spin-1/2 sites for the TFIM. With `conserve_qns` the spin-flip parity is a
conserved quantum number (in the rotated basis described above).
"""
tfim_sites(L::Integer; conserve_qns::Bool=true) = siteinds("S=1/2", L; conserve_szparity=conserve_qns)

"""
    tfim_mpo(sites, g) -> MPO

The TFIM Hamiltonian in the rotated basis (field along z, coupling along x).
"""
function tfim_mpo(sites, g::Real)
    L = length(sites)
    os = OpSum()
    for i in 1:L-1
        os -= 1.0, "Sx", i, "Sx", i + 1
    end
    for i in 1:L
        os -= g, "Sz", i
    end
    return MPO(os, sites)
end

"""
    tfim_product_state(sites, parity=:even) -> MPS

A product state in the chosen symmetry sector, to start DMRG from: all spins
up (even), or all up except the first (odd).
"""
function tfim_product_state(sites, parity::Symbol=:even)
    states = fill("Up", length(sites))
    parity === :odd && (states[1] = "Dn")
    parity in (:even, :odd) || throw(ArgumentError("parity must be :even or :odd"))
    return MPS(sites, states)
end

"""
Name of the order-parameter operator in the rotated basis (`"Sx"`).
"""
const TFIM_ORDER_OP = "Sx"

# ---------------------------------------------------------------------------
# Bilinear-biquadratic spin-1 chain
#
#     H = Σ_i [cos θ (S_i·S_{i+1}) + sin θ (S_i·S_{i+1})²]
#     S_i·S_j = (S⁺_i S⁻_j + S⁻_i S⁺_j)/2 + S^z_i S^z_j
#
# H conserves the total S^z, which ITensors uses as a quantum number.

"""
    blbq_sites(L; conserve_qns=true) -> Vector{Index}

Spin-1 sites, with the total S^z conserved when `conserve_qns`.
"""
blbq_sites(L::Integer; conserve_qns::Bool=true) = siteinds("S=1", L; conserve_sz=conserve_qns)

# S·S as a sum of products A_i B_j with coefficients
const _SS_TERMS = (("S+", "S-", 0.5), ("S-", "S+", 0.5), ("Sz", "Sz", 1.0))

"""
    blbq_mpo(sites, θ) -> MPO

The bilinear-biquadratic Hamiltonian. The square (S·S)² is expanded as
Σ c c' (A A')_i (B B')_{i+1} over the three terms of S·S, which gives nine
products of two operators on each site.
"""
function blbq_mpo(sites, θ::Real)
    L = length(sites)
    os = OpSum()
    for i in 1:L-1
        for (A, B, c) in _SS_TERMS
            os += cos(θ) * c, A, i, B, i + 1
            for (A2, B2, c2) in _SS_TERMS
                os += sin(θ) * c * c2, A, i, B, i + 1, A2, i, B2, i + 1
            end
        end
    end
    return MPO(os, sites)
end

"""
    blbq_product_state(sites; Sz=0) -> MPS

Néel-like product state (+1, -1, +1, …), total S^z = 0 for even L. With
`Sz = 1` the last -1 is replaced by 0, which puts DMRG in the S^z = 1 sector
(the edge-spin sector of the AKLT chain).
"""
function blbq_product_state(sites; Sz::Integer=0)
    states = [isodd(i) ? "Up" : "Dn" for i in eachindex(sites)]
    Sz in (0, 1) || throw(ArgumentError("Sz must be 0 or 1"))
    Sz == 1 && (states[findlast(==("Dn"), states)] = "Z0")
    return MPS(sites, states)
end

"""
The AKLT point, tan θ = 1/3.
"""
const θ_AKLT = atan(1 / 3)

# exp(iπ S^z) for spin 1 in the basis (+1, 0, -1): the string of the string order
ITensors.op(::OpName"ExpiPiSz", ::SiteType"S=1") = [-1.0 0 0; 0 1 0; 0 0 -1]

"""
    aklt_mps(sites; left=1, right=1) -> MPS

The exact AKLT ground state with bond dimension 2 (sites without quantum
numbers). Each spin 1 is two spin-1/2's projected onto the triplet, and
neighbouring spin-1/2's form singlets, which gives the matrices

    A^s = P^s Σ,   Σ = [0 1/√2; -1/√2 0],
    P^+ = [1 0; 0 0],  P^0 = [0 1/√2; 1/√2 0],  P^- = [0 0; 0 1].

The free spin-1/2 at each end is fixed by `left`, `right` ∈ (1, 2), which
picks one of the four degenerate ground states of the open chain.
"""
function aklt_mps(sites; left::Integer=1, right::Integer=1)
    L = length(sites)
    Σ = [0 1/sqrt(2); -1/sqrt(2) 0]
    P = (Float64[1 0; 0 0], [0 1/sqrt(2); 1/sqrt(2) 0], Float64[0 0; 0 1])    # s = +1, 0, -1
    links = [Index(2, "Link,l=$i") for i in 1:L-1]
    ψ = MPS(L)
    for i in 1:L
        s = sites[i]
        if i == 1
            T = ITensor(s, links[1])
            for k in 1:3, b in 1:2
                T[s=>k, links[1]=>b] = (P[k]*Σ)[left, b]
            end
        elseif i == L
            T = ITensor(links[L-1], s)
            for k in 1:3, a in 1:2
                T[links[L-1]=>a, s=>k] = P[k][a, right]
            end
        else
            T = ITensor(links[i-1], s, links[i])
            for k in 1:3, a in 1:2, b in 1:2
                T[links[i-1]=>a, s=>k, links[i]=>b] = (P[k]*Σ)[a, b]
            end
        end
        ψ[i] = T
    end
    return normalize!(ψ)
end
