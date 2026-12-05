# Exact results that the DMRG numbers are checked against.
#
# 1. The transverse-field Ising chain with open ends is a free-fermion model.
#    After a Jordan–Wigner transformation the Hamiltonian is quadratic in 2L
#    Majorana operators, so the whole spectrum, the gap and the entanglement
#    entropy of every cut follow from one 2L × 2L matrix. This works for any L
#    (L = 80 takes milliseconds), so DMRG is tested at the sizes we use.
# 2. Exact diagonalisation (a dense matrix) of both chains for small L.
# 3. The AKLT state, written down as an MPS with bond dimension 2.

using LinearAlgebra

# ---------------------------------------------------------------------------
# Free fermions

"""
    tfim_majorana_matrix(L, g) -> A

Real antisymmetric 2L × 2L matrix with H = (i/4) Σ_ab A_ab γ_a γ_b for

    H = -Σ_i S^z_i S^z_{i+1} - g Σ_i S^x_i     (S = σ/2, open ends).

With S = σ/2 this is -J Σ σᶻσᶻ - h Σ σˣ with J = 1/4 and h = g/2, so the
critical point h = J sits at g = 1/2. The Majoranas form a chain with
alternating couplings 2h (inside a site) and 2J (between neighbours).
"""
function tfim_majorana_matrix(L::Integer, g::Real)
    J, h = 1 / 4, g / 2
    A = zeros(Float64, 2L, 2L)
    for j in 1:L
        A[2j-1, 2j] = 2h            # field term, Majoranas 2j-1 and 2j of site j
        A[2j, 2j-1] = -2h
        if j < L
            A[2j, 2j+1] = 2J        # bond term, between site j and site j+1
            A[2j+1, 2j] = -2J
        end
    end
    return A
end

"""
    tfim_free_fermion(L, g) -> (; energy, modes, gap)

Exact ground-state energy, the L single-particle energies ε_k ≥ 0 (sorted)
and the gap ΔE = min ε_k to the first excited state, from H = Σ_k ε_k (n_k - 1/2).
"""
function tfim_free_fermion(L::Integer, g::Real)
    λ = eigvals(Hermitian(im .* tfim_majorana_matrix(L, g)))   # ±ε_k
    ε = sort(abs.(λ))[1:2:end]    # each ε_k appears as +ε_k and -ε_k (also when ε_k = 0)
    return (; energy=-sum(ε) / 2, modes=ε, gap=ε[1])
end

"""
    tfim_entropy_profile(L, g) -> Vector (length L-1)

Exact von Neumann entanglement entropy (natural log) of the TFIM ground state
for every cut, between site l and l+1, l = 1 … L-1.

The ground state is Gaussian, so its reduced state on the first l sites is
fixed by the Majorana correlations Γ_ab = i⟨[γ_a, γ_b]⟩/2 restricted to the
first 2l Majoranas. The eigenvalues ±ν_k of iΓ_A give
S = Σ_k h((1+ν_k)/2), with h(p) = -p ln p - (1-p) ln(1-p).
"""
function tfim_entropy_profile(L::Integer, g::Real)
    F = eigen(Hermitian(im .* tfim_majorana_matrix(L, g)))
    # ground state: every mode with positive energy empty → Γ = -i·sign(iA)
    Γ = real.(-im .* (F.vectors * Diagonal(sign.(F.values)) * F.vectors'))
    S = zeros(L - 1)
    for l in 1:L-1
        ν = eigvals(Hermitian(im .* Γ[1:2l, 1:2l]))
        S[l] = sum(binary_entropy((1 + x) / 2) for x in ν if x > 0; init=0.0)
    end
    return S
end

binary_entropy(p) = (p <= 0 || p >= 1) ? 0.0 : -p * log(p) - (1 - p) * log(1 - p)

# ---------------------------------------------------------------------------
# Exact diagonalisation of small chains

const _Sx_half = [0 1; 1 0] / 2
const _Sz_half = [1 0; 0 -1] / 2
const _Sp_one = sqrt(2) * [0 1 0; 0 0 1; 0 0 0]    # S⁺ for spin 1, basis (+1, 0, -1)
const _Sz_one = Diagonal([1.0, 0, -1])

# The operator `op` on site i of an L-site chain of local dimension d.
function site_op(op::AbstractMatrix, i::Integer, L::Integer)
    d = size(op, 1)
    return kron(Matrix(1.0I, d^(L - i), d^(L - i)), op, Matrix(1.0I, d^(i - 1), d^(i - 1)))
end

"""
    tfim_dense(L, g) -> Matrix

Dense TFIM Hamiltonian (same convention as `tfim_free_fermion`), for L ≲ 12.
"""
function tfim_dense(L::Integer, g::Real)
    H = zeros(2^L, 2^L)
    for i in 1:L-1
        H .-= site_op(_Sz_half, i, L) * site_op(_Sz_half, i + 1, L)
    end
    for i in 1:L
        H .-= g .* site_op(_Sx_half, i, L)
    end
    return H
end

"""
    blbq_dense(L, θ) -> Matrix

Dense bilinear-biquadratic spin-1 Hamiltonian

    H = Σ_i [cos θ (S_i·S_{i+1}) + sin θ (S_i·S_{i+1})²]   (open ends), for L ≲ 8.
"""
function blbq_dense(L::Integer, θ::Real)
    Sp, Sz = Matrix(_Sp_one), Matrix(_Sz_one)
    Sm = copy(Sp')
    H = zeros(3^L, 3^L)
    for i in 1:L-1
        SS = 0.5 * (site_op(Sp, i, L) * site_op(Sm, i + 1, L) + site_op(Sm, i, L) * site_op(Sp, i + 1, L)) +
             site_op(Sz, i, L) * site_op(Sz, i + 1, L)
        H .+= cos(θ) .* SS .+ sin(θ) .* (SS * SS)
    end
    return H
end

"""
    aklt_energy(L, θ=atan(1/3)) -> Float64

Exact ground-state energy of the open AKLT chain, -(2/3)(L-1)·cos θ.
Each bond term S·S + (S·S)²/3 equals 2P₂ - 2/3, where P₂ projects the two
spins onto total spin 2, and the AKLT state has no spin-2 component on any bond.
"""
aklt_energy(L::Integer, θ::Real=atan(1 / 3)) = -(2 / 3) * (L - 1) * cos(θ)

"""
The exact string order of the AKLT state, -4/9, for |i - j| > 2.
"""
const AKLT_STRING_ORDER = -4 / 9
