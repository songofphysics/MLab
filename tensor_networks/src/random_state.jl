# Warm-up: cut a random state into a matrix product state by hand, with one
# SVD per site, and look at its entanglement.
#
# Written against plain arrays, so the same code runs on the CPU (Array) and
# on the GPU (CuArray, where `svd` calls cuSOLVER). No ITensors here: the point
# is to see the decomposition itself.

using LinearAlgebra
using Random

"""
    random_state(L; d=2, T=ComplexF64, rng) -> Vector

A random normalised state of L sites with local dimension d: independent
Gaussian amplitudes, which is the same as a state drawn uniformly
(Haar-random) from the unit sphere.
"""
function random_state(L::Integer; d::Integer=2, T::Type=ComplexF64, rng=Random.default_rng())
    c = randn(rng, T, d^L)
    return c ./ norm(c)
end

"""
    mps_decomposition(c, L; d=2) -> (; tensors, schmidt)

Cut the state vector `c` into an MPS with successive SVDs. The amplitude of
|s₁ … s_L⟩ sits at position 1 + Σ_i s_i d^(i-1) (s_i = 0 … d-1), so site 1
is the fastest index, which is Julia's column-major order. Each step is

    c = U₁ S₁ V₁†,   then reshape S₁V₁† and repeat on the rest of the chain.

`tensors[i]` has shape (χ_{i-1}, d, χ_i) and is left-orthogonal.
`schmidt[l]` are the singular values of the cut between sites l and l+1,
l = 1 … L-1 (they are the Schmidt coefficients, since everything to the left
is orthonormal). Works for any `AbstractArray`, including `CuArray`.
"""
function mps_decomposition(c::AbstractVector, L::Integer; d::Integer=2)
    length(c) == d^L || throw(DimensionMismatch("state has length $(length(c)), expected $d^$L"))
    tensors = Vector{typeof(reshape(c, 1, 1, :))}(undef, L)
    schmidt = Vector{Vector{real(eltype(c))}}(undef, L - 1)
    rest = reshape(c, 1, :)                 # (χ_{l-1}, d^(L-l+1))
    χ = 1
    for l in 1:L-1
        M = reshape(rest, χ * d, :)         # (χ_{l-1}·s_l) × (s_{l+1} … s_L)
        F = svd(M)
        χnew = length(F.S)
        tensors[l] = reshape(F.U, χ, d, χnew)
        schmidt[l] = Array(F.S)
        rest = Diagonal(F.S) * F.Vt         # S V† carries the norm to the right
        χ = χnew
    end
    tensors[L] = reshape(rest, χ, d, 1)
    return (; tensors, schmidt)
end

"""
    vn_entropy(s) -> Float64

Von Neumann entropy -Σ p ln p of Schmidt values `s`, with p = s².
Values below 1e-300 are skipped (0 ln 0 = 0).
"""
function vn_entropy(s::AbstractVector)
    S = 0.0
    for x in s
        p = Float64(x)^2
        p > 1e-300 && (S -= p * log(p))
    end
    return S
end

"""
    page_entropy(m, n) -> Float64

Page's formula for the average entanglement entropy of a random pure state
of a system split into parts of dimensions m ≤ n,

    ⟨S⟩ = Σ_{k=n+1}^{mn} 1/k - (m - 1)/(2n),

which is close to ln m - m/(2n). (D. N. Page, PRL 71, 1291 (1993).)
"""
function page_entropy(m::Integer, n::Integer)
    m > n && return page_entropy(n, m)
    return sum(1 / k for k in n+1:m*n) - (m - 1) / (2n)
end

"""
    marchenko_pastur_ranked(m, n; points=200) -> (x, s)

Expected ranked Schmidt values of a random state with parts m ≤ n.
For large m, n the eigenvalues λ = m·s² follow the Marchenko–Pastur law with
ratio q = m/n. The a-th largest Schmidt value sits where the fraction of
eigenvalues above it is x = a/m. Returns x ∈ (0, 1] and s(x).
"""
function marchenko_pastur_ranked(m::Integer, n::Integer; points::Integer=200)
    m > n && return marchenko_pastur_ranked(n, m; points)
    q = m / n
    λm, λp = (1 - sqrt(q))^2, (1 + sqrt(q))^2
    ρ(λ) = sqrt(max((λp - λ) * (λ - λm), 0.0)) / (2π * q * λ)
    # cumulative distribution from the top, by a fine midpoint rule (the
    # midpoints avoid the 1/√λ edge at λ = 0 when m = n)
    edges = range(λp, λm; length=20_001)
    mids = (edges[1:end-1] .+ edges[2:end]) ./ 2
    above = cumsum(ρ.(mids) .* step(edges) .* -1)
    above ./= above[end]
    grid = edges[2:end]
    x = collect(range(1 / points, 1; length=points))
    λ = [grid[clamp(searchsortedfirst(above, xi), 1, length(grid))] for xi in x]
    return x, sqrt.(λ ./ m)
end
