# Expectation values and entanglement, computed from the state vector directly.
#
# Z_i and Z_i Z_j are diagonal in the computational basis, so
#
#     ⟨ψ| f(Z) |ψ⟩ = Σ_n |ψ_n|² f(n)
#
# for the function f(n) that gives the eigenvalue of the operator on |n⟩. No
# operator matrix is built: one kernel writes |ψ_n|² f(n) into a buffer and a
# column sum (`sum!`) reduces it. For a whole correlation profile C(x) we use
#
#     Σ_i Z_i Z_{i+x} |n⟩ = (L - 2 · popcount(n ⊻ rot_x(n))) |n⟩,
#
# where rot_x shifts the bits of n cyclically by x: one pass per distance x,
# instead of one per pair (i, j). The old notebook built a 2^L × 2^L `kron`
# matrix for every single ⟨Z_i⟩ and ⟨Z_i Z_j⟩, and re-ran the whole time
# evolution for every distance x.

"""
    ObservableWorkspace(ψ)

Preallocated buffers for measuring a register like `ψ` (same size, element
type and device), so that measuring inside a time loop allocates nothing large.
"""
struct ObservableWorkspace{W<:AbstractMatrix,S<:AbstractMatrix,P<:AbstractMatrix}
    w::W       # (2^L, B) real: |ψ_n|² f(n)
    s::S       # (1, B) real: column sums
    φ::P       # (2^L, B) complex: O|ψ⟩ for general operators
end

function ObservableWorkspace(ψ::AbstractMatrix)
    T = real(eltype(ψ))
    w = similar(ψ, T, size(ψ))
    return ObservableWorkspace(w, similar(ψ, T, (1, size(ψ, 2))), similar(ψ))
end

# Which diagonal quantity the kernel weighs |ψ_n|² with.
const _OBS_Z = 1        # Z_i                      (a = i - 1)
const _OBS_ZZ = 2       # Z_i Z_j                  (a = i - 1, b = j - 1)
const _OBS_ZZ_RING = 3  # Σ_i Z_i Z_{i+x}, periodic (a = x)
const _OBS_ZZ_OPEN = 4  # Σ_{i ≤ L-x} Z_i Z_{i+x}   (a = x)

@inline _zbit(n, q) = 1 - 2 * ((n >> q) & 1)            # eigenvalue of Z on qubit q+1

@inline function _diag_value(n, kind, a, b, L)
    if kind == _OBS_Z
        return _zbit(n, a)
    elseif kind == _OBS_ZZ
        return _zbit(n, a) * _zbit(n, b)
    elseif kind == _OBS_ZZ_RING
        mask = (1 << L) - 1
        rot = ((n >> a) | (n << (L - a))) & mask         # bit i+x ↦ bit i
        return L - 2 * count_ones(n ⊻ rot)
    else
        m = (n ⊻ (n >> a)) & ((1 << (L - a)) - 1)       # pairs (i, i+x) with i+x ≤ L
        return (L - a) - 2 * count_ones(m)
    end
end

@kernel function _weigh_kernel!(w, @Const(ψ), kind, a, b, L)
    k, c = @index(Global, NTuple)
    @inbounds w[k, c] = abs2(ψ[k, c]) * _diag_value(k - 1, kind, a, b, L)
end

function _diag_expect!(ws::ObservableWorkspace, ψ::AbstractMatrix, kind, a, b)
    _weigh_kernel!(get_backend(ψ))(ws.w, ψ, kind, a, b, nqubits(ψ); ndrange=size(ψ))
    sum!(ws.s, ws.w)
    return vec(to_host(ws.s))
end

"""
    magnetisation(ψ; ws=ObservableWorkspace(ψ)) -> Matrix (L, B)

M^{(i)} = ⟨ψ|Z_i|ψ⟩ for every qubit i (rows) and every column of the register.
"""
function magnetisation(ψ::AbstractMatrix; ws::ObservableWorkspace=ObservableWorkspace(ψ))
    L = nqubits(ψ)
    M = Matrix{Float64}(undef, L, size(ψ, 2))
    for i in 1:L
        M[i, :] .= _diag_expect!(ws, ψ, _OBS_Z, i - 1, 0)
    end
    return M
end

"""
    zz_expectation(ψ, i, j; ws) -> Vector (B)

⟨ψ|Z_i Z_j|ψ⟩ for every column.
"""
zz_expectation(ψ::AbstractMatrix, i::Integer, j::Integer; ws::ObservableWorkspace=ObservableWorkspace(ψ)) =
    _diag_expect!(ws, ψ, _OBS_ZZ, i - 1, j - 1)

"""
    correlation_profile(ψ; periodic=true, M=magnetisation(ψ), ws) -> Matrix (L, B)

The connected correlation averaged over the chain (manual Task 3b),

    C(x) = (1/L) Σ_i [⟨Z_i Z_{i+x}⟩ - M^{(i)} M^{(i+x)}],   x = 0, 1, …, L-1,

returned with row x+1 holding distance x. With `periodic=true`, i+x wraps
around the ring (and C(x) = C(L-x)); with `periodic=false` the sum runs over
the L-x pairs inside the chain and is divided by L-x.
"""
function correlation_profile(ψ::AbstractMatrix; periodic::Bool=true, ws::ObservableWorkspace=ObservableWorkspace(ψ),
                             M::AbstractMatrix=magnetisation(ψ; ws))
    L = nqubits(ψ)
    B = size(ψ, 2)
    C = zeros(L, B)
    for x in 0:(L - 1)
        if periodic
            x > L ÷ 2 && (C[x + 1, :] .= C[L - x + 1, :]; continue)
            npairs = L
            zz = x == 0 ? fill(Float64(L), B) : _diag_expect!(ws, ψ, _OBS_ZZ_RING, x, 0)
            mm = [sum(M[i, c] * M[mod1(i + x, L), c] for i in 1:L) for c in 1:B]
        else
            npairs = L - x
            zz = x == 0 ? fill(Float64(L), B) : _diag_expect!(ws, ψ, _OBS_ZZ_OPEN, x, 0)
            mm = [sum(M[i, c] * M[i + x, c] for i in 1:(L - x)) for c in 1:B]
        end
        C[x + 1, :] .= (zz .- mm) ./ npairs
    end
    return C
end

"""
    expect_1q(ψ, O, q; ws) -> Vector{ComplexF64} (B)

⟨ψ|O_q|ψ⟩ for an arbitrary single-qubit operator `O` (manual building block 4),
by applying `O` to a copy of the state: Φ = O_q Ψ, then Φ·Ψ (Eq. (20)). For a
Hermitian `O` the result is real up to rounding. Example: `expect_1q(ψ, PAULI_X, 3)`.
"""
function expect_1q(ψ::AbstractMatrix, O::AbstractArray, q::Integer; ws::ObservableWorkspace=ObservableWorkspace(ψ))
    copyto!(ws.φ, ψ)
    apply_1q!(ws.φ, O, q)
    return vec(to_host(sum(conj.(ψ) .* ws.φ; dims=1)))
end

"""
    expect_2q(ψ, O, i, j; ws) -> Vector{ComplexF64} (B)

⟨ψ|O_{ij}|ψ⟩ for an arbitrary two-qubit operator (4×4, ordered as in `apply_2q!`).
"""
function expect_2q(ψ::AbstractMatrix, O::AbstractArray, i::Integer, j::Integer; ws::ObservableWorkspace=ObservableWorkspace(ψ))
    copyto!(ws.φ, ψ)
    apply_2q!(ws.φ, O, i, j)
    return vec(to_host(sum(conj.(ψ) .* ws.φ; dims=1)))
end

"""
    entanglement_entropy(ψ; cut=nqubits(ψ) ÷ 2) -> Vector (B)

Von Neumann entanglement entropy S_A = -Σ_m Λ_m² ln Λ_m² (manual Eq. (48))
between qubits A = 1…cut and B = cut+1…L, for every column.

The Schmidt values come from the reduced density matrix ρ_A = Ψ Ψ†, where
Ψ is the column reshaped to a 2^cut × 2^(L-cut) matrix (qubits of A index the
rows in our bit order): its eigenvalues are Λ_m². The product is a matrix
multiplication on the device; the small Hermitian eigenproblem is solved on
the host in Float64.

The old notebook looped `for m in length(Λ)`, which visits only the last
Schmidt value, so its entropies were orders of magnitude too small.
"""
function entanglement_entropy(ψ::AbstractMatrix; cut::Integer=nqubits(ψ) ÷ 2)
    L = nqubits(ψ)
    0 <= cut <= L || throw(ArgumentError("cut must be in 0:$L, got $cut"))
    (cut == 0 || cut == L) && return zeros(size(ψ, 2))
    dA, dB = 2^cut, 2^(L - cut)
    small = dA <= dB             # use the smaller of ρ_A and ρ_B (same spectrum)
    S = zeros(size(ψ, 2))
    for c in 1:size(ψ, 2)
        Ψ = reshape(ψ[:, c], dA, dB)          # a copy: plain (Cu)Matrix, so * is a BLAS call
        ρ = small ? Ψ * Ψ' : transpose(Ψ) * conj(Ψ)
        λ = eigvals(Hermitian(ComplexF64.(to_host(ρ))))
        S[c] = -sum(p * log(p) for p in λ if p > 0; init=0.0)
    end
    return S
end
