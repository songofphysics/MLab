# One- and two-qubit gates, applied in place without building 2^L × 2^L matrices.
#
# A single-qubit gate U on qubit q mixes only the pairs of amplitudes whose
# indices differ in bit (q-1):
#
#     Ψ'[n0] = U[1,1] Ψ[n0] + U[1,2] Ψ[n1]
#     Ψ'[n1] = U[2,1] Ψ[n0] + U[2,2] Ψ[n1]      with n1 = n0 + 2^(q-1)
#
# There are 2^(L-1) such pairs and they are independent, so one GPU thread
# handles one pair (times one column of the batch). The cost is O(2^L), against
# O(4^L) for a sparse 2^L × 2^L matrix built with `kron` and O(8^L) for a dense
# matrix exponential. A two-qubit gate works the same way on groups of four.
#
# Gate matrices are passed as arrays of size (2, 2, G) or (4, 4, G) with either
# G = 1 (the same gate on every column) or G = B (one gate per column, e.g. a
# rotation angle that depends on the field h_x of that column).

# Insert a zero bit at position `p` (0-based) into the integer m.
@inline insert_zero(m, p) = ((m >> p) << (p + 1)) | (m & ((one(m) << p) - one(m)))

@kernel function _apply_1q_kernel!(ψ, @Const(U), q0)
    k, c = @index(Global, NTuple)
    g = size(U, 3) == 1 ? 1 : c
    n0 = insert_zero(k - 1, q0)
    n1 = n0 | (1 << q0)
    @inbounds begin
        a0 = ψ[n0 + 1, c]
        a1 = ψ[n1 + 1, c]
        ψ[n0 + 1, c] = U[1, 1, g] * a0 + U[1, 2, g] * a1
        ψ[n1 + 1, c] = U[2, 1, g] * a0 + U[2, 2, g] * a1
    end
end

# Local basis of a two-qubit gate on qubits (i, j): |b_i b_j⟩ ↦ index 2 b_i + b_j + 1,
# i.e. the order |00⟩, |01⟩, |10⟩, |11⟩ of the manual's Eq. (38).
@kernel function _apply_2q_kernel!(ψ, @Const(U), i0, j0)
    k, c = @index(Global, NTuple)
    g = size(U, 3) == 1 ? 1 : c
    lo, hi = min(i0, j0), max(i0, j0)
    n00 = insert_zero(insert_zero(k - 1, lo), hi)
    bi = 1 << i0
    bj = 1 << j0
    m1 = n00 + 1               # |00⟩
    m2 = (n00 | bj) + 1        # |01⟩
    m3 = (n00 | bi) + 1        # |10⟩
    m4 = (n00 | bi | bj) + 1   # |11⟩
    @inbounds begin
        a1 = ψ[m1, c]; a2 = ψ[m2, c]; a3 = ψ[m3, c]; a4 = ψ[m4, c]
        ψ[m1, c] = U[1, 1, g] * a1 + U[1, 2, g] * a2 + U[1, 3, g] * a3 + U[1, 4, g] * a4
        ψ[m2, c] = U[2, 1, g] * a1 + U[2, 2, g] * a2 + U[2, 3, g] * a3 + U[2, 4, g] * a4
        ψ[m3, c] = U[3, 1, g] * a1 + U[3, 2, g] * a2 + U[3, 3, g] * a3 + U[3, 4, g] * a4
        ψ[m4, c] = U[4, 1, g] * a1 + U[4, 2, g] * a2 + U[4, 3, g] * a3 + U[4, 4, g] * a4
    end
end

# Bring a gate (a matrix, or a stack of matrices) to the register's element type and device.
function _gate_array(ψ, U::AbstractArray, d::Int)
    G = ndims(U) == 2 ? reshape(U, d, d, 1) : U
    size(G, 1) == d && size(G, 2) == d || throw(DimensionMismatch("gate must be $d×$d, got $(size(U))"))
    size(G, 3) in (1, nbatch(ψ)) ||
        throw(DimensionMismatch("got $(size(G, 3)) gates for a batch of $(nbatch(ψ)) states"))
    return on_device(Array{eltype(ψ)}(to_host(G)), device_of(ψ))
end

_as_matrix(ψ::AbstractMatrix) = ψ
_as_matrix(ψ::AbstractVector) = reshape(ψ, :, 1)

"""
    apply_1q!(ψ, U, q) -> ψ

Apply the single-qubit gate `U` (a 2×2 matrix, or a 2×2×B stack with one gate
per column) to qubit `q` of every state in the register, in place.
"""
function apply_1q!(ψ::AbstractVecOrMat, U::AbstractArray, q::Integer)
    L = nqubits(ψ)
    1 <= q <= L || throw(ArgumentError("qubit $q is outside 1:$L"))
    Ψ = _as_matrix(ψ)
    G = _gate_array(Ψ, U, 2)
    backend = get_backend(Ψ)
    _apply_1q_kernel!(backend)(Ψ, G, q - 1; ndrange=(2^(L - 1), size(Ψ, 2)))
    return ψ
end

"""
    apply_2q!(ψ, U, i, j) -> ψ

Apply the two-qubit gate `U` (4×4, or 4×4×B) to qubits `i ≠ j`. The rows and
columns of `U` are ordered |b_i b_j⟩ = |00⟩, |01⟩, |10⟩, |11⟩, so the first
label is qubit `i`, whichever of `i`, `j` is larger.
"""
function apply_2q!(ψ::AbstractVecOrMat, U::AbstractArray, i::Integer, j::Integer)
    L = nqubits(ψ)
    (1 <= i <= L && 1 <= j <= L && i != j) || throw(ArgumentError("need two different qubits in 1:$L, got ($i, $j)"))
    Ψ = _as_matrix(ψ)
    G = _gate_array(Ψ, U, 4)
    backend = get_backend(Ψ)
    _apply_2q_kernel!(backend)(Ψ, G, i - 1, j - 1; ndrange=(2^(L - 2), size(Ψ, 2)))
    return ψ
end

# ---------------------------------------------------------------------------
# Standard gates (Eq. (1), (8) of the manual). Rotations R_n(θ) = exp(-i θ n·σ / 2).

const PAULI_I = ComplexF64[1 0; 0 1]
const PAULI_X = ComplexF64[0 1; 1 0]
const PAULI_Y = ComplexF64[0 -im; im 0]
const PAULI_Z = ComplexF64[1 0; 0 -1]
const HADAMARD = ComplexF64[1 1; 1 -1] / sqrt(2)
const CNOT = ComplexF64[1 0 0 0; 0 1 0 0; 0 0 0 1; 0 0 1 0]   # control = first qubit

"Rotation about x: exp(-i θ X / 2)."
rx(θ::Real) = ComplexF64[cos(θ / 2) -im*sin(θ / 2); -im*sin(θ / 2) cos(θ / 2)]
"Rotation about y: exp(-i θ Y / 2)."
ry(θ::Real) = ComplexF64[cos(θ / 2) -sin(θ / 2); sin(θ / 2) cos(θ / 2)]
"Rotation about z: exp(-i θ Z / 2)."
rz(θ::Real) = ComplexF64[cis(-θ / 2) 0; 0 cis(θ / 2)]
"Two-qubit ZZ rotation: exp(-i θ Z⊗Z / 2), diagonal."
rzz(θ::Real) = ComplexF64[cis(-θ / 2) 0 0 0; 0 cis(θ / 2) 0 0; 0 0 cis(θ / 2) 0; 0 0 0 cis(-θ / 2)]

"Stack one gate per column: `stack_gates(rx, θs)` is a 2×2×length(θs) array."
stack_gates(f, θs::AbstractVector) = cat((f(θ) for θ in θs)...; dims=3)
