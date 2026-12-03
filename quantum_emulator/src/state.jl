# The quantum register: a batch of state vectors.
#
# Conventions
# -----------
# A state of L qubits is a vector of 2^L complex amplitudes Ψ[n+1], one for each
# computational basis state |b_1 … b_L⟩ with bits b_i ∈ {0, 1}. The integer
#
#     n = b_1 + 2 b_2 + 4 b_3 + … + 2^(L-1) b_L
#
# labels the basis state, so qubit i is bit (i-1) of n: qubit 1 is the *least*
# significant bit. (The manual writes n = decimal(b_1 … b_L), with qubit 1 the
# most significant bit. The two conventions differ only in how the qubits are
# numbered, and every result in this project is the same in both.) This
# ordering is Julia's own: `reshape(Ψ, 2, 2, …, 2)` has qubit i on axis i.
#
# Z|b⟩ = (1 - 2b)|b⟩, so |0⟩ is spin up (Z = +1) and |1⟩ is spin down (Z = -1).
#
# Batches
# -------
# The register is a matrix `ψ` of size (2^L, B): column c is an independent
# state. One kernel launch updates all B columns at once, which is how a whole
# parameter scan (three field values, many time steps, …) keeps a GPU busy.
# Each column may evolve with its own parameters.

"""
    nqubits(ψ) -> Int

Number of qubits L of a register with 2^L rows.
"""
function nqubits(ψ::AbstractVecOrMat)
    D = size(ψ, 1)
    L = trailing_zeros(D)
    D == 1 << L || throw(ArgumentError("register has $D rows, which is not a power of 2"))
    return L
end

"""
    nbatch(ψ) -> Int

Number of independent states (columns) in the register.
"""
nbatch(ψ::AbstractVector) = 1
nbatch(ψ::AbstractMatrix) = size(ψ, 2)

"""
    basis_state(L, n; batch=1, device=:cpu, T=default_real(device)) -> ψ

A register of `batch` copies of the basis state |n⟩ (0 ≤ n < 2^L), as a
(2^L, batch) matrix of `Complex{T}` on `device`.

`basis_state(L, 0)` is |00…0⟩, all spins up; `basis_state(L, 2^L - 1)` is
|11…1⟩, all spins down.
"""
function basis_state(L::Integer, n::Integer; batch::Integer=1, device::Symbol=:cpu,
                     T::Type{<:AbstractFloat}=default_real(device))
    0 <= n < 2^L || throw(ArgumentError("basis index n=$n is outside 0:$(2^L - 1)"))
    ψ = zeros(Complex{T}, 2^L, batch)
    ψ[n + 1, :] .= one(T)
    return on_device(ψ, device)
end

"""
    product_state(bits; batch=1, device=:cpu, T=default_real(device)) -> ψ

The basis state |b_1 b_2 … b_L⟩ for `bits = [b_1, …, b_L]`.
"""
product_state(bits::AbstractVector{<:Integer}; kw...) =
    basis_state(length(bits), sum(Int(b) << (i - 1) for (i, b) in enumerate(bits)); kw...)

"""
    all_up(L; kw...) = |00…0⟩ (every Z = +1)
    all_down(L; kw...) = |11…1⟩ (every Z = -1)
"""
all_up(L::Integer; kw...) = basis_state(L, 0; kw...)
all_down(L::Integer; kw...) = basis_state(L, 2^L - 1; kw...)

"""
    norms(ψ) -> Vector

The norm ‖ψ_c‖ of every column, on the host.
"""
norms(ψ::AbstractMatrix) = vec(to_host(sqrt.(sum(abs2, ψ; dims=1))))
norms(ψ::AbstractVector) = [sqrt(sum(abs2, ψ))]

"""
    fidelity(φ, ψ) -> Vector

|⟨φ_c|ψ_c⟩|² for every column c, on the host.
"""
fidelity(φ::AbstractMatrix, ψ::AbstractMatrix) = vec(to_host(abs2.(sum(conj.(φ) .* ψ; dims=1))))
