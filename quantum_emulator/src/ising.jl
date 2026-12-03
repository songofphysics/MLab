# The quantum Ising chain (manual Eq. (22)) and its Suzuki–Trotter circuit.
#
#     H = -J Σ_i Z_i Z_{i+1}  -  h_z Σ_i Z_i  -  h_x Σ_i X_i
#         \________________________________/      \__________/
#                        A (diagonal)                  B
#
# h_z is the longitudinal field (along the Ising axis) and h_x the transverse
# field. The second-order Trotter step (Eq. (25)) is
#
#     e^{-iΔt H} ≈ e^{-iΔt B/2} e^{-iΔt A} e^{-iΔt B/2},
#
# and both factors are products of commuting one- and two-qubit gates
# (Eqs. (28), (29)):
#
#     e^{-iΔt B/2} = Π_i R_x^{(i)}(-h_x Δt)
#     e^{-iΔt A}   = Π_i R_zz^{(i,i+1)}(-2 J Δt) · Π_i R_z^{(i)}(-2 h_z Δt).
#
# Two ways to apply a step are provided, and the tests check that they agree:
#
#   :gates  the literal circuit: L two-qubit R_zz gates, L R_z gates and 2L R_x
#           gates, each applied with `apply_1q!` / `apply_2q!`.
#   :fused  the same circuit, faster: A is diagonal in the computational basis,
#           so all of e^{-iΔt A} is one phase per basis state, computed on the
#           fly from the bit pattern (count of spins down and of domain walls).
#           One kernel replaces 2L gate applications. The R_x layers stay gates.
#
# Every column of the register can have its own (J, h_x, h_z).

"""
    IsingChain(L; J=1.0, hx=0.0, hz=0.0, periodic=true)

Parameters of the quantum Ising chain of `L` spins. `J`, `hx`, `hz` are numbers
or vectors; vectors give one parameter set per column of the register (all
vectors must have the same length, numbers are repeated).
"""
struct IsingChain
    L::Int
    J::Vector{Float64}
    hx::Vector{Float64}
    hz::Vector{Float64}
    periodic::Bool
end

function IsingChain(L::Integer; J=1.0, hx=0.0, hz=0.0, periodic::Bool=true)
    L >= 1 || throw(ArgumentError("need at least one spin, got L=$L"))
    B = maximum(length, (J, hx, hz))
    expand(x) = length(x) == B ? Float64.(vcat(x)) :
                length(x) == 1 ? fill(Float64(first(x)), B) :
                throw(ArgumentError("J, hx, hz must have the same length (or be numbers)"))
    return IsingChain(L, expand(J), expand(hx), expand(hz), periodic)
end

nbatch(ch::IsingChain) = length(ch.J)

# Parameters as one value per register column.
function _per_column(ch::IsingChain, B::Integer)
    nbatch(ch) in (1, B) || throw(DimensionMismatch("chain has $(nbatch(ch)) parameter sets, register has $B columns"))
    rep(x) = length(x) == B ? x : fill(x[1], B)
    return rep(ch.J), rep(ch.hx), rep(ch.hz)
end

"""
    diag_energy(n, L, J, hz, periodic) -> real

⟨n|A|n⟩ = -J Σ Z_i Z_{i+1} - h_z Σ Z_i for the basis state |n⟩, from bit
counts: Σ Z_i = L - 2 (number of 1 bits), and Σ Z_i Z_{i+1} = (number of bonds)
- 2 (number of domain walls). Works inside GPU kernels.
"""
@inline function diag_energy(n, L, J::T, hz::T, periodic::Bool) where {T}
    sz = L - 2 * count_ones(n)
    if periodic
        rot = (n >> 1) | ((n & 1) << (L - 1))          # cyclic shift: bit i ↦ bit i-1
        szz = L - 2 * count_ones(n ⊻ rot)
    else
        szz = (L - 1) - 2 * count_ones((n ⊻ (n >> 1)) & ((1 << (L - 1)) - 1))
    end
    return -J * T(szz) - hz * T(sz)
end

@kernel function _diag_phase_kernel!(ψ, @Const(J), @Const(hz), τ, L, periodic)
    k, c = @index(Global, NTuple)
    @inbounds begin
        E = diag_energy(k - 1, L, J[c], hz[c], periodic)
        ψ[k, c] *= cis(-τ * E)
    end
end

"""
    TrotterStepper(chain, Δt, ψ; scheme=:fused)

Everything one second-order Trotter step needs, prepared once on the device
and element type of the register `ψ`: the R_x gates for the half-step (and the
full step, used when consecutive half-steps are merged), the couplings and
fields, and for `scheme=:gates` the R_zz and R_z gates.
"""
struct TrotterStepper{V<:AbstractVector,G<:AbstractArray}
    chain::IsingChain
    Δt::Float64
    scheme::Symbol
    J::V
    hz::V
    xhalf::G      # (2, 2, B) R_x(-h_x Δt)   = e^{-i(Δt/2)(-h_x X)}
    xfull::G      # (2, 2, B) R_x(-2 h_x Δt) = e^{-iΔt(-h_x X)}
    zz::G         # (4, 4, B) R_zz(-2 J Δt)   (:gates only)
    z::G          # (2, 2, B) R_z(-2 h_z Δt)  (:gates only)
end

function TrotterStepper(ch::IsingChain, Δt::Real, ψ::AbstractMatrix; scheme::Symbol=:fused)
    scheme in (:fused, :gates) || throw(ArgumentError("scheme must be :fused or :gates"))
    scheme === :gates && ch.L < 2 && throw(ArgumentError("the :gates scheme needs at least 2 qubits"))
    nqubits(ψ) == ch.L || throw(DimensionMismatch("register has $(nqubits(ψ)) qubits, chain has $(ch.L)"))
    J, hx, hz = _per_column(ch, size(ψ, 2))
    T = real(eltype(ψ))
    dev = device_of(ψ)
    G(f, θs) = _gate_array(ψ, stack_gates(f, θs), size(f(0.0), 1))
    return TrotterStepper(ch, Float64(Δt), scheme, on_device(T.(J), dev), on_device(T.(hz), dev),
                          G(rx, -hx .* Δt), G(rx, -2 .* hx .* Δt), G(rzz, -2 .* J .* Δt), G(rz, -2 .* hz .* Δt))
end

function _apply_x_layer!(ψ, gates)
    backend = get_backend(ψ)
    L = nqubits(ψ)
    kernel = _apply_1q_kernel!(backend)
    for q in 1:L
        kernel(ψ, gates, q - 1; ndrange=(2^(L - 1), size(ψ, 2)))
    end
    return ψ
end

function _apply_a_layer!(ψ, st::TrotterStepper)
    L = st.chain.L
    backend = get_backend(ψ)
    if st.scheme === :fused
        T = real(eltype(ψ))
        _diag_phase_kernel!(backend)(ψ, st.J, st.hz, T(st.Δt), L, st.chain.periodic; ndrange=size(ψ))
    else
        k2 = _apply_2q_kernel!(backend)
        k1 = _apply_1q_kernel!(backend)
        nbonds = st.chain.periodic ? L : L - 1
        for i in 1:nbonds
            j = i == L ? 1 : i + 1
            k2(ψ, st.zz, i - 1, j - 1; ndrange=(2^(L - 2), size(ψ, 2)))
        end
        for q in 1:L
            k1(ψ, st.z, q - 1; ndrange=(2^(L - 1), size(ψ, 2)))
        end
    end
    return ψ
end

"""
    trotter_step!(ψ, st::TrotterStepper) -> ψ

One second-order Suzuki–Trotter step e^{-iΔt B/2} e^{-iΔt A} e^{-iΔt B/2}, in place.
"""
function trotter_step!(ψ::AbstractMatrix, st::TrotterStepper)
    _apply_x_layer!(ψ, st.xhalf)
    _apply_a_layer!(ψ, st)
    _apply_x_layer!(ψ, st.xhalf)
    return ψ
end

"""
    evolve!(ψ, st::TrotterStepper, nsteps) -> ψ

`nsteps` Trotter steps. The closing half-step of one step and the opening
half-step of the next are merged into one full R_x layer (they commute with
each other trivially), so n steps cost n+1 R_x layers instead of 2n. The result
is identical to calling `trotter_step!` n times.

In lower precision than Float64 (the GPU default) the rounded gates are not
exactly unitary and the norm would drift linearly with the number of gates, so
the register is renormalised at the end: to 1 for a state that starts within
10⁻³ of norm² = 1, otherwise to the norm it started with. `trotter_step!` does
not renormalise.
"""
function evolve!(ψ::AbstractMatrix, st::TrotterStepper, nsteps::Integer)
    nsteps <= 0 && return ψ
    lowprec = real(eltype(ψ)) !== Float64
    n0 = lowprec ? _norm2(ψ) : Float64[]
    _apply_x_layer!(ψ, st.xhalf)
    for s in 1:nsteps
        _apply_a_layer!(ψ, st)
        _apply_x_layer!(ψ, s == nsteps ? st.xhalf : st.xfull)
    end
    lowprec && _renormalise!(ψ, n0)
    return ψ
end

# ‖ψ_c‖² of every column, summed in Float64 and returned on the host.
_norm2(ψ::AbstractMatrix) = vec(to_host(sum(z -> abs2(ComplexF64(z)), ψ; dims=1)))

# Rescale every column to its norm² before the evolution, `n0`. Norms within 1e-3 of 1
# are set to exactly 1, so that roundings do not add up over many short `evolve!` calls.
function _renormalise!(ψ::AbstractMatrix, n0::AbstractVector)
    n1 = _norm2(ψ)
    target = [abs(n - 1) < 1e-3 ? 1.0 : n for n in n0]
    scale = [n > 0 ? sqrt(t / n) : 1.0 for (t, n) in zip(target, n1)]
    ψ .*= on_device(reshape(real(eltype(ψ)).(scale), 1, :), device_of(ψ))
    return ψ
end

# ---------------------------------------------------------------------------
# Exact reference: H applied without storing it, and e^{-iHt} by a Chebyshev series.

@kernel function _hamiltonian_kernel!(out, @Const(ψ), @Const(J), @Const(hx), @Const(hz), L, periodic, a, b)
    k, c = @index(Global, NTuple)
    n = k - 1
    @inbounds begin
        acc = diag_energy(n, L, J[c], hz[c], periodic) * ψ[k, c]
        for q in 0:(L - 1)
            acc -= hx[c] * ψ[(n ⊻ (1 << q)) + 1, c]
        end
        out[k, c] = a * acc + b * ψ[k, c]
    end
end

"""
    apply_hamiltonian!(out, ψ, chain; a=1, b=0) -> out

`out = a H ψ + b ψ` for every column, without building the matrix H: the
diagonal part from bit counts and the -h_x X_i terms as bit flips. Cost
O(L 2^L) per column.
"""
function apply_hamiltonian!(out::AbstractMatrix, ψ::AbstractMatrix, ch::IsingChain; a::Real=1, b::Real=0)
    J, hx, hz = _per_column(ch, size(ψ, 2))
    T = real(eltype(ψ))
    dev = device_of(ψ)
    _hamiltonian_kernel!(get_backend(ψ))(out, ψ, on_device(T.(J), dev), on_device(T.(hx), dev), on_device(T.(hz), dev),
                                         ch.L, ch.periodic, T(a), T(b); ndrange=size(ψ))
    return out
end

"""
    spectral_radius_bound(chain) -> R

A bound ‖H‖ ≤ R valid for every column: R = max over columns of
(number of bonds) |J| + L |h_z| + L |h_x|.
"""
function spectral_radius_bound(ch::IsingChain)
    nb = ch.periodic ? ch.L : ch.L - 1
    return maximum(nb .* abs.(ch.J) .+ ch.L .* (abs.(ch.hz) .+ abs.(ch.hx)))
end

"""
    evolve_exact(ψ0, chain, t; tol=1e-14) -> ψ(t)

The exact state e^{-iHt} ψ0 for every column, up to `tol`, by the Chebyshev
expansion

    e^{-iHt} = Σ_k (2 - δ_{k0}) (-i)^k J_k(R t) T_k(H / R),

where J_k are Bessel functions, T_k Chebyshev polynomials (built by the
recurrence T_{k+1} = 2 (H/R) T_k - T_{k-1}) and R bounds the spectrum. It
needs only products H ψ, so it runs on the GPU too and has no Trotter error.
Use Float64 for a reference.
"""
function evolve_exact(ψ0::AbstractMatrix, ch::IsingChain, t::Real; tol::Real=1e-14)
    R = spectral_radius_bound(ch)
    (R == 0 || t == 0) && return copy(ψ0)
    x = R * t
    T = real(eltype(ψ0))
    coeffs = ComplexF64[]
    k = 0
    while true
        Jk = besselj(k, x)
        push!(coeffs, (k == 0 ? 1 : 2) * (-im)^k * Jk)
        # the Bessel functions decay faster than exponentially once k > x
        (k > x && abs(Jk) < tol && abs(besselj(k + 1, x)) < tol) && break
        k += 1
    end
    Tprev = copy(ψ0)                                   # T_0 ψ0
    Tcur = similar(ψ0)
    apply_hamiltonian!(Tcur, ψ0, ch; a=1 / R)          # T_1 ψ0
    result = coeffs[1] .* Tprev .+ coeffs[2] .* Tcur
    Tnext = similar(ψ0)
    for k in 3:length(coeffs)
        apply_hamiltonian!(Tnext, Tcur, ch; a=2 / R)
        Tnext .-= Tprev
        result .+= Complex{T}(coeffs[k]) .* Tnext
        Tprev, Tcur, Tnext = Tcur, Tnext, Tprev
    end
    return result
end
