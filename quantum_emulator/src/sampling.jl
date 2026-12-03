# Projective measurements: what a real quantum computer gives us.
#
# Measuring every qubit in the computational basis returns the bit string n
# with the Born probability P(n) = |ψ_n|² (manual Eq. (9)). A quantum computer
# never shows us ψ; it only gives a finite sample of bit strings, and every
# expectation value must be estimated from that sample (Eq. (11)).
#
# Drawing N shots: build the cumulative distribution F(n) = Σ_{m ≤ n} P(m) once
# (a prefix sum, on the device), draw N uniform numbers u, and find for each u
# the first n with F(n) ≥ u by binary search, one GPU thread per shot. The
# uniform numbers come from a seeded host RNG, so CPU and GPU give the same
# shots for the same seed (up to ties at Float rounding, which have probability
# ≈ 0).
#
# The old notebook built all 2^L basis vectors as sparse vectors and took 2^L
# dot products to get the probabilities, at every time step and for every qubit.

@kernel function _search_kernel!(out, @Const(F), @Const(u))
    s, c = @index(Global, NTuple)
    @inbounds begin
        x = u[s, c] * F[size(F, 1), c]          # F is not renormalised: scale u instead
        lo = 1
        hi = size(F, 1)
        while lo < hi                           # first index with F ≥ x
            mid = (lo + hi) >>> 1
            if F[mid, c] < x
                lo = mid + 1
            else
                hi = mid
            end
        end
        out[s, c] = lo - 1                      # basis index n = 0 … 2^L - 1
    end
end

"""
    sample_bitstrings(ψ, nshots; rng=Random.default_rng()) -> Matrix{Int} (nshots, B)

`nshots` projective measurements of all qubits for every column of the
register: entry (s, c) is the basis index n of shot s on state c (qubit i is
bit i-1 of n). The cumulative distribution is accumulated in Float64.
"""
function sample_bitstrings(ψ::AbstractMatrix, nshots::Integer; rng::AbstractRNG=Random.default_rng())
    dev = device_of(ψ)
    F = cumsum(Float64.(abs2.(ψ)); dims=1)
    u = on_device(rand(rng, Float64, nshots, size(ψ, 2)), dev)
    out = on_device(zeros(Int, nshots, size(ψ, 2)), dev)
    _search_kernel!(get_backend(ψ))(out, F, u; ndrange=size(out))
    return to_host(out)
end

"""
    readout_errors!(shots, L, perr; rng=Random.default_rng()) -> shots

Model of the readout error of manual Sec. 1.4.3: every bit that is 1 is
misread as 0, independently for each qubit and shot, with probability `perr`.
"""
function readout_errors!(shots::AbstractArray{<:Integer}, L::Integer, perr::Real; rng::AbstractRNG=Random.default_rng())
    0 <= perr <= 1 || throw(ArgumentError("perr must be a probability, got $perr"))
    perr == 0 && return shots
    for k in eachindex(shots)
        n = shots[k]
        for q in 0:(L - 1)
            if (n >> q) & 1 == 1 && rand(rng) < perr
                n &= ~(1 << q)
            end
        end
        shots[k] = n
    end
    return shots
end

"""
    sample_magnetisation(shots, L) -> (mean, stderr), each a Matrix (L, B)

Estimates of M^{(i)} = ⟨Z_i⟩ from measured bit strings (manual Eq. (11)):
the sample mean of z = 1 - 2 b_i over the shots, and its standard error
s / √N (s the sample standard deviation).
"""
function sample_magnetisation(shots::AbstractMatrix{<:Integer}, L::Integer)
    N, B = size(shots)
    μ = zeros(L, B)
    se = zeros(L, B)
    for c in 1:B, i in 1:L
        z = [1 - 2 * ((n >> (i - 1)) & 1) for n in view(shots, :, c)]
        μ[i, c] = mean(z)
        se[i, c] = N > 1 ? std(z) / sqrt(N) : NaN
    end
    return μ, se
end
