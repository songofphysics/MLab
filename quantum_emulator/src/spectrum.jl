# Exact diagonalisation in the translation-invariant sector, for the meson
# spectrum (manual Task 6).
#
# On a ring, H commutes with the translation T (shift every spin by one site).
# The initial states used here (all spins up or all down) are translation
# invariant, so the evolution never leaves the momentum-zero sector. A basis of
# that sector is one state per *necklace* (orbit of bit strings under cyclic
# shifts): for a representative r whose orbit has N_r distinct members,
#
#     |r̃⟩ = (1/√N_r) Σ_{j=0}^{N_r-1} T^j |r⟩.
#
# The sector has about 2^L / L states (4 116 for L = 16), so the Hamiltonian
# restricted to it can be diagonalised densely. With E_n and |n⟩ its
# eigenpairs and c_n = ⟨n|ψ_0⟩, the magnetisation per site of the quench is
#
#     M(t) = (1/L) Σ_{m,n} c_m c_n ⟨m|Σ_i Z_i|n⟩ cos((E_m - E_n) t),
#
# exactly. Every frequency in M(t) is a difference of two energies, and the
# masses of the "mesons" (bound pairs of domain walls) are E_n - E_0, the
# excitation energies above the vacuum.

_rotl(n, L) = ((n << 1) | (n >> (L - 1))) & ((1 << L) - 1)

# Smallest member of the cyclic orbit of n, and the orbit size.
function _necklace(n, L)
    r, m, N = n, n, 1
    for j in 1:(L - 1)
        m = _rotl(m, L)
        m == n && break
        N += 1
        r = min(r, m)
    end
    return r, N
end

"""
    MomentumZeroSector(L)

The momentum-zero sector of L spins on a ring: `reps` (representative bit
strings, sorted) and `orbit` (orbit sizes N_r).
"""
struct MomentumZeroSector
    L::Int
    reps::Vector{Int}
    orbit::Vector{Int}
    index::Dict{Int,Int}
end

function MomentumZeroSector(L::Integer)
    L <= 24 || throw(ArgumentError("L = $L is too large for exact diagonalisation"))
    reps, orbit = Int[], Int[]
    for n in 0:(2^L - 1)
        r, N = _necklace(n, L)
        r == n || continue
        push!(reps, n)
        push!(orbit, N)
    end
    return MomentumZeroSector(L, reps, orbit, Dict(r => k for (k, r) in enumerate(reps)))
end

Base.length(s::MomentumZeroSector) = length(s.reps)

"""
    sector_hamiltonian(sector, J, hx, hz) -> Symmetric{Float64}

The Ising Hamiltonian (periodic) restricted to the momentum-zero sector.
Off-diagonal elements: flipping spin i of r gives a string in the orbit of t,
contributing -h_x √(N_r / N_t) to ⟨t̃|H|r̃⟩.
"""
function sector_hamiltonian(s::MomentumZeroSector, J::Real, hx::Real, hz::Real)
    L, D = s.L, length(s)
    H = zeros(D, D)
    for (k, r) in enumerate(s.reps)
        H[k, k] = diag_energy(r, L, Float64(J), Float64(hz), true)
        for q in 0:(L - 1)
            t, Nt = _necklace(r ⊻ (1 << q), L)
            H[s.index[t], k] -= hx * sqrt(s.orbit[k] / Nt)
        end
    end
    return Symmetric(H)
end

"""
    QuenchSpectrum(L, J, hx, hz; initial=0)

Exact eigen-decomposition of a quench from the basis state `initial` (0 =
all up, 2^L - 1 = all down; it must be translation invariant). Fields:
`E` (energies, ascending), `c` (overlaps ⟨n|ψ_0⟩), `Z` (⟨m|Σ Z_i|n⟩ / L).
"""
struct QuenchSpectrum
    L::Int
    E::Vector{Float64}
    c::Vector{Float64}
    Z::Matrix{Float64}
end

function QuenchSpectrum(L::Integer, J::Real, hx::Real, hz::Real; initial::Integer=0)
    s = MomentumZeroSector(L)
    haskey(s.index, initial) && s.orbit[s.index[initial]] == 1 ||
        throw(ArgumentError("the initial state must be translation invariant (all up or all down)"))
    F = eigen(sector_hamiltonian(s, J, hx, hz))
    V = F.vectors
    c = V[s.index[initial], :]
    mz = [(L - 2 * count_ones(r)) / L for r in s.reps]      # diagonal of Σ Z_i / L
    return QuenchSpectrum(L, F.values, c, V' * (mz .* V))
end

"""
    exact_magnetisation(spec, ts) -> Vector

M(t) = ⟨Z_i⟩ (the same on every site) at the times `ts`, from the eigen-decomposition.
"""
function exact_magnetisation(spec::QuenchSpectrum, ts::AbstractVector)
    # M(t) = u† Z u with u_n = c_n e^{-iE_n t}: one matrix-vector product per time
    Zc = ComplexF64.(spec.Z)
    u = similar(Zc, length(spec.c))
    v = similar(u)
    return map(ts) do t
        u .= spec.c .* cis.(-spec.E .* t)
        mul!(v, Zc, u)
        real(dot(u, v))
    end
end

"""
    spectral_lines(spec; ωmax=Inf, cutoff=1e-4) -> (ω, weight)

The frequencies ω = |E_m - E_n| > 0 present in M(t), with their total
amplitude (cos terms of equal frequency summed), strongest first. Lines with
|weight| < `cutoff` are dropped.
"""
function spectral_lines(spec::QuenchSpectrum; ωmax::Real=Inf, cutoff::Real=1e-4)
    a = spec.c .* spec.Z .* spec.c'
    lines = Dict{Float64,Float64}()
    D = length(spec.E)
    for m in 1:D, n in (m + 1):D
        w = 2 * a[m, n]                       # (m, n) and (n, m)
        abs(w) < cutoff / 10 && continue
        ω = round(spec.E[n] - spec.E[m]; digits=8)
        0 < ω <= ωmax || continue
        lines[ω] = get(lines, ω, 0.0) + w
    end
    ω = collect(keys(lines))
    w = [lines[x] for x in ω]
    keep = abs.(w) .>= cutoff
    ω, w = ω[keep], w[keep]
    order = sortperm(abs.(w); rev=true)
    return ω[order], w[order]
end

"""
    meson_masses(spec; nmax=5, cutoff=1e-4) -> (masses, weights)

Excitation energies E_n - E_0 above the vacuum (the lowest state of the
sector) of the eigenstates that the quench actually excites, i.e. that appear
in M(t) through the (0, n) term with |weight| ≥ `cutoff`; lowest first.
"""
function meson_masses(spec::QuenchSpectrum; nmax::Integer=5, cutoff::Real=1e-4)
    a = spec.c .* spec.Z .* spec.c'
    w = [2 * a[1, n] for n in 2:length(spec.E)]
    m = spec.E[2:end] .- spec.E[1]
    keep = findall(abs.(w) .>= cutoff)
    keep = keep[1:min(nmax, length(keep))]
    return m[keep], w[keep]
end
