# Running DMRG: settings, convergence checks, excited states and parameter scans.

using ITensors, ITensorMPS
using LinearAlgebra: BLAS

"""
    DMRGSettings(; maxdim, cutoff, noise, nsweeps, energy_tol)

How hard DMRG works.

- `maxdim`: largest bond dimension χ allowed in each sweep (the last value
  repeats). Growing it slowly lets the early, cheap sweeps find the rough
  shape of the state.
- `cutoff`: singular values are dropped while their discarded weight Σ s²
  stays below this. Sets the accuracy once χ is large enough.
- `noise`: a small perturbation in the first sweeps that helps DMRG escape a
  wrong symmetry sector or a local minimum (the last value repeats; end on 0).
- `nsweeps`: at most this many sweeps.
- `energy_tol`: stop early once the energy changes by less than this
  between two sweeps.
"""
Base.@kwdef struct DMRGSettings
    maxdim::Vector{Int} = [10, 20, 50, 100, 200]
    cutoff::Float64 = 1e-10
    noise::Vector{Float64} = [1e-6, 1e-7, 1e-8, 0.0]
    nsweeps::Int = 30
    energy_tol::Float64 = 1e-10
end

"""
    ground_state(H, ψ0, settings; ortho=MPS[], weight=1.0) -> NamedTuple

Run DMRG from `ψ0`. With `ortho` it finds the lowest state orthogonal to the
given states (each overlap is penalised by `weight`, which must exceed the
gap we are after). Returns

- `energy`, `psi`
- `sweeps`: how many sweeps ran
- `maxlinkdim`: the largest bond dimension reached
- `truncation`: the largest discarded weight in the last sweep
"""
function ground_state(H::MPO, ψ0::MPS, settings::DMRGSettings; ortho::Vector{MPS}=MPS[], weight::Real=1.0)
    obs = DMRGObserver(; energy_tol=settings.energy_tol, minsweeps=2)
    kw = (; nsweeps=settings.nsweeps, maxdim=settings.maxdim, cutoff=settings.cutoff,
          noise=settings.noise, observer=obs, outputlevel=0)
    E, ψ = isempty(ortho) ? dmrg(H, ψ0; kw...) : dmrg(H, ortho, ψ0; weight, kw...)
    tr = truncerrors(obs)
    return (; energy=real(E), psi=ψ, sweeps=length(energies(obs)), maxlinkdim=maxlinkdim(ψ),
            truncation=isempty(tr) ? 0.0 : last(tr))
end

"""
    energy_variance(H, ψ) -> Float64

⟨H²⟩ - ⟨H⟩², zero for an exact eigenstate. A cheap, model-independent check
of a DMRG result: its square root is roughly the error in the energy scale.
"""
function energy_variance(H::MPO, ψ::MPS)
    E = real(inner(ψ', H, ψ))
    return real(inner(H, ψ, H, ψ)) - E^2
end

"""
    scan(build, params, initial, settings; threads=Threads.nthreads()) -> Vector

Ground states for every parameter value in `params` (e.g. a list of fields g).
`build(p)` returns the MPO for parameter p, `initial()` a starting MPS.

The list is cut into contiguous blocks (twice as many as threads, handed
out to whichever thread is free, so that one slow block near a critical point
does not hold up the rest), and inside each block every DMRG run starts from
the previous ground state (a warm start), which saves most of the sweeps. While several Julia threads
run, BLAS is switched to one thread so the two do not compete for cores.
Returns the `ground_state` results in the order of `params`.
"""
function scan(build::Function, params::AbstractVector, initial::Function, settings::DMRGSettings;
              threads::Integer=Threads.nthreads(), measure::Function=r -> r)
    n = length(params)
    nblocks = threads <= 1 ? 1 : clamp(2threads, 1, n)
    blocks = [round(Int, (k - 1) * n / nblocks)+1:round(Int, k * n / nblocks) for k in 1:nblocks]
    results = Vector{Any}(undef, n)
    blas = BLAS.get_num_threads()
    nblocks > 1 && BLAS.set_num_threads(1)
    try
        Threads.@threads :dynamic for block in blocks
            ψ = initial()
            for k in block
                r = ground_state(build(params[k]), ψ, settings)
                results[k] = measure(r)
                ψ = r.psi
            end
        end
    finally
        BLAS.set_num_threads(blas)
    end
    return [r for r in results]
end
