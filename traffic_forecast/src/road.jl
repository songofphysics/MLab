# The simulation engine: many independent roads at once, on a lattice.
#
# Representation
# --------------
# Column `r` of `road` is one road (a "replica"), row `i` is site `i` (1 ≤ i ≤ L):
#
#     road[i, r] = velocity of the car on site i     (0 … vmax)
#     road[i, r] = EMPTY = -1                         if there is no car
#
# A lattice suits every case at once: rings and open roads (where cars enter
# and leave, so the number of cars changes), all update schemes, and the GPU,
# where one thread per site is the natural layout.
#
# Every column has its own parameters (vmax, p, p0, α, β), so a whole
# fundamental diagram or phase diagram — all densities or all (α, β), all
# models, all replicas — is one batch. One kernel launch advances the whole
# batch by one time step, which is what keeps a GPU busy.
#
# What is measured (only during "measured" steps, after the burn-in):
#     flux[i, r]       total distance travelled by cars starting from site i
#     occupancy[i, r]  number of steps in which site i was occupied
#     entered[r], exited[r]   cars that entered / left an open road

const EMPTY = Int8(-1)

# Slots of the counter-based RNG within one (step, column). Car updates use
# the site index or the update number (< 2^28), so these never collide.
const SLOT_ENTRY = 0x10000000
const SLOT_EXIT = 0x20000000
const SLOT_PICK = 0x30000000      # + update number: which site random-sequential picks
const SLOT_SHUFFLE = 0x40000000   # + position: Fisher–Yates draws
const SLOT_BOUNDARY = 0x50000000  # + update number: entry/exit decisions in sequential schemes

mutable struct RoadBatch{B<:Boundary,M8<:AbstractMatrix{Int8},MI<:AbstractMatrix{Int32},M64<:AbstractMatrix{Int64},
                         V64<:AbstractVector{Int64},VI<:AbstractVector{Int32},VF<:AbstractVector{Float32}}
    road::M8          # (L, R) velocities, EMPTY for no car
    buffer::M8        # second lattice for the parallel update
    order::MI         # (L + 1, R) scratch: update order for sequential schemes
    flux::M64         # (L, R) see above
    occupancy::M64    # (L, R)
    entered::V64      # (R,)
    exited::V64       # (R,)
    vmax::VI          # per-column parameters, on the device
    p::VF
    p0::VF
    α::VF
    β::VF
    L::Int32
    seed::UInt64
    t::Int            # steps done so far
    tmeas::Int        # steps measured so far
    device::Symbol
    boundary::B       # Periodic() or the first Open(α, β); only its type matters to the engine
    columns::NamedTuple
end

isperiodic(b::RoadBatch) = b.boundary isa Periodic
ncolumns(b::RoadBatch) = size(b.road, 2)
Base.length(b::RoadBatch) = Int(b.L)

_aslist(x) = x isa AbstractVector ? collect(x) : [x]

"""
    RoadBatch(L; model=ASEP(0.75), boundary=Periodic(), density=0.5, replicas=1,
              seed=1, device=:cpu, init=:random)

Build a batch of independent roads of `L` sites. `model`, `boundary` and
`density` may each be a single value or a vector; the batch has one column for
every combination, times `replicas` independent copies.

- `model`: `NaSch(...)`, `ASEP(q)` or `VDR(...)`.
- `boundary`: `Periodic()` or `Open(α, β)`. All columns must have the same kind.
- `density`: initial density. `round(density * L)` cars are placed at rest, on
  random distinct sites (`init = :random`) or evenly spaced (`init = :even`).
  On a ring the density stays fixed; on an open road it relaxes to the
  stationary value set by α and β.
- `device`: `:cpu` or `:gpu` (see [`select_device`](@ref)).

`b.columns` describes every column on the host: `model, boundary, density, n0,
replica, group`, where `group` numbers the parameter combination (all replicas
of one combination share a group).
"""
function RoadBatch(L::Integer; model=ASEP(0.75), boundary=Periodic(), density=0.5, replicas::Integer=1,
                   seed::Integer=1, device::Symbol=:cpu, init::Symbol=:random)
    L >= 2 || throw(ArgumentError("L must be at least 2"))
    replicas >= 1 || throw(ArgumentError("replicas must be at least 1"))
    init in (:random, :even) || throw(ArgumentError("init must be :random or :even"))
    models, bounds, ρs = _aslist(model), _aslist(boundary), _aslist(density)
    all(m -> m isa NaSch, models) || throw(ArgumentError("model must be NaSch, ASEP(q) or VDR(...)"))
    all(x -> x isa Periodic, bounds) || all(x -> x isa Open, bounds) ||
        throw(ArgumentError("all columns of a batch must have the same kind of boundary"))
    all(0 .<= ρs .<= 1) || throw(ArgumentError("densities must lie in [0, 1]"))

    # One entry per parameter combination; density varies fastest.
    combos = [(m, bd, ρ) for m in models for bd in bounds for ρ in ρs]
    R = length(combos) * replicas
    rng = Random.Xoshiro(seed)

    road = fill(EMPTY, L, R)
    cols = (model=NaSch[], boundary=Boundary[], density=Float64[], n0=Int[], replica=Int[], group=Int[])
    vmax = Int32[]; p = Float32[]; p0 = Float32[]; α = Float32[]; β = Float32[]
    r = 0
    for rep in 1:replicas, (g, (m, bd, ρ)) in enumerate(combos)
        r += 1
        n = round(Int, ρ * L)
        sites = init === :even ? [1 + fld((k - 1) * L, n) for k in 1:n] : Random.randperm(rng, L)[1:n]
        road[sites, r] .= Int8(0)                     # cars start at rest
        push!(vmax, m.vmax); push!(p, m.p); push!(p0, m.p0)
        push!(α, bd isa Open ? bd.α : 0); push!(β, bd isa Open ? bd.β : 0)
        push!(cols.model, m); push!(cols.boundary, bd); push!(cols.density, n / L); push!(cols.n0, n)
        push!(cols.replica, rep); push!(cols.group, g)
    end

    d(A) = on_device(A, device)
    roadd = d(road)
    return RoadBatch(roadd, similar(roadd), d(zeros(Int32, L + 1, R)), d(zeros(Int64, L, R)), d(zeros(Int64, L, R)),
                     d(zeros(Int64, R)), d(zeros(Int64, R)), d(vmax), d(p), d(p0), d(α), d(β),
                     Int32(L), UInt64(seed), 0, 0, device, first(bounds), cols)
end

# ---------------------------------------------------------------------------
# The rule for a single car. These small functions are shared by every kernel.

# Number of empty sites in front of the car on site i, looking at most vmax
# sites ahead. On a ring the road wraps around; on an open road it ends at site
# L, so a car can at most drive up to the last site.
@inline function _gap(road, i, r, vmax::Int32, L::Int32, periodic::Bool)
    look = periodic ? min(vmax, L - Int32(1)) : min(vmax, L - i % Int32)
    for d in Int32(1):look
        j = i + d
        j > L && (j -= L)
        road[j, r] != EMPTY && return d - Int32(1)
    end
    return look
end

# NaSch steps 1–3: accelerate, brake to the gap, dawdle with probability p
# (p0 for a car that was at rest). `u` is a uniform random number in [0, 1).
@inline function _new_velocity(v::Int32, gap::Int32, vmax::Int32, p::Float32, p0::Float32, u::Float32)
    vnew = min(v + Int32(1), vmax, gap)
    if u < (v == Int32(0) ? p0 : p)
        vnew = max(vnew - Int32(1), Int32(0))
    end
    return vnew
end

# Update the car on site i *in place* (used by the sequential schemes).
@inline function _update_car!(road, flux, exited, i, r, vmax, p, p0, β, L, periodic, u, u_exit, measure)
    v = Int32(road[i, r])
    v == EMPTY && return nothing
    if !periodic && i == L
        # Last site of an open road: leave with probability β, otherwise wait at rest.
        if u_exit < β
            road[i, r] = EMPTY
            measure && (exited[r] += 1)
        else
            road[i, r] = Int8(0)
        end
        return nothing
    end
    vnew = _new_velocity(v, _gap(road, i, r, vmax, L, periodic), vmax, p, p0, u)
    j = i + vnew                     # NaSch step 4: move
    j > L && (j -= L)
    road[i, r] = EMPTY
    road[j, r] = vnew % Int8
    measure && (flux[i, r] += vnew)
    return nothing
end

# Entry on an open road: a car appears at rest on site 1 with probability α, if it is free.
@inline function _try_entry!(road, entered, r, α, u, measure)
    if road[1, r] == EMPTY && u < α
        road[1, r] = Int8(0)
        measure && (entered[r] += 1)
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Parallel update: one GPU thread per (site, column).
#
# Every car reads the OLD lattice and writes into a cleared NEW lattice, so it
# does not matter in which order the threads run. Two cars can never land on
# the same site, because each car moves at most to the site just behind the
# old position of the car ahead, and that car moves forward too (or stays).

@kernel function _parallel_kernel!(new, flux, occupancy, entered, exited, @Const(old),
                                   @Const(vmax), @Const(p), @Const(p0), @Const(α), @Const(β),
                                   L::Int32, periodic::Bool, seed::UInt64, t::UInt64, measure::Bool)
    i, r = @index(Global, NTuple)
    @inbounds begin
        v = Int32(old[i, r])
        if v != EMPTY
            measure && (occupancy[i, r] += 1)
            if !periodic && i == L
                if rand_uniform(seed, r, counter(t, SLOT_EXIT)) < β[r]
                    measure && (exited[r] += 1)            # the car leaves the road
                else
                    new[i, r] = Int8(0)                     # it waits at rest
                end
            else
                gap = _gap(old, i, r, vmax[r], L, periodic)
                vnew = _new_velocity(v, gap, vmax[r], p[r], p0[r], rand_uniform(seed, r, counter(t, i)))
                j = i + vnew
                j > L && (j -= L)
                new[j, r] = vnew % Int8
                measure && (flux[i, r] += vnew)
            end
        elseif !periodic && i == 1
            # Entry: site 1 was empty in the old configuration. No car can move
            # onto site 1 of an open road, so there is no conflict.
            if rand_uniform(seed, r, counter(t, SLOT_ENTRY)) < α[r]
                new[1, r] = Int8(0)
                measure && (entered[r] += 1)
            end
        end
    end
end

# ---------------------------------------------------------------------------
# Sequential schemes: cars move one after another and each sees the lattice
# as it is at that moment. Within one road this is inherently serial, so we use
# one thread per column and get the parallelism from running many roads.
#
# The update order is a list in `order[:, r]`: 0 stands for the entry (open
# roads only), and i > 0 for the car that was on site i when the step began.
# Cars that have not been updated yet have not moved, and a car only ever
# moves into empty sites, so these site numbers stay valid during the step.

const _SEQ = Int32(1); const _BACK = Int32(2); const _SHUF = Int32(3); const _RAND = Int32(4)

@kernel function _sequential_kernel!(road, order, flux, occupancy, entered, exited,
                                     @Const(vmax), @Const(p), @Const(p0), @Const(α), @Const(β),
                                     L::Int32, periodic::Bool, seed::UInt64, t::UInt64, measure::Bool, scheme::Int32)
    r = @index(Global)
    @inbounds begin
        vm = vmax[r]; pr = p[r]; p0r = p0[r]; αr = α[r]; βr = β[r]
        if scheme == _RAND
            # L picks on a ring, L + 1 on an open road (slot L + 1 is the entry).
            if measure
                for i in 1:L
                    road[i, r] != EMPTY && (occupancy[i, r] += 1)
                end
            end
            picks = periodic ? Int(L) : Int(L) + 1
            for s in 1:picks
                i = Int(rand_index(seed, r, counter(t, SLOT_PICK + s), picks))
                u = rand_uniform(seed, r, counter(t, s))
                u_b = rand_uniform(seed, r, counter(t, SLOT_BOUNDARY + s))
                if i == Int(L) + 1
                    _try_entry!(road, entered, r, αr, u_b, measure)
                else
                    _update_car!(road, flux, exited, i, r, vm, pr, p0r, βr, L, periodic, u, u_b, measure)
                end
            end
        else
            # Build the list: entry first (open road), then cars from rear to front.
            m = 0
            if !periodic
                m += 1
                order[m, r] = Int32(0)
            end
            for i in 1:L
                if road[i, r] != EMPTY
                    measure && (occupancy[i, r] += 1)
                    m += 1
                    order[m, r] = i % Int32
                end
            end
            if scheme == _SHUF   # Fisher–Yates shuffle, a fresh order every step
                for k in m:-1:2
                    j = Int(rand_index(seed, r, counter(t, SLOT_SHUFFLE + k), k))
                    order[k, r], order[j, r] = order[j, r], order[k, r]
                end
            end
            for s in 1:m
                # Sequential and shuffle walk the list forwards; backward
                # sequential walks it backwards (front car first, entry last).
                i = Int(order[scheme == _BACK ? m + 1 - s : s, r])
                u = rand_uniform(seed, r, counter(t, s))
                u_b = rand_uniform(seed, r, counter(t, SLOT_BOUNDARY + s))
                if i == 0
                    _try_entry!(road, entered, r, αr, u_b, measure)
                else
                    _update_car!(road, flux, exited, i, r, vm, pr, p0r, βr, L, periodic, u, u_b, measure)
                end
            end
        end
    end
end

_scheme_code(::Sequential) = _SEQ
_scheme_code(::BackwardSequential) = _BACK
_scheme_code(::Shuffle) = _SHUF
_scheme_code(::RandomSequential) = _RAND

# ---------------------------------------------------------------------------
# Driving the simulation

"""
    step!(b::RoadBatch, scheme::UpdateScheme=Parallel(); measure=true)

Advance every road in the batch by one time step with the given update scheme.
With `measure = true` the step counts towards the measured observables.
"""
function step!(b::RoadBatch, scheme::UpdateScheme=Parallel(); measure::Bool=true)
    t = UInt64(b.t + 1)
    _launch!(b, scheme, t, measure)
    b.t += 1
    measure && (b.tmeas += 1)
    return b
end

function _launch!(b::RoadBatch, ::Parallel, t, measure)
    backend = get_backend(b.road)
    fill!(b.buffer, EMPTY)
    _parallel_kernel!(backend)(b.buffer, b.flux, b.occupancy, b.entered, b.exited, b.road,
                               b.vmax, b.p, b.p0, b.α, b.β, b.L, isperiodic(b), b.seed, t, measure;
                               ndrange=size(b.road))
    b.road, b.buffer = b.buffer, b.road
    return nothing
end

function _launch!(b::RoadBatch, s::UpdateScheme, t, measure)
    backend = get_backend(b.road)
    _sequential_kernel!(backend)(b.road, b.order, b.flux, b.occupancy, b.entered, b.exited,
                                 b.vmax, b.p, b.p0, b.α, b.β, b.L, isperiodic(b), b.seed, t, measure,
                                 _scheme_code(s); ndrange=ncolumns(b))
    return nothing
end

"""
    run!(b::RoadBatch, T, scheme=Parallel(); burnin=0, record=false)

Run `burnin` unmeasured steps, then `T` measured steps. With `record = true`,
returns the lattice after every measured step as a host array of size
`(L, R, T)` with entries −1 (empty) or the car's velocity; this is what a
space-time diagram shows. The recording stays on the device until the end.
"""
function run!(b::RoadBatch, T::Integer, scheme::UpdateScheme=Parallel(); burnin::Integer=0, record::Bool=false)
    for _ in 1:burnin
        step!(b, scheme; measure=false)
    end
    rec = record ? similar(b.road, size(b.road)..., T) : nothing
    for s in 1:T
        step!(b, scheme)
        record && (view(rec, :, :, s) .= b.road)
    end
    KernelAbstractions.synchronize(get_backend(b.road))
    return record ? to_host(rec) : nothing
end

"""
    reset_measurements!(b)

Forget everything measured so far (the configuration is kept).
"""
function reset_measurements!(b::RoadBatch)
    fill!(b.flux, 0); fill!(b.occupancy, 0); fill!(b.entered, 0); fill!(b.exited, 0)
    b.tmeas = 0
    return b
end

# ---------------------------------------------------------------------------
# Observables. Each returns host data, one value (or one profile) per column.

_need_measurements(b) = b.tmeas > 0 || error("no measured steps yet: call run!(b, T) with T > 0")

"""
    current(b) -> Vector{Float64}

Measured current per column: the average number of cars crossing a bond per
time step. On a ring, J = (total distance travelled) / (L · T) = ρ ⟨v⟩. On an
open road the L + 1 bonds include the entry and the exit:
J = (entries + distance travelled + exits) / ((L + 1) · T).
"""
function current(b::RoadBatch)
    _need_measurements(b)
    moved = vec(to_host(sum(b.flux; dims=1)))
    isperiodic(b) && return moved ./ (Float64(b.L) * b.tmeas)
    return (moved .+ to_host(b.entered) .+ to_host(b.exited)) ./ ((Float64(b.L) + 1) * b.tmeas)
end

"""
    density_profile(b) -> Matrix{Float64}

Fraction of measured steps in which each site was occupied, size `(L, R)`.
"""
density_profile(b::RoadBatch) = (_need_measurements(b); to_host(b.occupancy) ./ b.tmeas)

"""
    mean_density(b) -> Vector{Float64}

Time- and space-averaged density per column.
"""
mean_density(b::RoadBatch) = vec(mean(density_profile(b); dims=1))

"""
    mean_velocity(b) -> Vector{Float64}

Average distance a car moves per time step (NaN for an empty road).
"""
function mean_velocity(b::RoadBatch)
    _need_measurements(b)
    return vec(to_host(sum(b.flux; dims=1))) ./ vec(to_host(sum(b.occupancy; dims=1)))
end

"""
    road_state(b) -> Matrix{Int8}

Current lattice on the host: −1 for an empty site, otherwise the car's velocity.
"""
road_state(b::RoadBatch) = to_host(b.road)

"""
    car_count(b) -> Vector{Int}

Number of cars on each road right now.
"""
car_count(b::RoadBatch) = vec(sum(road_state(b) .!= EMPTY; dims=1))

"""
    summarize(b, values) -> NamedTuple

Average a per-column quantity over replicas. `values` is a vector (one number
per column) or a matrix (one column per column of the batch, e.g. a density
profile). Returns, per parameter group: `model, boundary, density, mean, sem`,
where `sem` is the standard error of the mean over independent replicas (NaN
with a single replica). For matrices `mean` and `sem` are matrices with one
column per group.
"""
function summarize(b::RoadBatch, values::AbstractVecOrMat)
    c = b.columns
    groups = sort(unique(c.group))
    first_col = [findfirst(==(g), c.group) for g in groups]
    sel(g) = values isa AbstractVector ? values[c.group .== g] : values[:, c.group .== g]
    _sem(x) = size(x, ndims(x)) > 1 ? std(x; dims=ndims(x)) ./ sqrt(size(x, ndims(x))) : fill(NaN, size(x, 1))
    if values isa AbstractVector
        m = [mean(sel(g)) for g in groups]
        s = [length(sel(g)) > 1 ? std(sel(g)) / sqrt(length(sel(g))) : NaN for g in groups]
    else
        m = reduce(hcat, [vec(mean(sel(g); dims=2)) for g in groups])
        s = reduce(hcat, [vec(_sem(sel(g))) for g in groups])
    end
    return (model=c.model[first_col], boundary=c.boundary[first_col], density=c.density[first_col], mean=m, sem=s)
end
