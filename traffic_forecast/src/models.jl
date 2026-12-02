# The three ingredients of a simulation, each its own small type:
#
#   model     what each car does in one update            NaSch (ASEP and VDR are special cases)
#   boundary  what happens at the ends of the road        Periodic() or Open(α, β)
#   scheme    in which order the cars are updated         Parallel(), Sequential(), ...
#
# Keeping them separate means one engine covers every case in the report:
# ASEP is NaSch with vmax = 1, VDR is NaSch with a different dawdling
# probability for cars at rest, and every scheme works with both boundaries.

# ---------------------------------------------------------------------------
# Model

"""
    NaSch(; vmax=5, p=0.2, p0=p)

Nagel–Schreckenberg model. In one update a car with velocity `v` and `d` empty
sites in front of it

1. accelerates: `v ← min(v + 1, vmax)`
2. brakes to avoid a collision: `v ← min(v, d)`
3. dawdles: with probability `p` (or `p0` if the car was at rest), `v ← max(v − 1, 0)`
4. moves `v` sites forward.

`p0 = p` is the plain NaSch model. `p0 > p` is velocity-dependent randomisation
(VDR, "slow-to-start"): cars that have stopped are slow to get going again.
See also [`ASEP`](@ref) and [`VDR`](@ref).
"""
struct NaSch
    vmax::Int
    p::Float64
    p0::Float64
    function NaSch(vmax, p, p0)
        vmax >= 1 || throw(ArgumentError("vmax must be at least 1"))
        vmax <= 127 || throw(ArgumentError("vmax must be at most 127 (velocities are stored as Int8)"))
        0 <= p <= 1 && 0 <= p0 <= 1 || throw(ArgumentError("probabilities must lie in [0, 1]"))
        return new(vmax, p, p0)
    end
end
NaSch(; vmax::Integer=5, p::Real=0.2, p0::Real=p) = NaSch(vmax, p, p0)

"""
    ASEP(q)

Asymmetric simple exclusion process with hopping probability `q`: a particle
hops one site to the right with probability `q` if that site is empty. This is
exactly `NaSch(vmax = 1, p = 1 − q)`: with vmax = 1 the velocity after
accelerating and braking is 1 if the next site is empty, and dawdling with
probability p = 1 − q sets it back to 0.
"""
ASEP(q::Real) = NaSch(1, 1 - q, 1 - q)

"""
    VDR(; vmax=5, p=0.2, p0=0.8)

NaSch with velocity-dependent randomisation: a car at rest dawdles with
probability `p0`, a moving car with probability `p`.
"""
VDR(; vmax::Integer=5, p::Real=0.2, p0::Real=0.8) = NaSch(vmax, p, p0)

"""
    hopping_probability(m::NaSch) = 1 − p

The ASEP hopping probability q of a model with vmax = 1.
"""
hopping_probability(m::NaSch) = 1 - m.p

function Base.show(io::IO, m::NaSch)
    if m.vmax == 1 && m.p0 == m.p
        print(io, "ASEP(q = ", 1 - m.p, ")")
    elseif m.p0 == m.p
        print(io, "NaSch(vmax = ", m.vmax, ", p = ", m.p, ")")
    else
        print(io, "VDR(vmax = ", m.vmax, ", p = ", m.p, ", p0 = ", m.p0, ")")
    end
end

# ---------------------------------------------------------------------------
# Boundary conditions

abstract type Boundary end

"""
    Periodic()

A ring road: a car leaving the last site re-enters at the first. The number
of cars never changes.
"""
struct Periodic <: Boundary end

"""
    Open(α, β)

An open road of `L` sites. In every update a car enters at the first site with
probability `α` if that site is empty (it enters at rest), and the car on the
last site leaves with probability `β`.

Cars must stop at the last site before they can leave: in front of it the
road ends, so a car's gap is never larger than the distance to the last site.
For vmax = 1 these are exactly the usual ASEP rules.
"""
struct Open <: Boundary
    α::Float64
    β::Float64
    function Open(α, β)
        0 <= α <= 1 && 0 <= β <= 1 || throw(ArgumentError("α and β must lie in [0, 1]"))
        return new(α, β)
    end
end

# ---------------------------------------------------------------------------
# Update schemes

abstract type UpdateScheme end

"""
    Parallel()

All cars are updated at the same time from the old configuration (the
standard rule for NaSch). Maps directly onto the GPU: one thread per site.
"""
struct Parallel <: UpdateScheme end

"""
    Sequential()

Cars are updated one after another in order of position, rear car first
(in the direction of motion), so each car moves before the car ahead of it.
On an open road the entry is attempted first. On a ring the "rear" is the car
nearest site 1.
"""
struct Sequential <: UpdateScheme end

"""
    BackwardSequential()

Cars are updated one after another starting with the front car, so each car
sees the car ahead *after* that car has moved. Whole platoons can then move
in one step. On an open road the entry is attempted last.
"""
struct BackwardSequential <: UpdateScheme end

"""
    Shuffle()

Every car is updated exactly once per step, in a fresh random order every
step. On an open road the entry is one more "agent" in the shuffled list.
"""
struct Shuffle <: UpdateScheme end

"""
    RandomSequential()

In each step, `L` sites (ring) or `L + 1` slots (open road: `L` sites plus the
entry) are picked uniformly at random, with repetition, and the car on a
picked site is updated (an empty site does nothing). So a car is updated once
per step *on average*. This is the discrete-time version of the
continuous-time ASEP, whose stationary state is known exactly.
"""
struct RandomSequential <: UpdateScheme end

const ALL_SCHEMES = (Parallel(), Sequential(), BackwardSequential(), Shuffle(), RandomSequential())

"""
    scheme_from_name(name) -> UpdateScheme

`"parallel"`, `"sequential"`, `"backward"`, `"shuffle"`, `"random"` (for command-line scripts).
"""
function scheme_from_name(name)
    s = lowercase(replace(string(name), "_" => "", "-" => ""))
    s == "parallel" && return Parallel()
    s == "sequential" && return Sequential()
    s in ("backward", "backwardsequential") && return BackwardSequential()
    s == "shuffle" && return Shuffle()
    s in ("random", "randomsequential") && return RandomSequential()
    throw(ArgumentError("unknown update scheme $(repr(name)); use parallel, sequential, backward, shuffle or random"))
end

scheme_name(::Parallel) = "parallel"
scheme_name(::Sequential) = "sequential"
scheme_name(::BackwardSequential) = "backward sequential"
scheme_name(::Shuffle) = "shuffle"
scheme_name(::RandomSequential) = "random sequential"
