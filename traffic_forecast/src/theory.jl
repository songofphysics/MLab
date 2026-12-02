# Exact results used to check the simulations.

"""
    J_random_sequential(ρ, q; L=nothing)

Exact stationary current of the ASEP on a ring with random-sequential update
(hop probability q). Its stationary state is uniform over all arrangements, so
J = q ρ (1 − ρ) for an infinite ring, and J = q N (L − N) / (L (L − 1)) on a ring
of L sites with N = ρL particles.
"""
J_random_sequential(ρ, q; L=nothing) = L === nothing ? q * ρ * (1 - ρ) : (N = ρ * L; q * N * (L - N) / (L * (L - 1)))

"""
    J_parallel_asep(ρ, q)

Exact stationary current of the ASEP (NaSch with vmax = 1) on an infinite ring
with parallel update and hop probability q = 1 − p
(Schadschneider and Schreckenberg 1993):

    J = (1 − √(1 − 4 q ρ (1 − ρ))) / 2.

The commonly quoted q ρ (1 − ρ) is the random-sequential (mean-field) result and
underestimates the parallel current.
"""
J_parallel_asep(ρ, q) = (1 - sqrt(1 - 4 * q * ρ * (1 - ρ))) / 2

"""
    J_backward_sequential(ρ, q)

Stationary current of the ASEP on an infinite ring with backward-ordered
sequential update (front car first), J = q ρ (1 − ρ) / (1 − q ρ)
(Rajewsky, Santen, Schadschneider and Schreckenberg 1998). Platoons can move as
a block, so this current is the largest of all update schemes.
"""
J_backward_sequential(ρ, q) = q * ρ * (1 - ρ) / (1 - q * ρ)

"""
    J_deterministic_nasch(ρ, vmax)

Stationary current of the NaSch model without dawdling (p = 0), parallel update:
J = min(vmax ρ, 1 − ρ). Free flow below ρ = 1/(vmax + 1), jammed above.
"""
J_deterministic_nasch(ρ, vmax) = min(vmax * ρ, 1 - ρ)

"""
    asep_open_phase(α, β, q) -> (phase, density, current)

Exact stationary state of the ASEP on a long open road with random-sequential
update (Derrida, Evans, Hakim and Pasquier 1993; Schütz and Domany 1993).
Particles enter with probability α, hop with probability q and leave with
probability β. With a = α/q and b = β/q:

| phase              | condition            | bulk density | current        |
|:------------------ |:-------------------- |:------------ |:-------------- |
| low density  (LD)  | a < 1/2 and a < b    | a            | q a (1 − a)    |
| high density (HD)  | b < 1/2 and b < a    | 1 − b        | q b (1 − b)    |
| maximal current (MC) | a ≥ 1/2 and b ≥ 1/2 | 1/2          | q / 4          |

On the line a = b < 1/2 the two phases coexist (a moving domain wall), and the
average density is 1/2.
"""
function asep_open_phase(α, β, q)
    a, b = α / q, β / q
    if a >= 0.5 && b >= 0.5
        return (phase=:MC, density=0.5, current=q / 4)
    elseif a < b
        return (phase=:LD, density=a, current=q * a * (1 - a))
    elseif b < a
        return (phase=:HD, density=1 - b, current=q * b * (1 - b))
    else
        return (phase=:coexistence, density=0.5, current=q * a * (1 - a))
    end
end
