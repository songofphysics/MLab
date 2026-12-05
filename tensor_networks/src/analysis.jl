# Turning raw numbers into critical exponents and central charges:
# straight-line fits, curve crossings and scaling collapses.

using Statistics

"""
    linear_fit(x, y) -> (; slope, intercept, slope_err, intercept_err)

Least-squares straight line y = intercept + slope·x, with standard errors
from the scatter of the residuals.
"""
function linear_fit(x::AbstractVector, y::AbstractVector)
    n = length(x)
    n >= 2 || throw(ArgumentError("need at least two points"))
    x̄, ȳ = mean(x), mean(y)
    Sxx = sum(abs2, x .- x̄)
    slope = sum((x .- x̄) .* (y .- ȳ)) / Sxx
    intercept = ȳ - slope * x̄
    if n > 2
        σ² = sum(abs2, y .- (intercept .+ slope .* x)) / (n - 2)
        slope_err = sqrt(σ² / Sxx)
        intercept_err = sqrt(σ² * (1 / n + x̄^2 / Sxx))
    else
        slope_err = intercept_err = NaN
    end
    return (; slope, intercept, slope_err, intercept_err)
end

# Linear interpolation of the curve (xs, ys) at x (xs sorted ascending);
# `nothing` outside the range.
function _interp(xs::AbstractVector, ys::AbstractVector, x::Real)
    (x < xs[1] || x > xs[end]) && return nothing
    k = searchsortedlast(xs, x)
    k == length(xs) && return ys[end]
    t = (x - xs[k]) / (xs[k+1] - xs[k])
    return (1 - t) * ys[k] + t * ys[k+1]
end

"""
    crossing(x, y1, y2) -> x★ or nothing

Where two curves sampled on the same grid `x` cross (first sign change of
y1 - y2, linearly interpolated).
"""
function crossing(x::AbstractVector, y1::AbstractVector, y2::AbstractVector)
    d = y1 .- y2
    for k in 1:length(x)-1
        if d[k] == 0
            return x[k]
        elseif d[k] * d[k+1] < 0
            return x[k] - d[k] * (x[k+1] - x[k]) / (d[k+1] - d[k])
        end
    end
    return nothing
end

"""
    collapse_cost(curves) -> Float64

How badly a set of rescaled curves fails to fall on one line. `curves` is a
vector of (X, Y) pairs, each sorted in X. For every point of every curve we
interpolate each *other* curve at the same X (where it reaches) and add up
the squared differences, then divide by the number of comparisons. A perfect
collapse gives 0. (This is the measure of Bhattacharjee and Seno,
J. Phys. A 34, 6375 (2001).)
"""
function collapse_cost(curves)
    total, count = 0.0, 0
    for (i, (Xi, Yi)) in enumerate(curves), (j, (Xj, Yj)) in enumerate(curves)
        i == j && continue
        for (x, y) in zip(Xi, Yi)
            yj = _interp(Xj, Yj, x)
            yj === nothing && continue
            total += (y - yj)^2
            count += 1
        end
    end
    return count == 0 ? Inf : total / count
end

"""
    best_exponent(cost, lo, hi; grid=400) -> (; value, error, cost)

Minimise a one-parameter cost on [lo, hi]: a grid search followed by a
golden-section refinement. The error bar is the half width of the region
where the cost stays below twice its minimum (Bhattacharjee and Seno), so
it says how sharply the collapse picks the exponent.
"""
function best_exponent(cost::Function, lo::Real, hi::Real; grid::Integer=400)
    xs = range(lo, hi; length=grid)
    cs = cost.(xs)
    k = argmin(cs)
    a, b = xs[max(k - 1, 1)], xs[min(k + 1, grid)]
    φ = (sqrt(5) - 1) / 2
    for _ in 1:60                                     # golden section
        c, d = b - φ * (b - a), a + φ * (b - a)
        cost(c) < cost(d) ? (b = d) : (a = c)
    end
    best = (a + b) / 2
    cmin = cost(best)
    inside = xs[cs.<=2cmin]
    err = isempty(inside) ? NaN : max(best - minimum(inside), maximum(inside) - best)
    return (; value=best, error=err, cost=cmin)
end

"""
    collapse_nu(g, U, Ls; gc=0.5, window=0.03, range=(0.5, 2.0))

Fit ν from the scaling form U_L(g) = F((g - g_c)/g_c · L^{1/ν}) of the Binder
cumulant. `U[:, k]` belongs to size `Ls[k]`; only points with
|g - g_c| ≤ window enter. The scaling form holds only close to g_c, where
the rescaled variable stays of order one; for L ≈ 40 … 100 a window of 0.03
does that (with 0.1 the exact free-fermion gaps give z ≈ 0.85 instead of 1). Returns `best_exponent`'s result.
"""
function collapse_nu(g::AbstractVector, U::AbstractMatrix, Ls::AbstractVector;
                     gc::Real=0.5, window::Real=0.03, range=(0.5, 2.0))
    keep = abs.(g .- gc) .<= window
    cost(ν) = collapse_cost([((g[keep] .- gc) ./ gc .* L^(1 / ν), U[keep, k]) for (k, L) in enumerate(Ls)])
    return best_exponent(cost, range...)
end

"""
    collapse_z(g, ΔE, Ls; ν=1, gc=0.5, window=0.03, range=(0.5, 2.0))

Fit z from ΔE_L(g) = L^{-z} F((g - g_c)/g_c · L^{1/ν}), with ν given.
The rescaled gaps L^z ΔE are compared on a log scale, so that small and
large gaps count alike.
"""
function collapse_z(g::AbstractVector, ΔE::AbstractMatrix, Ls::AbstractVector;
                    ν::Real=1.0, gc::Real=0.5, window::Real=0.03, range=(0.5, 2.0))
    keep = abs.(g .- gc) .<= window
    cost(z) = collapse_cost([((g[keep] .- gc) ./ gc .* L^(1 / ν), log.(ΔE[keep, k] .* L^z))
                             for (k, L) in enumerate(Ls)])
    return best_exponent(cost, range...)
end

"""
    central_charge_sizes(Ls, S_half) -> (; c, c_err, fit)

Central charge from the half-chain entropy of several system sizes,
S(L/2) = (c/6) ln L + const (open ends).
"""
function central_charge_sizes(Ls::AbstractVector, S_half::AbstractVector)
    fit = linear_fit(log.(Ls), S_half)
    return (; c=6fit.slope, c_err=6fit.slope_err, fit)
end

"""
    chord_length(l, L) -> Float64

The variable of the Calabrese–Cardy formula for an open chain,
x = ln[(2L/π) sin(πl/L)], so that S(l) = (c/6) x + const.
"""
chord_length(l::Real, L::Real) = log(2L / π * sin(π * l / L))

"""
    central_charge_profile(S; L, cuts=1:L-1, skip=0) -> (; c, c_err, fit)

Central charge from one ground state: fit the entropies S[l] of the cuts
`cuts` against `chord_length(l, L)`. `skip` drops that many cuts at each end,
where the formula (a long-distance result) is not yet accurate.
"""
function central_charge_profile(S::AbstractVector; L::Integer, cuts=1:L-1, skip::Integer=0)
    sel = [l for l in cuts if skip < l < L - skip]
    fit = linear_fit(chord_length.(sel, L), S[sel])
    return (; c=6fit.slope, c_err=6fit.slope_err, fit)
end
