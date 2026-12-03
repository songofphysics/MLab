# Signal analysis for the meson spectrum (manual Task 6).

"""
    power_spectrum(t, y, ω; window=:hann, subtract_mean=true) -> Vector

|Ŷ(ω)|² with Ŷ(ω) = Σ_k w_k (y_k - ȳ) e^{iωt_k} Δt, evaluated directly at the
angular frequencies `ω` (any grid, as fine as wanted; a direct sum is cheap for
a few thousand samples and needs no FFT library).

- The mean is subtracted so that the ω = 0 peak does not hide everything else.
- A Hann window w_k = sin²(π k / (N-1)) suppresses the side lobes that a
  finite time series produces, at the cost of slightly wider peaks.

The frequency resolution is about 2π / t_max: two lines closer than that merge.

The old notebook plotted the FFT against `t/250` instead of the angular
frequency ω_k = 2πk / t_max, so its peaks sat at the wrong frequencies.
"""
function power_spectrum(t::AbstractVector, y::AbstractVector, ω::AbstractVector; window::Symbol=:hann,
                        subtract_mean::Bool=true)
    N = length(t)
    length(y) == N || throw(DimensionMismatch("t and y differ in length"))
    w = window === :hann ? [sin(π * (k - 1) / (N - 1))^2 for k in 1:N] :
        window === :none ? ones(N) : throw(ArgumentError("window must be :hann or :none"))
    ỹ = subtract_mean ? y .- sum(w .* y) / sum(w) : collect(float.(y))
    dt = N > 1 ? (t[end] - t[1]) / (N - 1) : 1.0
    return [abs2(sum(w[k] * ỹ[k] * cis(Ω * t[k]) for k in 1:N) * dt) for Ω in ω]
end

"""
    find_peaks(ω, P; n=6, rel=1e-3) -> Vector of ω

The `n` highest local maxima of P(ω) that reach at least `rel` times the
highest, sorted by frequency.
"""
function find_peaks(ω::AbstractVector, P::AbstractVector; n::Integer=6, rel::Real=1e-3)
    idx = [k for k in 2:(length(P) - 1) if P[k] > P[k - 1] && P[k] >= P[k + 1]]
    isempty(idx) && return Float64[]
    Pmax = maximum(P[idx])
    idx = filter(k -> P[k] >= rel * Pmax, idx)
    idx = sort(idx; by=k -> P[k], rev=true)[1:min(n, length(idx))]
    # refine each peak by a parabola through the three grid points around it
    return sort([begin
                     a, b, c = P[k - 1], P[k], P[k + 1]
                     δ = (a - 2b + c) == 0 ? 0.0 : 0.5 * (a - c) / (a - 2b + c)
                     ω[k] + δ * (ω[k + 1] - ω[k])
                 end for k in idx])
end
