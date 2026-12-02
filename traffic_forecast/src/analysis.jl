# Measuring the speed of traffic jams.
#
# A jam is a queue of stopped cars. Cars leave it at the front and join it at
# the back, so the jam itself drifts *backwards*, against the traffic. The
# report estimated this speed by drawing a line through a space-time diagram
# by eye. Here we measure it.
#
# Method: mark every stopped car, s(x, t) = 1 if a car with velocity 0 sits on
# site x at time t. If jams move with speed c, a stopped car at (x, t) makes it
# likely that there is a stopped car at (x + c τ, t + τ). So the correlation
#
#     C(Δx) = ⟨ s(x, t) s(x + Δx, t + τ) ⟩ − ⟨s⟩²       (average over x and t)
#
# has a peak at Δx ≈ c τ. We look for the peak among Δx = −τ … 0 (jams can
# move backwards by at most one site per step), refine it between lattice
# sites with a parabola through the three highest points, and return c = Δx*/τ
# in sites per time step. Every road (column) gives its own estimate, so the
# spread over replicas gives an error bar.

"""
    jam_correlation(frames, r; lag=20) -> Vector{Float64}

`C(Δx)` for `Δx = -lag:0` of column `r` of a ring-road recording `frames`
(size `(L, R, T)`, as returned by `run!(b, T; record = true)`).
"""
function jam_correlation(frames::AbstractArray{Int8,3}, r::Integer; lag::Integer=20)
    L, _, T = size(frames)
    T > lag || throw(ArgumentError("the recording must be longer than lag = $lag steps"))
    stopped = view(frames, :, r, :) .== Int8(0)        # (L, T) Bool
    m = mean(stopped)
    C = zeros(lag + 1)
    for (k, dx) in enumerate(-lag:0)
        acc = 0
        @inbounds for t in 1:T-lag, x in 1:L
            acc += stopped[x, t] & stopped[mod1(x + dx, L), t + lag]
        end
        C[k] = acc / (L * (T - lag)) - m^2
    end
    return C
end

"""
    jam_velocity(frames; lag=20) -> Vector{Float64}

Measured jam speed for every column of a ring-road recording, in sites per
time step (negative: jams move backwards). NaN for a column without stopped
cars. See the comment at the top of `src/analysis.jl` for the method.
"""
function jam_velocity(frames::AbstractArray{Int8,3}; lag::Integer=20)
    R = size(frames, 2)
    v = fill(NaN, R)
    Threads.@threads for r in 1:R
        C = jam_correlation(frames, r; lag)
        any(c -> c > 0, C) || continue
        k = argmax(C)
        shift = Float64(k - 1 - lag)                    # Δx of the best lattice point
        if 1 < k < length(C)                            # parabola through k-1, k, k+1
            denom = C[k-1] - 2C[k] + C[k+1]
            denom < 0 && (shift += 0.5 * (C[k-1] - C[k+1]) / denom)
        end
        v[r] = shift / lag
    end
    return v
end
