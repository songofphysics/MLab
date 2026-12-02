# Counter-based random numbers.
#
# A GPU runs thousands of threads at once, and they cannot share one random
# number generator. Instead of giving every thread its own generator state, we
# use a *counter-based* generator: a random number is a hash of a few integers
#
#     u = hash(seed, stream, counter)
#
# where `stream` is the replica (lattice) index and `counter` encodes the time
# step and a slot within that step (which car or site, which draw). The hash is
# the SplitMix64 finaliser, a well-tested 64-bit mixing function.
#
# Two useful consequences:
#   1. Results do not depend on how work is split into threads. The CPU and the
#      GPU produce *bit-identical* trajectories for the same seed (tested).
#   2. Two threads can compute the same random number without talking to each
#      other. The open-boundary parallel update uses this: the thread for site
#      i and the thread for site i+1 both need the hop decision of site i.

const GOLDEN = 0x9e3779b97f4a7c15

@inline function mix64(z::UInt64)
    z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
    return z ⊻ (z >> 31)
end

"""
    counter(t, slot)

Pack a time step `t` and a slot index `slot` (both < 2^32) into one 64-bit counter.
"""
@inline counter(t, slot) = (UInt64(t) << 32) | UInt64(slot)

"""
    rand_bits(seed, stream, ctr) -> UInt64

64 random bits determined only by the three integers.
"""
@inline function rand_bits(seed::UInt64, stream, ctr::UInt64)
    h = mix64(seed + UInt64(stream) * GOLDEN)
    return mix64(h ⊻ (ctr * 0xd1b54a32d192ed03 + GOLDEN))
end

"""
    rand_uniform(seed, stream, ctr) -> Float32 in [0, 1)

Uses the top 24 bits, which is exactly the precision of a Float32 in [0, 1).
"""
@inline rand_uniform(seed::UInt64, stream, ctr::UInt64) = Float32(rand_bits(seed, stream, ctr) >> 40) * 5.9604645f-8  # 2^-24

"""
    rand_index(seed, stream, ctr, n) -> Int32 in 1:n

Lemire's multiply-shift method on 32 random bits (bias below 2^-32 * n, negligible here).
"""
@inline function rand_index(seed::UInt64, stream, ctr::UInt64, n)
    b = rand_bits(seed, stream, ctr) >> 32
    return ((b * UInt64(n)) >> 32) % Int32 + Int32(1)     # `% Int32` truncates without a check (GPU kernels cannot throw)
end
