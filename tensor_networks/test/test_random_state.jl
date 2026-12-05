using LinearAlgebra, Random

# Contract an MPS from `mps_decomposition` back into a vector.
function contract_back(tensors, d)
    v = reshape(tensors[1], d, :)                   # (s₁, χ₁)
    for A in tensors[2:end]
        χ = size(A, 1)
        v = reshape(reshape(v, :, χ) * reshape(A, χ, :), :)   # append the next site
    end
    return v
end

@testset "random state → MPS" begin
    rng = Xoshiro(1)
    L, d = 9, 2
    c = random_state(L; d, rng)
    @test norm(c) ≈ 1
    mps = mps_decomposition(c, L; d)
    @test contract_back(mps.tensors, d) ≈ c
    # left-orthogonal tensors
    for A in mps.tensors[1:end-1]
        M = reshape(A, :, size(A, 3))
        @test M' * M ≈ I
    end
    # Schmidt values agree with a direct SVD of each cut
    for l in 1:L-1
        @test mps.schmidt[l] ≈ svdvals(reshape(c, d^l, d^(L - l)))
    end
    # largest possible bond dimension d^min(l, L-l)
    @test [length(s) for s in mps.schmidt] == [d^min(l, L - l) for l in 1:L-1]
end

@testset "Page curve" begin
    rng = Xoshiro(2)
    L = 12
    S = zeros(L - 1)
    n = 40
    for _ in 1:n
        mps = mps_decomposition(random_state(L; rng), L)
        S .+= vn_entropy.(mps.schmidt) ./ n
    end
    page = [page_entropy(2^l, 2^(L - l)) for l in 1:L-1]
    @test maximum(abs.(S .- page)) < 0.02
    @test page_entropy(2, 2) ≈ 1 / 3 + 1 / 4 - 1 / 4     # Σ_{k=3}^{4} 1/k - 1/4
    x, s = marchenko_pastur_ranked(64, 64)
    @test issorted(s; rev=true) && s[end] ≥ 0
    @test sum(abs2, s) / length(s) * 64 ≈ 1 atol = 0.02     # mean of m s² is 1
end
