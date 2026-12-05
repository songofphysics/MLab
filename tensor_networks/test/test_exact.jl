# The exact references must agree with brute-force diagonalisation.
using LinearAlgebra

# Entropy of the cut after site l of a dense state (site 1 = fastest index).
function dense_entropy(ψ, l, d, L)
    s = svdvals(reshape(ψ, d^l, d^(L - l)))
    return shannon(s .^ 2)
end

@testset "free fermions = exact diagonalisation (TFIM)" begin
    L = 8
    for g in (0.0, 0.2, 0.5, 0.8, 1.3)
        F = eigen(Symmetric(tfim_dense(L, g)))
        ff = tfim_free_fermion(L, g)
        @test ff.energy ≈ F.values[1] atol = 1e-10
        @test ff.gap ≈ F.values[2] - F.values[1] atol = 1e-10
        if g > 0            # at g = 0 the ground state is degenerate
            S = tfim_entropy_profile(L, g)
            @test S ≈ [dense_entropy(F.vectors[:, 1], l, 2, L) for l in 1:L-1] atol = 1e-8
        end
    end
    # critical point of the infinite chain: the gap closes like 1/L
    @test tfim_free_fermion(200, 0.5).gap < 0.01
    @test tfim_free_fermion(200, 0.8).gap ≈ 0.3 atol = 1e-3    # bulk gap g - 1/2, up to finite-size corrections
end

@testset "AKLT energy (exact diagonalisation)" begin
    for L in (4, 6)
        E = eigvals(Symmetric(blbq_dense(L, θ_AKLT)))
        @test E[1] ≈ aklt_energy(L) atol = 1e-10
        @test E[4] - E[1] < 0.2                 # four nearly degenerate edge states
    end
end
