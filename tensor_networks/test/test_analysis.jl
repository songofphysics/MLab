@testset "fits and scaling collapse" begin
    x = collect(1.0:10)
    f = linear_fit(x, 3 .+ 2 .* x)
    @test f.slope ≈ 2 && f.intercept ≈ 3 && f.slope_err < 1e-10
    @test crossing([0.0, 1, 2], [0.0, 1, 2], [1.0, 1, 1]) ≈ 1
    # synthetic data obeying U_L(g) = F((g - gc)/gc · L^{1/ν}) with ν = 1.3
    g = collect(0.40:0.005:0.60)
    Ls = [20, 30, 40, 60]
    F(x) = 0.4 - 0.25 * tanh(x)
    U = hcat([F.((g .- 0.5) ./ 0.5 .* L^(1 / 1.3)) for L in Ls]...)
    @test collapse_nu(g, U, Ls; range=(0.8, 2.0)).value ≈ 1.3 atol = 0.01
    ΔE = hcat([L^-1.0 .* exp.(0.5 .* ((g .- 0.5) ./ 0.5 .* L)) for L in Ls]...)
    @test collapse_z(g, ΔE, Ls; ν=1.0).value ≈ 1.0 atol = 0.01
    # Calabrese–Cardy: an exact chord-length profile gives back c
    L = 60
    S = [(1.5 / 6) * chord_length(l, L) + 0.7 for l in 1:L-1]
    @test central_charge_profile(S; L).c ≈ 1.5
    @test central_charge_sizes([40, 60, 80], (0.5 / 6) .* log.([40, 60, 80]) .+ 0.4).c ≈ 0.5
end
