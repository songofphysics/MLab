@testset "Ising chain and Trotter circuit" begin
    rng = Xoshiro(2)

    @testset "matrix-free H matches the dense H (L=$L, periodic=$pbc)" for L in (2, 3, 5), pbc in (true, false)
        ch = IsingChain(L; J=[1.0, 0.7], hx=[0.5, 0.2], hz=[0.0, 0.3], periodic=pbc)
        ψ = random_state(L, 2; rng)
        out = similar(ψ)
        apply_hamiltonian!(out, ψ, ch)
        for c in 1:2
            H = dense_ising(L, ch.J[c], ch.hx[c], ch.hz[c]; periodic=pbc)
            @test out[:, c] ≈ H * ψ[:, c]
            @test opnorm(H) <= spectral_radius_bound(ch) + 1e-12
        end
    end

    @testset "Chebyshev evolution is exact (t=$t)" for t in (0.3, 5.0, 25.0)
        L = 6
        ch = IsingChain(L; J=1.0, hx=[0.25, 0.5, 0.2], hz=[0.0, 0.0, 0.3])
        ψ0 = all_up(L; batch=3)
        ψt = evolve_exact(ψ0, ch, t)
        for c in 1:3
            U = exp(-im * t * dense_ising(L, ch.J[c], ch.hx[c], ch.hz[c]))
            @test ψt[:, c] ≈ U * ψ0[:, c] atol = 1e-11
        end
    end

    @testset "one Trotter step equals the product of exponentials (periodic=$pbc)" for pbc in (true, false)
        L, Δt = 5, 0.13
        ch = IsingChain(L; J=1.0, hx=0.6, hz=0.35, periodic=pbc)
        ψ = random_state(L, 1; rng)
        Hfull = dense_ising(L, 1.0, 0.6, 0.35; periodic=pbc)
        B = dense_ising(L, 0.0, 0.6, 0.0)
        A = Hfull - B
        expected = exp(-im * Δt / 2 * B) * exp(-im * Δt * A) * exp(-im * Δt / 2 * B) * ψ
        for scheme in (:fused, :gates)
            st = TrotterStepper(ch, Δt, ψ; scheme)
            @test trotter_step!(copy(ψ), st) ≈ expected
        end
    end

    @testset "fused and gate circuits agree (L=$L)" for L in (2, 3, 7)
        ch = IsingChain(L; J=[1.0, -0.4], hx=[0.5, 0.9], hz=[0.2, -0.1])
        ψ = random_state(L, 2; rng)
        a = evolve!(copy(ψ), TrotterStepper(ch, 0.1, ψ; scheme=:fused), 20)
        b = evolve!(copy(ψ), TrotterStepper(ch, 0.1, ψ; scheme=:gates), 20)
        @test a ≈ b
    end

    @testset "merged half-steps give the same state" begin
        L = 6
        ch = IsingChain(L; hx=0.5, hz=0.3)
        ψ = all_up(L)
        st = TrotterStepper(ch, 0.1, ψ)
        a = copy(ψ)
        for _ in 1:37
            trotter_step!(a, st)
        end
        @test evolve!(copy(ψ), st, 37) ≈ a
        @test norms(a) ≈ [1.0]
    end

    @testset "Trotter error falls as Δt² (second order)" begin
        # state error at fixed t: ‖ψ_Trotter - ψ_exact‖ ∝ Δt², so halving Δt quarters it
        L, t = 8, 2.0
        ch = IsingChain(L; J=1.0, hx=0.5, hz=0.3)
        ψ0 = all_up(L)
        exact = evolve_exact(ψ0, ch, t)
        errs = map((0.1, 0.05, 0.025)) do Δt
            ψ = evolve!(copy(ψ0), TrotterStepper(ch, Δt, ψ0), round(Int, t / Δt))
            norm(ψ - exact)
        end
        @test 3.6 < errs[1] / errs[2] < 4.4
        @test 3.6 < errs[2] / errs[3] < 4.4
    end

    @testset "h_x = 0: the all-up state only picks up a phase" begin
        L = 6
        ch = IsingChain(L; J=1.0, hx=0.0, hz=0.4)
        ψ = all_up(L)
        evolve!(ψ, TrotterStepper(ch, 0.1, ψ), 50)
        E0 = -1.0 * L - 0.4 * L
        @test ψ[1, 1] ≈ cis(-E0 * 5.0)
    end

    @testset "Float32 tracks Float64" begin
        L = 10
        ch = IsingChain(L; J=1.0, hx=[0.25, 0.5], hz=[0.0, 0.3])
        ψ64 = all_up(L; batch=2)
        ψ32 = all_up(L; batch=2, T=Float32)
        evolve!(ψ64, TrotterStepper(ch, 0.1, ψ64), 250)
        evolve!(ψ32, TrotterStepper(ch, 0.1, ψ32), 250)
        @test eltype(ψ32) == ComplexF32
        @test maximum(abs, ψ32 .- ψ64) < 5e-5
        @test all(abs.(norms(ψ32) .- 1) .< 1e-6)
        # many short calls, as in the scripts: the norm must not drift
        st = TrotterStepper(ch, 0.05, ψ32)
        for _ in 1:2000
            evolve!(ψ32, st, 2)
        end
        @test all(abs.(norms(ψ32) .- 1) .< 1e-6)
        # a state that is not normalised keeps its own norm
        φ = 2 .* all_up(L; batch=2, T=Float32)
        evolve!(φ, TrotterStepper(ch, 0.1, φ), 250)
        @test all(abs.(norms(φ) .- 2) .< 1e-5)
    end
end
