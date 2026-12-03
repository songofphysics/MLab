# CPU (Float64) and GPU runs agree: exactly in structure, to Float32 rounding in value.
@testset "GPU" begin
    rng = Xoshiro(3)
    @testset "gates on the GPU" begin
        L = 9
        ψ = random_state(L, 3; rng)
        U1, U2 = random_unitary(2; rng), random_unitary(4; rng)
        c = apply_2q!(apply_1q!(copy(ψ), U1, 4), U2, 7, 2)
        g = apply_2q!(apply_1q!(on_device(ComplexF32.(ψ), :gpu), U1, 4), U2, 7, 2)
        @test g isa CUDA.CuArray
        @test maximum(abs, to_host(g) .- c) < 1e-5
    end
    @testset "Trotter evolution on the GPU ($scheme)" for scheme in (:fused, :gates)
        L = 12
        ch = IsingChain(L; J=1.0, hx=[0.25, 0.5, 0.2], hz=[0.0, 0.0, 0.3])
        c = all_up(L; batch=3)
        c32 = all_up(L; batch=3, T=Float32)
        g = all_up(L; batch=3, device=:gpu)
        for ψ in (c, c32, g)
            evolve!(ψ, TrotterStepper(ch, 0.1, ψ; scheme), 250)
        end
        # Same precision on both devices: only the order of roundings differs.
        @test maximum(abs, to_host(g) .- c32) < 2e-5
        # Against Float64 (evolve! removes the Float32 norm drift; about 1.5e-5 is left)
        @test maximum(abs, to_host(g) .- c) < 5e-5
    end
    @testset "Chebyshev reference on the GPU" begin
        L = 10
        ch = IsingChain(L; hx=0.5, hz=0.3)
        c = evolve_exact(all_up(L), ch, 3.0)
        g = evolve_exact(on_device(all_up(L), :gpu), ch, 3.0)   # Float64 on the GPU: slow but exact
        @test maximum(abs, to_host(g) .- c) < 1e-10
    end
end

@testset "GPU observables" begin
    rng = Xoshiro(10)
    L = 12
    ch = IsingChain(L; hx=[0.25, 0.5], hz=[0.0, 0.3])
    c = all_up(L; batch=2)
    c32 = all_up(L; batch=2, T=Float32)
    g = all_up(L; batch=2, device=:gpu)
    for ψ in (c, c32, g)
        evolve!(ψ, TrotterStepper(ch, 0.1, ψ), 100)
    end
    # entry by entry (≈ on matrices compares the norm over all entries)
    maxdiff(a, b) = maximum(abs, a .- b)
    for f in (magnetisation, correlation_profile, ψ -> correlation_profile(ψ; periodic=false))
        @test maxdiff(f(g), f(c32)) < 2e-5
        @test maxdiff(f(g), f(c)) < 2e-5
    end
    @test real(expect_1q(g, PAULI_X, 3)) ≈ real(expect_1q(c, PAULI_X, 3)) atol = 1e-4
    @test entanglement_entropy(g) ≈ entanglement_entropy(c) atol = 1e-4
    # same Float32 amplitudes on both sides, so the same shots for the same seed
    @test sample_bitstrings(g, 1000; rng=Xoshiro(11)) == sample_bitstrings(to_host(g), 1000; rng=Xoshiro(11))
end
