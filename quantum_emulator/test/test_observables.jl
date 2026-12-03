@testset "observables" begin
    rng = Xoshiro(4)
    Z = ComplexF64[1 0; 0 -1]

    @testset "magnetisation and ⟨Z_i Z_j⟩ match dense operators" begin
        L, B = 6, 3
        ψ = random_state(L, B; rng)
        M = magnetisation(ψ)
        @test size(M) == (L, B)
        for c in 1:B, i in 1:L
            @test M[i, c] ≈ real(ψ[:, c]' * dense_1q(Z, i, L) * ψ[:, c])
        end
        for (i, j) in ((1, 2), (2, 5), (6, 1))
            zz = zz_expectation(ψ, i, j)
            for c in 1:B
                @test zz[c] ≈ real(ψ[:, c]' * dense_1q(Z, i, L) * dense_1q(Z, j, L) * ψ[:, c])
            end
        end
        @test magnetisation(all_up(L))[:, 1] == ones(L)
        @test magnetisation(all_down(L))[:, 1] == -ones(L)
    end

    @testset "correlation profile C(x) (periodic=$pbc)" for pbc in (true, false)
        L, B = 7, 2
        ψ = random_state(L, B; rng)
        C = correlation_profile(ψ; periodic=pbc)
        for c in 1:B, x in 0:(L - 1)
            pairs = pbc ? [(i, mod1(i + x, L)) for i in 1:L] : [(i, i + x) for i in 1:(L - x)]
            brute = map(pairs) do (i, j)
                v = ψ[:, c]
                zz = real(v' * dense_1q(Z, i, L) * dense_1q(Z, j, L) * v)
                zz - real(v' * dense_1q(Z, i, L) * v) * real(v' * dense_1q(Z, j, L) * v)
            end
            @test C[x + 1, c] ≈ mean(brute) atol = 1e-12
        end
        pbc && @test C[2, :] ≈ C[L, :]                         # C(1) = C(L-1) on a ring
    end

    @testset "general one- and two-qubit expectation values" begin
        L = 5
        ψ = random_state(L, 2; rng)
        O1 = (A = randn(rng, ComplexF64, 2, 2); A + A')
        O2 = (A = randn(rng, ComplexF64, 4, 4); A + A')
        e1 = expect_1q(ψ, O1, 4)
        e2 = expect_2q(ψ, O2, 5, 2)
        for c in 1:2
            @test e1[c] ≈ ψ[:, c]' * dense_1q(O1, 4, L) * ψ[:, c]
            @test e2[c] ≈ ψ[:, c]' * dense_2q(O2, 5, 2, L) * ψ[:, c]
        end
        @test real(expect_1q(ψ, PAULI_Z, 3)) ≈ magnetisation(ψ)[3, :]
    end

    @testset "entanglement entropy" begin
        L = 8
        @test entanglement_entropy(all_up(L)) ≈ [0.0] atol = 1e-12
        # Bell pairs (i, i + L/2) straddle the middle cut: S = (L/2) ln 2. The old
        # notebook, which kept only the last Schmidt value, gets this wrong.
        ψ = all_up(L)
        for i in 1:(L ÷ 2)
            apply_1q!(ψ, HADAMARD, i)
            apply_2q!(ψ, CNOT, i, i + L ÷ 2)
        end
        @test entanglement_entropy(ψ) ≈ [(L ÷ 2) * log(2)]
        @test entanglement_entropy(ψ; cut=1) ≈ [log(2)]
        # random state: compare with a direct SVD, and with the B side for uneven cuts
        φ = random_state(7, 2; rng)
        for cut in (1, 3, 4, 6), c in 1:2
            Λ = svdvals(reshape(φ[:, c], 2^cut, 2^(7 - cut)))
            @test entanglement_entropy(φ; cut)[c] ≈ -sum(abs2.(Λ) .* log.(abs2.(Λ)))
        end
        @test entanglement_entropy(φ; cut=0) == [0.0, 0.0]
    end

    @testset "entropy grows from zero after a quench" begin
        L = 8
        ch = IsingChain(L; hx=0.5)
        ψ = all_up(L)
        st = TrotterStepper(ch, 0.1, ψ)
        S = Float64[]
        for _ in 1:20
            trotter_step!(ψ, st)
            push!(S, entanglement_entropy(ψ)[1])
        end
        @test S[1] > 0
        @test S[end] > 0.1                                  # order 0.1–1, not 1e-5
    end
end

@testset "sampling" begin
    @testset "shot histogram follows the Born rule" begin
        rng = Xoshiro(5)
        L = 4
        ψ = random_state(L, 2; rng)
        N = 200_000
        shots = sample_bitstrings(ψ, N; rng=Xoshiro(6))
        @test size(shots) == (N, 2)
        @test all(0 .<= shots .< 2^L)
        for c in 1:2
            P = abs2.(ψ[:, c])
            freq = [count(==(n), view(shots, :, c)) / N for n in 0:(2^L - 1)]
            @test all(abs.(freq .- P) .< 5 .* sqrt.(P .* (1 .- P) ./ N) .+ 1e-12)
        end
        # same seed, same shots
        @test sample_bitstrings(ψ, 100; rng=Xoshiro(7)) == sample_bitstrings(ψ, 100; rng=Xoshiro(7))
        # a basis state always gives the same outcome
        @test all(==(9), sample_bitstrings(basis_state(L, 9), 50))
    end

    @testset "sample mean of Z is within its error bar" begin
        rng = Xoshiro(8)
        L = 6
        ψ = random_state(L, 3; rng)
        μ, se = sample_magnetisation(sample_bitstrings(ψ, 50_000; rng), L)
        M = magnetisation(ψ)
        @test all(abs.(μ .- M) .< 5 .* se)
        @test all(abs.(se .- sqrt.(1 .- M .^ 2) ./ sqrt(50_000)) .< 2e-4)
    end

    @testset "readout errors bias Z towards +1" begin
        rng = Xoshiro(9)
        L = 5
        ψ = random_state(L, 1; rng)
        shots = sample_bitstrings(ψ, 100_000; rng)
        perr = 0.1
        μ, se = sample_magnetisation(readout_errors!(copy(shots), L, perr; rng), L)
        M = magnetisation(ψ)
        @test all(abs.(μ .- (M .+ perr .* (1 .- M))) .< 5 .* se)   # E[z̃] = M + p_err (1 - M)
        @test all(==(0), readout_errors!(copy(shots), L, 1.0))
        @test readout_errors!(copy(shots), L, 0.0) == shots
    end
end

@testset "exact spectrum (momentum-zero sector)" begin
    @testset "sector size and spectrum (L=$L)" for L in (4, 6, 8)
        s = MomentumZeroSector(L)
        @test sum(s.orbit) == 2^L                          # every string in exactly one orbit
        Hs = sector_hamiltonian(s, 1.0, 0.4, 0.2)
        @test issymmetric(Matrix(Hs))
        Efull = eigvals(Hermitian(dense_ising(L, 1.0, 0.4, 0.2)))
        Es = eigvals(Hs)
        @test all(any(abs.(Efull .- e) .< 1e-9) for e in Es)   # sector energies ⊂ full spectrum
        @test minimum(Es) ≈ minimum(Efull)                 # ground state has momentum zero
    end

    @testset "exact M(t) agrees with time evolution (initial=$init)" for init in (:up, :down)
        L = 8
        ψ0 = init === :up ? all_up(L) : all_down(L)
        spec = QuenchSpectrum(L, 1.0, 0.25, 0.3; initial=init === :up ? 0 : 2^L - 1)
        ts = [0.0, 0.7, 3.0, 12.5]
        Mex = exact_magnetisation(spec, ts)
        ch = IsingChain(L; hx=0.25, hz=0.3)
        for (k, t) in enumerate(ts)
            @test magnetisation(evolve_exact(ψ0, ch, t))[1, 1] ≈ Mex[k] atol = 1e-10
        end
    end

    @testset "power spectrum finds a known frequency" begin
        t = collect(range(0, 200; length=4001))
        y = 0.3 .+ 0.1 .* cos.(1.3 .* t) .+ 0.02 .* cos.(2.1 .* t)
        ω = collect(range(0.05, 3; length=3000))
        pk = find_peaks(ω, power_spectrum(t, y, ω); n=2)
        @test pk ≈ [1.3, 2.1] atol = 2e-3
    end
end
