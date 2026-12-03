@testset "gates" begin
    rng = Xoshiro(1)

    @testset "conventions" begin
        @test nqubits(zeros(ComplexF64, 16, 3)) == 4
        @test_throws ArgumentError nqubits(zeros(ComplexF64, 6, 1))
        ψ = product_state([1, 0, 0])           # qubit 1 down → n = 1
        @test ψ[2, 1] == 1 && sum(abs2, ψ) == 1
        @test all_down(3)[8, 1] == 1
        @test all_up(3)[1, 1] == 1
    end

    @testset "standard gates" begin
        @test rx(π) ≈ -im * PAULI_X
        @test ry(π) ≈ -im * PAULI_Y
        @test rz(π) ≈ -im * PAULI_Z
        θ = 0.37
        @test rzz(θ) ≈ exp(-im * θ / 2 * kron(PAULI_Z, PAULI_Z))
        @test rx(θ) ≈ exp(-im * θ / 2 * PAULI_X)
    end

    @testset "one-qubit gate on qubit $q of $L" for L in (1, 3, 6), q in 1:L
        U = random_unitary(2; rng)
        ψ = random_state(L, 2; rng)
        φ = apply_1q!(copy(ψ), U, q)
        @test φ ≈ dense_1q(U, q, L) * ψ
    end

    @testset "one gate per column" begin
        L, B = 5, 4
        Us = cat((random_unitary(2; rng) for _ in 1:B)...; dims=3)
        ψ = random_state(L, B; rng)
        φ = apply_1q!(copy(ψ), Us, 3)
        for c in 1:B
            @test φ[:, c] ≈ dense_1q(Us[:, :, c], 3, L) * ψ[:, c]
        end
        @test_throws DimensionMismatch apply_1q!(copy(ψ), Us[:, :, 1:2], 3)
    end

    @testset "two-qubit gate on qubits ($i, $j) of $L" for L in (2, 4), i in 1:L, j in 1:L
        i == j && continue
        U = random_unitary(4; rng)
        ψ = random_state(L, 2; rng)
        φ = apply_2q!(copy(ψ), U, i, j)
        @test φ ≈ dense_2q(U, i, j, L) * ψ
    end

    @testset "two-qubit gate agrees with kron for neighbours" begin
        # qubit 2 is the more significant of (2, 1), so U on (2, 1) is kron(1, …, 1, U)
        L = 4
        U = random_unitary(4; rng)
        ψ = random_state(L, 1; rng)
        @test apply_2q!(copy(ψ), U, 2, 1) ≈ kron(I2, I2, U) * ψ
    end

    @testset "CNOT truth table" begin
        for bc in 0:1, bt in 0:1
            ψ = product_state([0, bt, 0, bc])           # control qubit 4, target 2
            apply_2q!(ψ, CNOT, 4, 2)
            @test ψ ≈ product_state([0, bt ⊻ bc, 0, bc])
        end
    end

    @testset "Bell state is maximally entangled" begin
        ψ = all_up(2)
        apply_1q!(ψ, HADAMARD, 1)
        apply_2q!(ψ, CNOT, 1, 2)
        @test ψ[:, 1] ≈ [1, 0, 0, 1] / sqrt(2)
    end

    @testset "unitarity: norms are kept" begin
        ψ = random_state(8, 3; rng)
        for q in 1:8
            apply_1q!(ψ, random_unitary(2; rng), q)
            apply_2q!(ψ, random_unitary(4; rng), q, mod1(q + 3, 8))
        end
        @test norms(ψ) ≈ ones(3)
    end
end
