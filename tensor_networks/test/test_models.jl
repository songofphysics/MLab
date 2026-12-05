# DMRG against the exact results, for both chains.
using ITensors, ITensorMPS, LinearAlgebra, Random

const SET = DMRGSettings(maxdim=[10, 20, 40, 80], cutoff=1e-12, nsweeps=20, energy_tol=1e-12)

@testset "TFIM: DMRG = free fermions" begin
    Random.seed!(3)
    L = 20
    for g in (0.3, 0.5, 0.7)
        s = tfim_sites(L)
        H = tfim_mpo(s, g)
        even = ground_state(H, tfim_product_state(s, :even), SET)
        odd = ground_state(H, tfim_product_state(s, :odd), SET)
        ff = tfim_free_fermion(L, g)
        @test min(even.energy, odd.energy) ≈ ff.energy atol = 1e-9
        @test abs(odd.energy - even.energy) ≈ ff.gap atol = 1e-7
        @test entanglement_profile(even.psi) ≈ tfim_entropy_profile(L, g) atol = 1e-6
        @test abs(energy_variance(H, even.psi)) < 1e-8
    end
end

@testset "TFIM: excited state by orthogonality = parity gap" begin
    L, g = 16, 0.6
    s = tfim_sites(L; conserve_qns=false)
    H = tfim_mpo(s, g)
    gs = ground_state(H, random_mps(s; linkdims=4), SET)
    ex = ground_state(H, random_mps(s; linkdims=4), SET; ortho=[gs.psi], weight=10.0)
    @test ex.energy - gs.energy ≈ tfim_free_fermion(L, g).gap atol = 1e-6
end

@testset "TFIM: ⟨M²⟩ and ⟨M⁴⟩ = exact diagonalisation" begin
    L = 8
    Mz = sum(TensorNets.site_op(TensorNets._Sz_half, i, L) for i in 1:L) / L
    for g in (0.2, 0.5, 0.9)
        v = eigen(Symmetric(tfim_dense(L, g))).vectors[:, 1]
        exact2, exact4 = dot(v, Mz^2 * v), dot(v, Mz^4 * v)
        s = tfim_sites(L)
        r = ground_state(tfim_mpo(s, g), tfim_product_state(s, :even), SET)
        m = moments(r.psi, magnetisation_mpo(s, TFIM_ORDER_OP))
        @test m.M2 ≈ exact2 atol = 1e-7
        @test m.M4 ≈ exact4 atol = 1e-7
    end
    @test binder(1 / 4, 1 / 16) ≈ 2 / 3          # perfectly ordered: M = ±1/2
end

@testset "spin-1 chain: DMRG = exact diagonalisation" begin
    L = 6
    for θ in (-π / 2, -π / 4, 0.0, θ_AKLT, 0.4)
        E = eigvals(Symmetric(blbq_dense(L, θ)))[1]
        s = blbq_sites(L)
        r = ground_state(blbq_mpo(s, θ), blbq_product_state(s), SET)
        # the Sz = 0 sector holds the ground state for these θ
        @test r.energy ≈ E atol = 1e-9
        s0 = blbq_sites(L; conserve_qns=false)
        r0 = ground_state(blbq_mpo(s0, θ), random_mps(s0; linkdims=4), SET)
        @test r0.energy ≈ E atol = 1e-9
    end
end

@testset "AKLT: exact MPS and DMRG" begin
    L = 30
    s = blbq_sites(L; conserve_qns=false)
    H = blbq_mpo(s, θ_AKLT)
    for (a, b) in ((1, 1), (1, 2), (2, 1), (2, 2))
        ψ = aklt_mps(s; left=a, right=b)
        @test maxlinkdim(ψ) == 2
        @test real(inner(ψ', H, ψ)) ≈ aklt_energy(L) atol = 1e-10
    end
    ψ = aklt_mps(s)
    for (i, j) in bulk_pairs(L, (4, 10, 20))
        @test string_correlator(ψ, i, j) ≈ AKLT_STRING_ORDER atol = 1e-10
    end
    # DMRG finds the same energy, bond dimension 2 in the bulk, and the string order
    sq = blbq_sites(L)
    r = ground_state(blbq_mpo(sq, θ_AKLT), blbq_product_state(sq), SET)
    @test r.energy ≈ aklt_energy(L) atol = 1e-8
    @test string_correlator(r.psi, bulk_pairs(L, (16,))[1]...) ≈ AKLT_STRING_ORDER atol = 1e-6
    @test sort(schmidt_probabilities(r.psi, L ÷ 2))[end-1:end] ≈ [0.5, 0.5] atol = 1e-6
end

@testset "parameter scan with warm starts" begin
    L = 16
    s = tfim_sites(L)
    gs = collect(0.3:0.1:0.7)
    res = scan(g -> tfim_mpo(s, g), gs, () -> tfim_product_state(s, :even), SET; threads=2)
    @test [r.energy for r in res] ≈ [tfim_free_fermion(L, g).energy for g in gs] atol = 1e-9
end
