# The GPU must reproduce the CPU: Float64 to near machine precision, Float32
# to single-precision accuracy.
using ITensors, ITensorMPS, LinearAlgebra, Random

@testset "GPU" begin
    @info "GPU: $(gpu_name())"
    @test select_device(:gpu) === :gpu
    @test select_device(:auto; maxdim=1024) === :gpu
    @test select_device(:auto; maxdim=16) === :cpu

    # warm-up decomposition: cuSOLVER SVDs
    c = random_state(12; rng=Xoshiro(5))
    ref = mps_decomposition(c, 12)
    for T in (ComplexF64, ComplexF32)
        g = mps_decomposition(on_device(with_eltype(T, c), :gpu), 12)
        # cuSOLVER's single-precision U is orthogonal only to ~1e-4 (GTX 1050),
        # so the norm drifts along the 11 successive SVDs (up to 6e-5 at the
        # last cut); the shape of each spectrum still matches to ~1e-6.
        tol = T == ComplexF64 ? 1e-10 : 1e-4
        @test all(isapprox(Float64.(g.schmidt[l]), ref.schmidt[l]; atol=tol) for l in 1:11)
    end

    # DMRG on the GPU, TFIM with parity sectors
    L, gfield = 24, 0.5
    s = tfim_sites(L)
    set = DMRGSettings(maxdim=[10, 20, 40, 80], cutoff=1e-10, nsweeps=20, energy_tol=1e-10)
    exact = tfim_free_fermion(L, gfield)
    for (T, tol) in ((Float64, 1e-8), (Float32, 1e-4))
        H = on_device(with_eltype(T, tfim_mpo(s, gfield)), :gpu)
        ψ = on_device(with_eltype(T, tfim_product_state(s, :even)), :gpu)
        r = ground_state(H, ψ, set)
        @test r.energy ≈ exact.energy rtol = tol
        ψcpu = on_device(r.psi, :cpu)
        @test entanglement_entropy(ψcpu, L ÷ 2) ≈ tfim_entropy_profile(L, gfield)[L÷2] atol = 100tol
        m = moments(ψcpu, magnetisation_mpo(s, TFIM_ORDER_OP))
        @test 0 < m.M2 < 0.25
    end

    # spin-1 chain at the AKLT point
    L = 20
    s = blbq_sites(L)
    H = on_device(blbq_mpo(s, θ_AKLT), :gpu)
    r = ground_state(H, on_device(blbq_product_state(s), :gpu), set)
    @test r.energy ≈ aklt_energy(L) atol = 1e-8
end
