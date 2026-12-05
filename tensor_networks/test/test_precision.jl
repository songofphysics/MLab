# Single precision must still give the right physics, if less accurately.
# (scripts/precision_study.jl measures how much less.)
using ITensors, ITensorMPS

@testset "Float32 DMRG (CPU)" begin
    L, g = 20, 0.5
    s = tfim_sites(L)
    set = DMRGSettings(maxdim=[10, 20, 40], cutoff=1e-7, nsweeps=20, energy_tol=1e-6)
    H32 = with_eltype(Float32, tfim_mpo(s, g))
    ψ32 = with_eltype(Float32, tfim_product_state(s, :even))
    r = ground_state(H32, ψ32, set)
    @test eltype(r.psi[L÷2]) == Float32
    @test r.energy ≈ tfim_free_fermion(L, g).energy rtol = 1e-5
    @test entanglement_entropy(r.psi, L ÷ 2) ≈ tfim_entropy_profile(L, g)[L÷2] atol = 1e-3
end
