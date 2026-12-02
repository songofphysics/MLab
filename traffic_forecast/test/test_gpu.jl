# The counter-based RNG makes CPU and GPU runs bit-identical for the same seed.
@testset "CPU and GPU agree exactly: $(scheme_name(s)), $(nameof(typeof(first(bd))))" for s in ALL_SCHEMES,
                                                                                         bd in ([Periodic()], [Open(0.3, 0.6), Open(0.8, 0.2)])
    kw = (model=[ASEP(0.75), NaSch(vmax=5, p=0.2), VDR(vmax=5, p=0.1, p0=0.7)], boundary=bd,
          density=[0.1, 0.4, 0.8], replicas=4, seed=99)
    c = RoadBatch(64; kw..., device=:cpu)
    g = RoadBatch(64; kw..., device=:gpu)
    @test g.road isa CUDA.CuArray
    rc = run!(c, 200, s; burnin=50, record=true)
    rg = run!(g, 200, s; burnin=50, record=true)
    @test rc == rg
    @test current(c) == current(g)
    @test density_profile(c) == density_profile(g)
end
