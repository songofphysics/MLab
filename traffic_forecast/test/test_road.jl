using TrafficForecast: to_host

@testset "models" begin
    @test ASEP(0.75) == NaSch(vmax=1, p=0.25, p0=0.25)          # ASEP is NaSch with vmax = 1
    @test hopping_probability(ASEP(0.75)) ≈ 0.75
    @test VDR(vmax=7, p=0.2, p0=0.8) == NaSch(7, 0.2, 0.8)
    @test sprint(show, ASEP(0.5)) == "ASEP(q = 0.5)"
    @test_throws ArgumentError NaSch(vmax=0)
    @test_throws ArgumentError NaSch(vmax=5, p=1.5)
    @test_throws ArgumentError Open(1.2, 0.5)
    @test scheme_from_name("random") === RandomSequential()
    @test scheme_from_name("backward_sequential") === BackwardSequential()
    @test_throws ArgumentError scheme_from_name("nonsense")
    @test_throws ArgumentError RoadBatch(10; boundary=[Periodic(), Open(0.1, 0.1)])
end

# Invariants checked after every single step. The old notebooks broke them:
# - NaSch: a "ghost car" was copied over the last car (car number not conserved);
# - ASEP_OBC: `temp = container` aliased the array, so in a left-to-right sweep
#   one particle could be carried many sites in one step.
function check_step(b, before, flux_before, entered_before, exited_before, scheme)
    L = length(b)
    after = road_state(b)
    Δflux = vec(sum(to_host(b.flux); dims=1)) .- flux_before
    Δin = to_host(b.entered) .- entered_before
    Δout = to_host(b.exited) .- exited_before
    for r in 1:size(after, 2)
        vmax = b.columns.model[r].vmax
        all(EMPTY .<= after[:, r] .<= vmax) || return "velocity outside 0:vmax in column $r"
        n0 = count(!=(EMPTY), before[:, r]); n1 = count(!=(EMPTY), after[:, r])
        n1 == n0 + Δin[r] - Δout[r] || return "cars created or destroyed in column $r"
        if !(scheme isa RandomSequential)   # every car is updated exactly once
            Δflux[r] <= vmax * n0 || return "a car moved more than vmax sites in column $r"
            if b.boundary isa Periodic
                # each car's stored velocity is the distance it just moved
                sum(Int.(after[after[:, r] .!= EMPTY, r])) == Δflux[r] || return "velocity ≠ distance moved in column $r"
            end
        end
    end
    return nothing
end

snapshot(b) = (road_state(b), vec(sum(to_host(b.flux); dims=1)), to_host(b.entered), to_host(b.exited))

@testset "invariants: $(scheme_name(s)), $(nameof(typeof(first(bd))))" for s in ALL_SCHEMES,
                                                                     bd in ([Periodic()], [Open(0.3, 0.6), Open(0.9, 0.1)])
    models = [ASEP(0.6), ASEP(1.0), NaSch(vmax=5, p=0.3), VDR(vmax=5, p=0.1, p0=0.8)]
    b = RoadBatch(31; model=models, boundary=bd, density=[0.0, 0.1, 0.5, 0.9, 1.0], replicas=2, seed=7)
    failure = nothing
    for _ in 1:120
        snap = snapshot(b)
        step!(b, s)
        failure = check_step(b, snap..., s)
        failure === nothing || break
    end
    @test failure === nothing
end

@testset "ASEP: each particle moves at most one site per step" begin
    # Sequential, left to right — the sweep that went wrong in ASEP_OBC.ipynb.
    b = RoadBatch(50; model=ASEP(1.0), boundary=Open(1.0, 1.0), density=0.3, seed=1)
    ok = true
    for _ in 1:200
        n0 = car_count(b)[1]; f0 = sum(to_host(b.flux)); in0 = to_host(b.entered)[1]
        step!(b, Sequential())
        ok &= sum(to_host(b.flux)) - f0 <= n0       # at most one site per car
        ok &= car_count(b)[1] <= n0 + to_host(b.entered)[1] - in0
    end
    @test ok
end

@testset "edge cases" begin
    b = RoadBatch(20; model=NaSch(vmax=3, p=0.0), density=0.05)      # one car alone reaches vmax
    run!(b, 10)
    @test maximum(road_state(b)) == 3
    b = RoadBatch(20; model=NaSch(vmax=3, p=0.0), density=1.0)        # a full ring cannot move
    run!(b, 10)
    @test current(b) == [0.0]
    b = RoadBatch(10; density=0.5, init=:even)
    @test findall(road_state(b)[:, 1] .!= EMPTY) == [1, 3, 5, 7, 9]
    b = RoadBatch(10; boundary=Open(0.0, 1.0), density=0.0)          # nothing ever enters
    run!(b, 50, Shuffle())
    @test car_count(b) == [0] && current(b) == [0.0]
    @test_throws ErrorException current(RoadBatch(10))
end

@testset "reproducibility" begin
    mk(seed) = RoadBatch(40; model=NaSch(vmax=3, p=0.4), boundary=Open(0.5, 0.5), density=0.2, replicas=3, seed=seed)
    a, b, c = mk(11), mk(11), mk(12)
    run!(a, 100, Shuffle()); run!(b, 100, Shuffle()); run!(c, 100, Shuffle())
    @test road_state(a) == road_state(b)
    @test road_state(a) != road_state(c)
end

# The notebook plotted q ρ(1-ρ) for every scheme instead of measuring the current.
# Here the current is measured and compared with exact results.
@testset "exact results on a ring" begin
    ρs = [0.1, 0.3, 0.5, 0.7, 0.9]

    @testset "parallel ASEP: (1 - √(1 - 4qρ(1-ρ)))/2" begin
        b = RoadBatch(400; model=ASEP.([0.75, 0.5, 0.2]), density=ρs, replicas=8, seed=3)
        run!(b, 3000, Parallel(); burnin=1000)
        s = summarize(b, current(b))
        exact = J_parallel_asep.(s.density, hopping_probability.(s.model))
        @test all(abs.(s.mean .- exact) .< 5 .* s.sem .+ 0.002)      # + finite-ring allowance
        # and clearly not the mean-field curve the notebook compared with
        @test maximum(abs.(s.mean .- J_random_sequential.(s.density, hopping_probability.(s.model)))) > 0.03
    end

    @testset "random sequential: qN(L-N)/(L(L-1))" begin
        b = RoadBatch(100; model=ASEP.([0.75, 0.5]), density=ρs, replicas=8, seed=4)
        run!(b, 3000, RandomSequential(); burnin=500)
        s = summarize(b, current(b))
        exact = J_random_sequential.(s.density, hopping_probability.(s.model); L=100)
        @test all(abs.(s.mean .- exact) .< 5 .* s.sem .+ 1e-3)
    end

    @testset "backward sequential: qρ(1-ρ)/(1-qρ)" begin
        b = RoadBatch(400; model=ASEP.([0.75, 0.5]), density=ρs, replicas=8, seed=5)
        run!(b, 3000, BackwardSequential(); burnin=1000)
        s = summarize(b, current(b))
        exact = J_backward_sequential.(s.density, hopping_probability.(s.model))
        @test all(abs.(s.mean .- exact) .< 5 .* s.sem .+ 0.003)
    end

    @testset "deterministic NaSch: min(vmax ρ, 1 - ρ)" begin
        b = RoadBatch(300; model=NaSch(vmax=5, p=0.0), density=[0.05, 0.1, 0.15, 0.3, 0.6], replicas=2, seed=5)
        run!(b, 500; burnin=2000)
        s = summarize(b, current(b))
        @test all(abs.(s.mean .- J_deterministic_nasch.(s.density, 5)) .< 1e-9)
    end

    @testset "J = ρ ⟨v⟩" begin
        b = RoadBatch(100; model=NaSch(vmax=5, p=0.3), density=[0.2, 0.5], replicas=2)
        run!(b, 200; burnin=50)
        @test current(b) ≈ mean_density(b) .* mean_velocity(b)
        @test mean_density(b) ≈ b.columns.density
    end
end

@testset "exact phase diagram of the open ASEP (random sequential)" begin
    q = 0.95
    bds = [Open(0.1, 0.6), Open(0.3, 0.8), Open(0.6, 0.1), Open(0.8, 0.3), Open(0.9, 0.9), Open(1.0, 0.6)]
    b = RoadBatch(200; model=ASEP(q), boundary=bds, density=0.4, replicas=8, seed=6)
    run!(b, 20_000, RandomSequential(); burnin=5000)
    J = summarize(b, current(b))
    prof = summarize(b, density_profile(b))
    for (g, bd) in enumerate(bds)
        th = asep_open_phase(bd.α, bd.β, q)
        # MC has a 1/L finite-size correction of about +3q/(8L) = 0.002 at L = 200
        @test abs(J.mean[g] - th.current) < 5 * J.sem[g] + 0.003
        @test abs(mean(prof.mean[80:120, g]) - th.density) < 0.02     # bulk density
    end
    @test [asep_open_phase(bd.α, bd.β, q).phase for bd in bds] == [:LD, :LD, :HD, :HD, :MC, :MC]
end

@testset "recording space-time diagrams" begin
    b = RoadBatch(30; model=NaSch(vmax=2, p=0.2), density=0.3, replicas=2)
    rec = run!(b, 25; record=true)
    @test size(rec) == (30, 2, 25)
    @test rec[:, :, end] == road_state(b)
    @test all(count(!=(EMPTY), rec; dims=1) .== 9)
    reset_measurements!(b)
    @test b.tmeas == 0 && sum(to_host(b.flux)) == 0
end

@testset "jam velocity" begin
    # Without dawdling (p = 0) a jam moves back exactly one site per step.
    b = RoadBatch(400; model=NaSch(vmax=5, p=0.0), density=[0.3, 0.5], replicas=2, seed=8)
    run!(b, 1; burnin=1500)
    @test all(abs.(jam_velocity(run!(b, 300; record=true)) .+ 1) .< 1e-6)
    # With dawdling jams are slower, and their speed hardly depends on vmax or density.
    b = RoadBatch(600; model=[NaSch(vmax=5, p=0.2), NaSch(vmax=10, p=0.2), NaSch(vmax=5, p=0.5)],
                  density=[0.2, 0.4], replicas=2, seed=9)
    run!(b, 1; burnin=2000)
    v = summarize(b, jam_velocity(run!(b, 400; record=true))).mean
    @test all(-1 .< v .< 0)
    @test maximum(abs.(v[1:4] .- mean(v[1:4]))) < 0.05      # p = 0.2: vmax 5 and 10, both densities
    @test all(v[5:6] .> v[1:2] .+ 0.2)                      # p = 0.5 is clearly slower
    # a free-flowing road has no stopped cars
    b = RoadBatch(100; model=NaSch(vmax=5, p=0.0), density=0.1, init=:even)
    run!(b, 1; burnin=200)
    @test isnan(only(jam_velocity(run!(b, 50; record=true))))
end
