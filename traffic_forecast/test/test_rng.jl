@testset "counter-based RNG" begin
    seed = UInt64(42)
    u = [rand_uniform(seed, 1, counter(t, k)) for t in 1:200, k in 1:500]
    @test all(0 .<= u .< 1)
    @test eltype(u) == Float32
    @test abs(mean(u) - 0.5) < 0.005           # 10^5 draws: σ(mean) ≈ 0.0009
    @test abs(var(u) - 1 / 12) < 0.002
    # same inputs, same number; different stream or seed, different numbers
    @test rand_uniform(seed, 3, counter(7, 9)) == rand_uniform(seed, 3, counter(7, 9))
    @test rand_uniform(seed, 3, counter(7, 9)) != rand_uniform(seed, 4, counter(7, 9))
    @test rand_uniform(seed, 3, counter(7, 9)) != rand_uniform(seed + 1, 3, counter(7, 9))
    # neighbouring streams are uncorrelated
    a = [rand_uniform(seed, 1, counter(1, k)) for k in 1:20_000]
    b = [rand_uniform(seed, 2, counter(1, k)) for k in 1:20_000]
    @test abs(cor(a, b)) < 0.03
    # integers are uniform on 1:n
    idx = [rand_index(seed, 5, counter(1, k), 7) for k in 1:70_000]
    @test extrema(idx) == (1, 7)
    @test all(abs.([count(==(i), idx) for i in 1:7] ./ 10_000 .- 1) .< 0.05)
end

@testset "device selection" begin
    @test select_device(:cpu) === :cpu
    @test select_device("CPU") === :cpu
    @test select_device(:auto; work=10) === :cpu
    @test_throws ArgumentError select_device(:tpu)
    gpu_available() || @test_throws ErrorException select_device(:gpu)
end

# The CUDA extension registers an adaptor; without a GPU, stand in a plain
# array type for it (types and functions must both work) and check the
# :gpu code path end to end on the CPU.
@testset "GPU adaptor wiring (emulated)" begin
    if !gpu_available()
        TF = TrafficForecast
        for adaptor in (Array, A -> copy(A))
            TF._GPU_ADAPTOR[] = adaptor
            try
                @test gpu_available() && select_device(:gpu) === :gpu
                b = RoadBatch(64; model=NaSch(vmax=5, p=0.2), density=0.3, device=:gpu)
                run!(b, 10); run!(b, 10, RandomSequential())
                @test car_count(b) == [19]
            finally
                TF._GPU_ADAPTOR[] = nothing
            end
        end
    end
end
