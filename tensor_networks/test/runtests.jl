using Test
using TensorNets

# The GPU tests run only when CUDA.jl loads and finds a working GPU.
const HAVE_GPU = try
    @eval using CUDA
    Base.invokelatest(gpu_available)
catch
    false
end

@testset "TensorNets" begin
    include("test_exact.jl")
    include("test_random_state.jl")
    include("test_models.jl")
    include("test_analysis.jl")
    include("test_precision.jl")
    HAVE_GPU ? include("test_gpu.jl") : @info "No working GPU: skipping test_gpu.jl"
end
