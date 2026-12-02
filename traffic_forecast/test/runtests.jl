using Test
using Statistics
using TrafficForecast
using TrafficForecast: rand_uniform, rand_index, counter

# GPU checks run only when CUDA.jl loads and finds a working GPU.
const HAVE_GPU = try
    @eval using CUDA
    gpu_available()
catch
    false
end
@info HAVE_GPU ? "GPU tests enabled on $(gpu_name())" : "No functional GPU: GPU tests skipped"

include("test_rng.jl")
include("test_road.jl")
HAVE_GPU && include("test_gpu.jl")
