using Test
using LinearAlgebra
using Random
using Statistics
using QuantumEmulator

# GPU checks run only when CUDA.jl loads and finds a working GPU.
const HAVE_GPU = try
    @eval using CUDA
    gpu_available()
catch
    false
end
@info HAVE_GPU ? "GPU tests enabled on $(gpu_name())" : "No functional GPU: GPU tests skipped"

include("reference.jl")
include("test_gates.jl")
include("test_trotter.jl")
include("test_observables.jl")
HAVE_GPU && include("test_gpu.jl")
