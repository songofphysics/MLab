# Check that the GPU kernels compile for CUDA (sm_61, GTX 10xx) WITHOUT needing a GPU.
#
# Compiles both kernels to LLVM IR with GPUCompiler and runs its IR validation,
# which catches code that cannot run on a GPU (for example a checked integer
# conversion such as Int32(x::Int64), which may throw). Useful on machines
# without an NVIDIA GPU, and before a long GPU run.
#
# Run from the traffic_forecast folder (GPUCompiler and KernelAbstractions go
# into a throw-away environment, so the scripts environment is not changed):
#     julia --project=tools/irenv -e 'using Pkg; Pkg.add(["GPUCompiler", "KernelAbstractions"])'
#     JULIA_LOAD_PATH="@:tools/irenv:@stdlib" julia --project=scripts tools/check_gpu_kernels.jl
# On Windows use `;` instead of `:` in JULIA_LOAD_PATH. The argument types below
# must match what road.jl passes to the kernels; update them if those change.
using CUDA, TrafficForecast, GPUCompiler, KernelAbstractions
const KA = KernelAbstractions
TF = TrafficForecast
target = GPUCompiler.PTXCompilerTarget(cap=v"6.1", ptx=v"7.8")
params = CUDA.CUDACompilerParams(cap=v"6.1", ptx=v"7.8")
cfg = GPUCompiler.CompilerConfig(target, params; kernel=true, always_inline=true)
D(T, N) = CuDeviceArray{T,N,1}
function meta(N)
    CI = CartesianIndices{N, NTuple{N, Base.OneTo{Int64}}}
    KA.CompilerMetadata{KA.NDIteration.DynamicSize, KA.NDIteration.DynamicCheck, Nothing, CI,
        KA.NDIteration.NDRange{N, KA.NDIteration.DynamicSize, KA.NDIteration.DynamicSize, CI, CI}}
end
function check(f, tt)
    mi = GPUCompiler.methodinstance(typeof(f), tt)
    job = GPUCompiler.CompilerJob(mi, cfg)
    try
        GPUCompiler.JuliaContext() do ctx
            GPUCompiler.compile(:llvm, job; validate=true)
        end
        println("OK   ", nameof(f))
    catch e
        println("FAIL ", nameof(f)); showerror(stdout, e); println()
    end
end
# argument types as CUDA passes them (see the stack trace from Song's laptop)
check(TF.gpu__sequential_kernel!, Tuple{meta(1), D(Int8,2), D(Int32,2), D(Int64,2), D(Int64,2), D(Int64,1), D(Int64,1),
      D(Int32,1), D(Float32,1), D(Float32,1), D(Float32,1), D(Float32,1), Int32, Bool, UInt64, UInt64, Bool, Int32})
check(TF.gpu__parallel_kernel!, Tuple{meta(2), D(Int8,2), D(Int64,2), D(Int64,2), D(Int64,1), D(Int64,1), D(Int8,2),
      D(Int32,1), D(Float32,1), D(Float32,1), D(Float32,1), D(Float32,1), Int32, Bool, UInt64, UInt64, Bool})
