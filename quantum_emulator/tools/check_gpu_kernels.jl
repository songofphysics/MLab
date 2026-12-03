# Check that the GPU kernels compile for CUDA (sm_61, GTX 10xx) WITHOUT needing a GPU.
#
# Compiles every kernel to LLVM IR with GPUCompiler and runs its IR validation,
# which catches code that cannot run on a GPU (for example a checked integer
# conversion that may throw, or a call that allocates). Useful on machines
# without an NVIDIA GPU, and before a long GPU run.
#
# Run from the quantum_emulator folder (GPUCompiler and KernelAbstractions go
# into a throw-away environment, so the scripts environment is not changed):
#     julia --project=tools/irenv -e 'using Pkg; Pkg.add(["GPUCompiler", "KernelAbstractions"])'
#     JULIA_LOAD_PATH="@:tools/irenv:@stdlib" julia --project=scripts tools/check_gpu_kernels.jl
# On Windows use `;` instead of `:` in JULIA_LOAD_PATH. The argument types below
# must match what src/ passes to the kernels; update them if those change.
using CUDA, QuantumEmulator, GPUCompiler, KernelAbstractions
const KA = KernelAbstractions
const QE = QuantumEmulator
target = GPUCompiler.PTXCompilerTarget(cap=v"6.1", ptx=v"7.8")
params = CUDA.CUDACompilerParams(cap=v"6.1", ptx=v"7.8")
cfg = GPUCompiler.CompilerConfig(target, params; kernel=true, always_inline=true)
D(T, N) = CuDeviceArray{T,N,1}
function meta(N)
    CI = CartesianIndices{N, NTuple{N, Base.OneTo{Int64}}}
    KA.CompilerMetadata{KA.NDIteration.DynamicSize, KA.NDIteration.DynamicCheck, Nothing, CI,
        KA.NDIteration.NDRange{N, KA.NDIteration.DynamicSize, KA.NDIteration.DynamicSize, CI, CI}}
end
failures = 0
function check(f, tt)
    mi = GPUCompiler.methodinstance(typeof(f), tt)
    job = GPUCompiler.CompilerJob(mi, cfg)
    try
        GPUCompiler.JuliaContext() do ctx
            GPUCompiler.compile(:llvm, job; validate=true)
        end
        println("OK   ", nameof(f), "  ", tt.parameters[2:end])
    catch e
        global failures += 1
        println("FAIL ", nameof(f)); showerror(stdout, e); println()
    end
end
for T in (Float32, Float64)
    C = Complex{T}
    check(QE.gpu__apply_1q_kernel!, Tuple{meta(2), D(C, 2), D(C, 3), Int64})
    check(QE.gpu__apply_2q_kernel!, Tuple{meta(2), D(C, 2), D(C, 3), Int64, Int64})
    check(QE.gpu__diag_phase_kernel!, Tuple{meta(2), D(C, 2), D(T, 1), D(T, 1), T, Int64, Bool})
    check(QE.gpu__hamiltonian_kernel!, Tuple{meta(2), D(C, 2), D(C, 2), D(T, 1), D(T, 1), D(T, 1), Int64, Bool, T, T})
    check(QE.gpu__weigh_kernel!, Tuple{meta(2), D(T, 2), D(C, 2), Int64, Int64, Int64, Int64})
end
check(QE.gpu__search_kernel!, Tuple{meta(2), D(Int64, 2), D(Float64, 2), D(Float64, 2)})
println(failures == 0 ? "all kernels compile for sm_61" : "$failures kernel(s) failed")
