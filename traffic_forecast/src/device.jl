# Choosing where the simulation runs.
#
# The package itself never depends on CUDA.jl. When the user loads CUDA
# (`using CUDA`) and a working NVIDIA GPU is found, the extension in
# `ext/TrafficForecastCUDAExt.jl` registers a function that moves arrays to the
# GPU. Everything else is written once against `AbstractArray` and runs on both.

# Anything callable as `adaptor(A)` (a function or an array type), or nothing.
const _GPU_ADAPTOR = Ref{Any}(nothing)
const _GPU_NAME = Ref{String}("")

"""
    gpu_available() -> Bool

True when CUDA.jl is loaded and a functional NVIDIA GPU was found.
"""
gpu_available() = _GPU_ADAPTOR[] !== nothing

"""
    gpu_name() -> String

Name of the GPU in use, or "" when there is none.
"""
gpu_name() = _GPU_NAME[]

"""
    select_device(device=:auto; work=0, threshold=2^18) -> :cpu or :gpu

`device` is `:cpu`, `:gpu` or `:auto` (strings work too).

`:auto` picks the GPU only when one is available *and* the problem is large
enough to fill it: `work` is the number of independent updates per time step
(cars or sites times replicas). Below `threshold` kernel-launch overhead makes
the GPU slower than the CPU, so `:auto` stays on the CPU.
"""
function select_device(device=:auto; work::Integer=0, threshold::Integer=2^18)
    d = Symbol(lowercase(string(device)))
    if d === :cpu
        return :cpu
    elseif d === :gpu
        gpu_available() || error("--device gpu was requested, but no functional GPU was found. " *
                                 "Load CUDA first (`using CUDA`) and check `CUDA.functional()`.")
        return :gpu
    elseif d === :auto
        return (gpu_available() && work >= threshold) ? :gpu : :cpu
    else
        throw(ArgumentError("device must be :cpu, :gpu or :auto, got $(repr(device))"))
    end
end

"""
    on_device(A, device) -> array

Copy a host array to `device` (`:cpu` returns `A` itself).
"""
on_device(A::AbstractArray, device::Symbol) = device === :gpu ? _GPU_ADAPTOR[](A) : A

"""
    to_host(A) -> Array

Copy any array (CPU or GPU) back to an ordinary `Array`.
"""
to_host(A::AbstractArray) = Array(A)
