# Choosing where the simulation runs.
#
# The package never depends on CUDA.jl. When the user loads CUDA (`using CUDA`)
# and a working NVIDIA GPU is found, the extension in `ext/QuantumEmulatorCUDAExt.jl`
# registers a function that moves arrays to the GPU. Everything else is written
# once against `AbstractArray` (KernelAbstractions kernels) and runs on both.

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
    select_device(device=:auto; L=0, batch=1, threshold=2^16) -> :cpu or :gpu

`device` is `:cpu`, `:gpu` or `:auto` (strings work too).

`:auto` picks the GPU only when one is available *and* the state is large
enough to fill it: `batch * 2^L ≥ threshold` amplitudes. For smaller states
the cost of launching kernels makes the GPU slower than the CPU.
"""
function select_device(device=:auto; L::Integer=0, batch::Integer=1, threshold::Integer=2^16)
    d = Symbol(lowercase(string(device)))
    if d === :cpu
        return :cpu
    elseif d === :gpu
        gpu_available() || error("--device gpu was requested, but no functional GPU was found. " *
                                 "Load CUDA first (`using CUDA`) and check `CUDA.functional()`.")
        return :gpu
    elseif d === :auto
        return (gpu_available() && batch * 2.0^L >= threshold) ? :gpu : :cpu
    else
        throw(ArgumentError("device must be :cpu, :gpu or :auto, got $(repr(device))"))
    end
end

"""
    default_real(device) -> Float32 or Float64

Float32 on the GPU (consumer GPUs such as the GTX 1050 run Float64 about
32 times slower), Float64 on the CPU.
"""
default_real(device::Symbol) = device === :gpu ? Float32 : Float64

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

# The device an existing array lives on.
device_of(A::AbstractArray) = A isa Array ? :cpu : :gpu
