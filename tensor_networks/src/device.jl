# Where the tensors live, and in what precision.
#
# The package never depends on CUDA.jl. When the user loads CUDA (`using CUDA`)
# and a working NVIDIA GPU is found, the extension in ext/TensorNetsCUDAExt.jl
# registers a function that moves arrays, ITensors, MPS and MPO to the GPU.
# ITensors then runs every contraction, SVD and eigensolver step there.

using Adapt: adapt
using ITensors: ITensors
const NDTensors = ITensors.NDTensors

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
    select_device(device=:auto; maxdim=0, threshold=1024) -> :cpu or :gpu

`device` is `:cpu`, `:gpu` or `:auto` (strings work too).

DMRG on a chain spends its time on tensor operations whose cost grows like
χ³ with the bond dimension χ, so a GPU can only pay off at large χ. On the
GTX 1050 (`bash run.sh benchmark`, README "Timings") the CPU with block-sparse
tensors was faster at every χ up to 256, by a factor of 4 or more over the
best GPU option. `:auto` therefore picks the GPU only when one is available
and `maxdim ≥ threshold`, a size no script reaches; use `:gpu` to force it.
"""
function select_device(device=:auto; maxdim::Integer=0, threshold::Integer=1024)
    d = Symbol(lowercase(string(device)))
    if d === :cpu
        return :cpu
    elseif d === :gpu
        gpu_available() || error("--device gpu was requested, but no functional GPU was found. " *
                                 "Load CUDA first (`using CUDA`) and check `CUDA.functional()`.")
        return :gpu
    elseif d === :auto
        return (gpu_available() && maxdim >= threshold) ? :gpu : :cpu
    else
        throw(ArgumentError("device must be :cpu, :gpu or :auto, got $(repr(device))"))
    end
end

"""
    with_eltype(T, x) -> x converted to element type T

Convert an array, ITensor, MPS or MPO to Float32 or Float64 (or the complex
versions). Used to run the same calculation in single and double precision.
"""
with_eltype(::Type{T}, x::AbstractArray) where {T<:Number} = convert(AbstractArray{T}, x)
with_eltype(::Type{T}, x) where {T<:Number} = NDTensors.convert_scalartype(T, x)

"""
    on_device(x, device) -> x on the CPU or the GPU

Copy an array, ITensor, MPS or MPO to `device` (`:cpu` copies GPU data back).
The element type is kept, so Float64 stays Float64 on the GPU.
"""
function on_device(x, device::Symbol)
    device === :gpu && return _GPU_ADAPTOR[](x)
    return x isa AbstractArray ? Array(x) : NDTensors.cpu(x)
end
