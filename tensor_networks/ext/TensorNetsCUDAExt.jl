module TensorNetsCUDAExt

using CUDA
using TensorNets
using ITensors: ITensors

function __init__()
    if CUDA.functional()
        # Both keep the element type (CUDA.cu would turn Float64 into Float32
        # silently): CuArray for plain arrays, NDTensors.cu for ITensor, MPS, MPO.
        TensorNets._GPU_ADAPTOR[] = x -> x isa AbstractArray ? CuArray(x) : ITensors.NDTensors.cu(x)
        TensorNets._GPU_NAME[] = CUDA.name(CUDA.device())
    end
end

end
