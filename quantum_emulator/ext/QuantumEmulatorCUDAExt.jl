module QuantumEmulatorCUDAExt

using CUDA
using QuantumEmulator

function __init__()
    if CUDA.functional()
        # a function (not the CuArray type itself) that copies a host array to the GPU
        QuantumEmulator._GPU_ADAPTOR[] = A -> CUDA.CuArray(A)
        QuantumEmulator._GPU_NAME[] = CUDA.name(CUDA.device())
    end
end

end
