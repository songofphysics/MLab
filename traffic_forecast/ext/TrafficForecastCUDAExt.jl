module TrafficForecastCUDAExt

using CUDA
using TrafficForecast

function __init__()
    if CUDA.functional()
        # a function (not the CuArray type itself) that copies a host array to the GPU
        TrafficForecast._GPU_ADAPTOR[] = A -> CUDA.CuArray(A)
        TrafficForecast._GPU_NAME[] = CUDA.name(CUDA.device())
    end
end

end
