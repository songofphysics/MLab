"""
    TrafficForecast

Agent-based traffic models on a lattice: the asymmetric simple exclusion
process (ASEP) and the Nagel–Schreckenberg (NaSch) model, with periodic and
open boundaries and several update schemes. Many independent roads are
simulated at once, on CPU threads or on an NVIDIA GPU (load CUDA.jl to enable it).
"""
module TrafficForecast

using KernelAbstractions
using Random
using Statistics

include("rng.jl")
include("device.jl")
include("models.jl")
include("road.jl")
include("theory.jl")
include("analysis.jl")

export gpu_available, gpu_name, select_device, on_device, to_host
export NaSch, ASEP, VDR, hopping_probability
export Boundary, Periodic, Open
export UpdateScheme, Parallel, Sequential, BackwardSequential, Shuffle, RandomSequential, ALL_SCHEMES
export scheme_from_name, scheme_name
export RoadBatch, ncolumns, EMPTY, step!, run!, reset_measurements!
export current, mean_density, density_profile, mean_velocity, road_state, car_count, summarize
export jam_correlation, jam_velocity
export J_random_sequential, J_parallel_asep, J_backward_sequential, J_deterministic_nasch, asep_open_phase

end
