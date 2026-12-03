# Helpers shared by all scripts: command-line options, device choice, output paths.

using QuantumEmulator
using DelimitedFiles
using Printf

const PROJECT_DIR = dirname(@__DIR__)
const FIGURES = joinpath(PROJECT_DIR, "figures")
const DATA = joinpath(PROJECT_DIR, "data")

include(joinpath(PROJECT_DIR, "src", "plot_style.jl"))

_parse(::Type{T}, s) where {T<:Integer} = parse(T, s)
_parse(::Type{T}, s) where {T<:AbstractFloat} = parse(T, s)
_parse(::Type{String}, s) = String(s)
_parse(::Type{Vector{T}}, s) where {T} = [_parse(T, strip(x)) for x in split(s, ",")]

"""
    options(defaults::NamedTuple, help::String) -> NamedTuple

Read `--name value` pairs from the command line. Every option must appear in
`defaults`, whose values also fix the types (vectors are comma-separated,
e.g. `--q 1.0,0.5,0.2`). `--help` prints the options and exits.
"""
function options(defaults::NamedTuple, help::AbstractString)
    d = Dict{Symbol,Any}(pairs(defaults))
    usage() = (println(help, "\n\nOptions (default):");
               foreach(k -> println("  --", replace(string(k), "_" => "-"), "  (", _show(defaults[k]), ")"), keys(defaults)))
    i = 1
    while i <= length(ARGS)
        a = ARGS[i]
        if a in ("-h", "--help")
            usage(); exit(0)
        end
        key = Symbol(replace(lstrip(a, '-'), "-" => "_"))
        (startswith(a, "--") && haskey(d, key) && i < length(ARGS)) || (usage(); error("bad option $a"))
        d[key] = _parse(typeof(defaults[key]), ARGS[i+1])
        i += 2
    end
    return NamedTuple{keys(defaults)}(Tuple(d[k] for k in keys(defaults)))
end
_show(x::AbstractVector) = join(x, ",")
_show(x) = string(x)

"""
    choose_device(name; L, batch) -> :cpu or :gpu

Load CUDA.jl unless `name == "cpu"`, then pick the device (see `select_device`)
for a register of `batch` states of `L` qubits.
"""
function choose_device(name::AbstractString; L::Integer, batch::Integer=1)
    if lowercase(name) != "cpu"
        try
            @eval Main using CUDA
        catch err
            lowercase(name) == "gpu" && rethrow()
            @info "CUDA.jl could not be loaded; running on the CPU" exception = err
        end
    end
    dev = Base.invokelatest(select_device, name; L, batch)
    @printf("device: %s%s, %d threads, register of %d × 2^%d amplitudes (%s)\n", dev,
            dev === :gpu ? " ($(gpu_name()))" : "", Threads.nthreads(), batch, L, default_real(dev))
    return dev
end

"""
    initial_state(name, L; batch, device) -> ψ

`"up"` = |00…0⟩, every Z = +1: the ground state at h_x = 0, h_z > 0, which the
manual asks for and Kormos et al. (2017) start from.
`"down"` = |11…1⟩, every Z = −1: the state the old notebook used. For h_z > 0 it
points against the field (a "false vacuum").
"""
function initial_state(name::AbstractString, L::Integer; batch::Integer, device::Symbol)
    name == "up" && return all_up(L; batch, device)
    name == "down" && return all_down(L; batch, device)
    error("--initial must be up or down, got $name")
end
initial_index(name, L) = name == "up" ? 0 : 2^L - 1

"""
    write_table(name, header, columns...)

Save columns as a CSV file in `data/`.
"""
function write_table(name, header, columns...)
    mkpath(DATA)
    path = joinpath(DATA, name * ".csv")
    open(path, "w") do io
        println(io, join(header, ","))
        writedlm(io, hcat(columns...), ',')
    end
    println("  wrote ", path)
    return path
end

fmt(x) = rstrip(rstrip(@sprintf("%.3f", x), '0'), '.')

"""
    timed(f, label)

Run `f()` and print how long it took.
"""
function timed(f, label)
    t = @elapsed r = f()
    @printf("%s: %.1f s\n", label, t)
    return r
end
