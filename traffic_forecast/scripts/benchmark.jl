# CPU versus GPU timings.
#
# For three batch sizes (small, medium, large) and three typical workloads,
# measure how many site updates per second each device manages. The result is
# printed as a Markdown table (to paste into the README) and saved to
# data/benchmark.csv together with the hardware.
#
#   parallel NaSch on rings        one GPU thread per site
#   random-sequential NaSch        one GPU thread per road (serial inside a road)
#   open ASEP, random sequential   the phase-diagram workload
#
#     julia --project=scripts scripts/benchmark.jl
#     julia --project=scripts scripts/benchmark.jl --seconds 5 --L 2000

include("common.jl")

opt = options((L=1000, roads=[16, 256, 4096], seconds=2.0, device="auto"),
              "CPU vs GPU timings for typical batch sizes. --device cpu skips the GPU.")

# Load CUDA if possible, just to find out whether a GPU is there.
choose_device(opt.device == "cpu" ? "cpu" : "auto", 0)
devices = opt.device == "cpu" || !gpu_available() ? [:cpu] : [:cpu, :gpu]

workloads = [
    ("parallel NaSch, ring", Parallel(), (; model=NaSch(vmax=5, p=0.2), boundary=Periodic(), density=0.3)),
    ("random-sequential NaSch, ring", RandomSequential(), (; model=NaSch(vmax=5, p=0.2), boundary=Periodic(), density=0.3)),
    ("random-sequential ASEP, open", RandomSequential(), (; model=ASEP(0.75), boundary=Open(0.5, 0.5), density=0.3)),
]

# Time `steps` steps, synchronising the device before stopping the clock.
function timeit(b, scheme, steps)
    t = @elapsed run!(b, steps, scheme)
    return t
end

rows = []
for (name, scheme, kw) in workloads, R in opt.roads, dev in devices
    b = RoadBatch(opt.L; kw..., replicas=R, device=dev)
    timeit(b, scheme, 2)                                    # compile and warm up
    # pick the number of steps so that the run lasts about `seconds`
    t1 = timeit(b, scheme, 5) / 5
    steps = clamp(round(Int, opt.seconds / max(t1, 1e-6)), 5, 100_000)
    t = timeit(b, scheme, steps)
    rate = opt.L * R * steps / t
    push!(rows, (name, R, dev, rate, 1e3 * t / steps))
    @printf("%-30s  %5d roads  %-3s  %9.3g site updates/s  (%.3g ms per step)\n", name, R, dev, rate, 1e3 * t / steps)
end

cpu = strip(Sys.cpu_info()[1].model)
gpu = gpu_available() ? gpu_name() : "none"
println("\nHardware: CPU $cpu ($(Threads.nthreads()) Julia threads), GPU $gpu, Julia $VERSION\n")
println("| workload | roads × sites | CPU (updates/s) | GPU (updates/s) | GPU speed-up |")
println("|:--|--:|--:|--:|--:|")
for (name, scheme, kw) in workloads, R in opt.roads
    c = only(r[4] for r in rows if r[1] == name && r[2] == R && r[3] === :cpu)
    g = [r[4] for r in rows if r[1] == name && r[2] == R && r[3] === :gpu]
    gs = isempty(g) ? "–" : @sprintf("%.3g", only(g))
    sp = isempty(g) ? "–" : @sprintf("%.1f×", only(g) / c)
    @printf("| %s | %d × %d | %.3g | %s | %s |\n", name, R, opt.L, c, gs, sp)
end

write_table("benchmark", ["workload", "roads", "sites", "device", "updates_per_s", "ms_per_step", "cpu", "threads", "gpu"],
            [r[1] for r in rows], [r[2] for r in rows], fill(opt.L, length(rows)), [String(r[3]) for r in rows],
            [r[4] for r in rows], [r[5] for r in rows], fill(cpu, length(rows)), fill(Threads.nthreads(), length(rows)),
            fill(gpu, length(rows)))
