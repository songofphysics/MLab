# CPU versus GPU timings.
#
# For a range of system sizes L and the batch of six parameter sets used by
# quench_dynamics.jl, time
#   step     one Trotter step (fused)
#   measure  all ⟨Z_i⟩ and the full C(x) profile
#   entropy  the half-chain entanglement entropy of all six states
# on each device. The result is printed as a Markdown table (to paste into the
# README) and saved to data/benchmark.csv together with the hardware.
#
#     julia --project=scripts scripts/benchmark.jl
#     julia --project=scripts scripts/benchmark.jl --Ls 12,16,20,24 --batch 6

include("common.jl")
using Statistics: median

opt = options((Ls=[10, 14, 18, 20, 22], batch=6, seconds=1.0, device="auto"),
              "CPU vs GPU timings per Trotter step and per measurement. --device cpu skips the GPU.")

choose_device(opt.device == "cpu" ? "cpu" : "auto"; L=maximum(opt.Ls), batch=opt.batch)
devices = opt.device == "cpu" || !gpu_available() ? [:cpu] : [:cpu, :gpu]
sync(dev) = dev === :gpu ? Base.invokelatest(Main.CUDA.synchronize) : nothing

# median time of f(), repeated for about `seconds` (at least 3 times), after a warm-up
function timeit(f, dev)
    f(); sync(dev)
    t1 = @elapsed (f(); sync(dev))
    n = clamp(round(Int, opt.seconds / max(t1, 1e-6)), 3, 1000)
    return median([(@elapsed (f(); sync(dev))) for _ in 1:n])
end

rows = []
for L in opt.Ls, dev in devices
    ch = IsingChain(L; hx=range(0.2, 0.75; length=opt.batch), hz=range(0, 0.45; length=opt.batch))
    ψ = all_up(L; batch=opt.batch, device=dev)
    st = TrotterStepper(ch, 0.1, ψ)
    ws = ObservableWorkspace(ψ)
    evolve!(ψ, st, 3)                                   # a generic, entangled state
    ts = timeit(() -> trotter_step!(ψ, st), dev)
    tm = timeit(() -> correlation_profile(ψ; ws), dev)  # includes all ⟨Z_i⟩
    te = timeit(() -> entanglement_entropy(ψ), dev)
    push!(rows, (L, dev, ts, tm, te))
    @printf("L = %2d  %-3s  step %9.3f ms   M + C(x) %9.3f ms   entropy %9.3f ms\n", L, dev, 1e3ts, 1e3tm, 1e3te)
end

cpu = strip(Sys.cpu_info()[1].model)
gpu = gpu_available() ? gpu_name() : "none"
println("\nHardware: CPU $cpu ($(Threads.nthreads()) Julia threads), GPU $gpu, Julia $VERSION")
println("Batch of $(opt.batch) states; times in ms (median).\n")
println("| L | task | CPU (ms) | GPU (ms) | GPU speed-up |")
println("|--:|:--|--:|--:|--:|")
for L in opt.Ls, (k, name) in ((3, "Trotter step"), (4, "M and C(x)"), (5, "entropy"))
    c = only(r[k] for r in rows if r[1] == L && r[2] === :cpu)
    g = [r[k] for r in rows if r[1] == L && r[2] === :gpu]
    gs = isempty(g) ? "–" : @sprintf("%.3g", 1e3 * only(g))
    sp = isempty(g) ? "–" : @sprintf("%.1f×", c / only(g))
    @printf("| %d | %s | %.3g | %s | %s |\n", L, name, 1e3c, gs, sp)
end

write_table("benchmark", ["L", "batch", "device", "step_ms", "measure_ms", "entropy_ms", "cpu", "threads", "gpu"],
            [r[1] for r in rows], fill(opt.batch, length(rows)), [String(r[2]) for r in rows], [1e3 * r[3] for r in rows],
            [1e3 * r[4] for r in rows], [1e3 * r[5] for r in rows], fill(cpu, length(rows)), fill(Threads.nthreads(), length(rows)),
            fill(gpu, length(rows)))
