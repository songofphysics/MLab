# Task 1: how long does one Suzuki–Trotter step take, as a function of the
# number of qubits L?
#
# One step touches every one of the 2^L amplitudes a fixed number of times per
# gate, and there are O(L) gates, so the expected cost is O(L 2^L): each extra
# qubit doubles the time (a straight line of slope log10(2) per qubit on a log
# axis). Both versions of the step are timed:
#   gates  the literal circuit, 4L gate applications;
#   fused  the diagonal ZZ+Z layer applied as one phase kernel, 2L + 1 kernels.
# Each point is the median of several repetitions, after a warm-up run that
# excludes compilation (the old notebook timed compilation as well).
#
#     julia --project=scripts scripts/trotter_timing.jl
#     julia --project=scripts scripts/trotter_timing.jl --lmax 26 --device gpu

include("common.jl")
using Statistics: median

opt = options((lmin=4, lmax=22, batch=1, reps=5, device="auto"),
              "Execution time of one Trotter step versus the number of qubits.")

device = choose_device(opt.device; L=opt.lmax, batch=opt.batch)
sync() = device === :gpu ? Base.invokelatest(Main.CUDA.synchronize) : nothing

Ls = collect(opt.lmin:opt.lmax)
times = Dict(:gates => Float64[], :fused => Float64[])
for L in Ls
    ψ = all_up(L; batch=opt.batch, device)
    ch = IsingChain(L; J=1.0, hx=0.5, hz=0.3)
    for scheme in (:gates, :fused)
        st = TrotterStepper(ch, 0.1, ψ; scheme)
        trotter_step!(ψ, st); sync()                  # warm-up: compiles the kernels
        reps = L <= 16 ? 4 * opt.reps : opt.reps
        t = median([(@elapsed (trotter_step!(ψ, st); sync())) for _ in 1:reps])
        push!(times[scheme], t)
    end
    @printf("L = %2d   gates %10.3f ms   fused %10.3f ms\n", L, 1e3 * times[:gates][end], 1e3 * times[:fused][end])
end
write_table("trotter_timing_$(device)", ["L", "gates_s", "fused_s"], Ls, times[:gates], times[:fused])

# expected O(L 2^L), matched to the largest fused point
ref = Ls .* 2.0 .^ Ls
ref .*= times[:fused][end] / ref[end]

fig = Figure(size=SINGLE)
ax = Axis(fig[1, 1]; xlabel=L"\mathrm{number\ of\ qubits}\ L", ylabel=L"\mathrm{time\ per\ Trotter\ step\ (s)}",
          yscale=log10, yticks=DECADE_TICKS, title="$(device === :gpu ? gpu_name() : "CPU, $(Threads.nthreads()) threads"), batch of $(opt.batch)")
theory!(ax, Ls, ref; label=L"\propto L\,2^L")
simulation!(ax, Ls, times[:gates], fill(NaN, length(Ls)); i=2, label="gate by gate")
simulation!(ax, Ls, times[:fused], fill(NaN, length(Ls)); i=1, label="fused diagonal layer")
axislegend(ax; position=:lt)
save_figure(fig, "trotter_timing_$(device)"; dir=FIGURES)
