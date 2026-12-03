# Task 2: the largest Trotter step Δt that still gives accurate results.
#
# Quench from |00…0⟩ with h_z = 0, h_x = 0.5 and compare the Trotter evolution
# with the exact evolution (Chebyshev series, no time step) for several Δt.
# The second-order Trotter error of the state grows as Δt², so halving Δt
# should quarter the error: the right panel checks this.
#
# The old notebook compared n = 1 … 250 steps at t = 25, re-running the whole
# evolution for every n (O(n²) steps), and simply picked the smallest Δt it
# tried. Here each Δt is one run, and the criterion is explicit: the largest Δt
# whose magnetisation error stays below --tol over the whole window.
#
#     julia --project=scripts scripts/trotter_accuracy.jl
#     julia --project=scripts scripts/trotter_accuracy.jl --L 16 --tol 0.001

include("common.jl")

opt = options((L=12, J=1.0, hx=0.5, hz=0.0, tmax=25.0, dts=[0.5, 0.25, 0.1, 0.05, 0.025], tol=0.01, every=0.5,
               initial="up", device="cpu"),
              "Trotter error versus time step, against exact evolution.")

device = choose_device(opt.device; L=opt.L)
ch = IsingChain(opt.L; J=opt.J, hx=opt.hx, hz=opt.hz)
ψ0 = initial_state(opt.initial, opt.L; batch=1, device)
ts = collect(opt.every:opt.every:opt.tmax)

# exact reference, stepping the Chebyshev evolution from one sample time to the next (Float64)
ψ0_64 = initial_state(opt.initial, opt.L; batch=1, device=:cpu)
exact = timed("exact evolution") do
    out = Float64[]
    ψ = copy(ψ0_64)
    for _ in ts
        ψ = evolve_exact(ψ, ch, opt.every)
        push!(out, magnetisation(ψ)[1, 1])
    end
    out
end

errs = Dict{Float64,Vector{Float64}}()
infid = Dict{Float64,Float64}()
for Δt in opt.dts
    k = round(Int, opt.every / Δt)
    isapprox(k * Δt, opt.every; atol=1e-9) || error("--every must be a multiple of every Δt")
    ψ = copy(ψ0)
    st = TrotterStepper(ch, Δt, ψ)
    e = Float64[]
    ws = ObservableWorkspace(ψ)
    for (j, t) in enumerate(ts)
        evolve!(ψ, st, k)
        push!(e, abs(magnetisation(ψ; ws)[1, 1] - exact[j]))
    end
    errs[Δt] = e
    @printf("Δt = %-6g max |M_Trotter − M_exact| = %.2e\n", Δt, maximum(e))
end
maxerr = [maximum(errs[Δt]) for Δt in opt.dts]
ok = [Δt for (Δt, e) in zip(opt.dts, maxerr) if e < opt.tol]
best = isempty(ok) ? NaN : maximum(ok)
@printf("largest Δt with max error < %g up to t = %g: %g\n", opt.tol, opt.tmax, best)
write_table("trotter_accuracy", ["dt", "max_abs_error_M"], opt.dts, maxerr)

fig = Figure(size=WIDE)
ax1 = Axis(fig[1, 1]; xlabel=L"\mathrm{time}\ t\ (1/J)", ylabel=L"|M_{\mathrm{Trotter}}(t) - M_{\mathrm{exact}}(t)|",
           yscale=log10, yticks=DECADE_TICKS, title=L"L=%$(opt.L),\ h_x=%$(fmt(opt.hx)),\ h_z=%$(fmt(opt.hz))")
for (i, Δt) in enumerate(opt.dts)
    lines!(ax1, ts, max.(errs[Δt], 1e-12); color=SERIES[mod1(i, 5)], label=L"\Delta t = %$(fmt(Δt))")
end
hlines!(ax1, [opt.tol]; color=THEORY_GREY, linestyle=:dot)
Legend(fig[1, 2], ax1; framevisible=false)
ax2 = Axis(fig[1, 3]; xlabel=L"\mathrm{Trotter\ step}\ \Delta t", ylabel=L"\max_t\, |\Delta M|", xscale=log10, yscale=log10,
           xticks=(opt.dts, fmt.(opt.dts)), yticks=DECADE_TICKS,
           title=L"\mathrm{second\ order:\ error} \propto \Delta t^2")
theory!(ax2, opt.dts, maxerr[end] .* (opt.dts ./ opt.dts[end]) .^ 2; label=L"\propto \Delta t^2")
simulation!(ax2, opt.dts, maxerr, fill(NaN, length(maxerr)); i=1, label="measured")
hlines!(ax2, [opt.tol]; color=THEORY_GREY, linestyle=:dot, label="tolerance")
axislegend(ax2; position=:lt)
colsize!(fig.layout, 1, Relative(0.45))
save_figure(fig, "trotter_accuracy"; dir=FIGURES)
