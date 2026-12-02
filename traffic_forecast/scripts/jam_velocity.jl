# How fast do traffic jams travel backwards, and which dawdling probability p
# gives a realistic jam speed? (report Figure 2.2)
#
# The report drew a line of slope −0.8 on a space-time diagram by eye. Here
# the jam speed c is measured for a range of p (see `jam_velocity` in
# src/analysis.jl) and converted to physical units:
#
#   one site        = ℓ metres                         (--site-length, report: 10 m)
#   one time step   = Δt = vmax ℓ / v_limit seconds     (a car at vmax drives at the speed limit,
#                                                        --speed-limit, report: 50 m/s)
#   so  c [m/s]     = c [sites/step] · v_limit / vmax.
#
# Real jams travel backwards at about 15 km/h ≈ 4 m/s (--target). The script
# reads off the p at which the simulated jam speed equals the target.
#
#     julia --project=scripts scripts/jam_velocity.jl
#     julia --project=scripts scripts/jam_velocity.jl --vmax 5 --target -4.5

include("common.jl")

opt = options((L=1000, steps=600, burnin=3000, replicas=8, lag=20, density=0.3, vmax=[5, 10], dp=0.05,
               site_length=10.0, speed_limit=50.0, target=-4.0, seed=1, device="auto"),
              "Measured jam speed versus dawdling probability p, and the p that gives a realistic jam speed.")

ps = collect(0.0:opt.dp:0.9 + 1e-9)
models = [NaSch(vmax=vm, p=p) for vm in opt.vmax for p in ps]
device = choose_device(opt.device, opt.L * length(models) * opt.replicas)
b = RoadBatch(opt.L; model=models, density=opt.density, replicas=opt.replicas, seed=opt.seed, device)
frames = timed("simulation") do
    run!(b, 1; burnin=opt.burnin)                     # reach the stationary state
    run!(b, opt.steps; record=true)
end
c = timed("correlation analysis") do
    summarize(b, jam_velocity(frames; lag=opt.lag))
end
pcol = getfield.(c.model, :p); vcol = getfield.(c.model, :vmax)
to_ms(vm) = opt.speed_limit / vm                       # (m/s) per (site/step)
write_table("jam_velocity", ["vmax", "p", "c_sites_per_step", "c_sem", "c_m_per_s"], vcol, pcol, c.mean, c.sem,
            c.mean .* to_ms.(vcol))

# p where the jam speed crosses the target (linear interpolation)
function crossing(x, y, y0)
    for k in 1:length(x)-1
        (y[k] - y0) * (y[k+1] - y0) <= 0 && return x[k] + (y0 - y[k]) * (x[k+1] - x[k]) / (y[k+1] - y[k])
    end
    return NaN
end

fig = Figure(size=WIDE)
ax1 = Axis(fig[1, 1]; xlabel=L"\mathrm{dawdling\ probability}\ p", ylabel=L"\mathrm{jam\ speed}\ c\ \mathrm{(sites/step)}",
           title="measured in lattice units")
ax2 = Axis(fig[1, 2]; xlabel=L"\mathrm{dawdling\ probability}\ p", ylabel=L"\mathrm{jam\ speed}\ c\ \mathrm{(m/s)}",
           title="in physical units: ℓ = $(fmt(opt.site_length)) m, speed limit $(fmt(opt.speed_limit)) m/s")
hlines!(ax2, opt.target; color=THEORY_GREY, linestyle=:dash, linewidth=1.5)
text!(ax2, maximum(ps), opt.target; text="target $(replace(fmt(opt.target), "-" => "−")) m/s ", align=(:right, :top), fontsize=11, color=INK_SECONDARY)
println("\njam speed reaches $(opt.target) m/s at:")
for (i, vm) in enumerate(opt.vmax)
    sel = vcol .== vm
    lab = L"v_\mathrm{max} = %$(vm)"
    simulation!(ax1, pcol[sel], c.mean[sel], c.sem[sel]; i, label=lab, markersize=6)
    lines!(ax1, pcol[sel], c.mean[sel]; color=SERIES[i], linewidth=1)
    y = c.mean[sel] .* to_ms(vm)
    simulation!(ax2, pcol[sel], y, c.sem[sel] .* to_ms(vm); i, label=lab, markersize=6)
    lines!(ax2, pcol[sel], y; color=SERIES[i], linewidth=1)
    pstar = crossing(pcol[sel], y, opt.target)
    if isfinite(pstar)
        vlines!(ax2, pstar; color=SERIES[i], linestyle=:dot, linewidth=1.5)
        @printf("  vmax = %2d (Δt = %.2g s): p ≈ %.2f\n", vm, vm * opt.site_length / opt.speed_limit, pstar)
    else
        @printf("  vmax = %2d: never in 0 ≤ p ≤ %.2f\n", vm, maximum(ps))
    end
end
axislegend(ax1; position=:rb)
axislegend(ax2; position=:rb)
Label(fig[0, :], "NaSch, parallel update, L = $(opt.L), ρ = $(fmt(opt.density)), $(opt.replicas) replicas (± 1 s.e.m.); " *
                 "dotted: p at which c equals the target"; fontsize=12, color=INK_SECONDARY)
save_figure(fig, "jam_velocity"; dir=FIGURES)
