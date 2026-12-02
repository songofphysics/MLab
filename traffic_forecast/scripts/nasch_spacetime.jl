# Space-time diagrams of the Nagel–Schreckenberg model on a ring
# (report Figures 2.1 and 2.4).
#
# A 3 × 3 grid: dawdling probability p (rows) × density ρ (columns). Cars are
# coloured by velocity (stopped cars darkest). Unlike the ASEP, stable jams form
# even at low density; with velocity-dependent randomisation (--model vdr) the
# jams are more stable still, because stopped cars are slow to start.
#
#     julia --project=scripts scripts/nasch_spacetime.jl
#     julia --project=scripts scripts/nasch_spacetime.jl --model vdr
#     julia --project=scripts scripts/nasch_spacetime.jl --steps 300 --burnin 500

include("common.jl")

opt = options((model="nasch", L=100, steps=80, burnin=0, vmax=0, p=[0.2, 0.5, 0.8], p0=0.8, density=[0.2, 0.5, 0.8],
               scheme="parallel", init="even", seed=1, device="auto"),
              "Space-time diagrams of NaSch (--model nasch, vmax 5) or VDR (--model vdr, vmax 7, p0 = 0.8).\n" *
              "--vmax 0 means the model's default.")

isvdr = lowercase(opt.model) == "vdr"
vmax = opt.vmax > 0 ? opt.vmax : (isvdr ? 7 : 5)
models = [isvdr ? VDR(; vmax, p, p0=opt.p0) : NaSch(; vmax, p) for p in opt.p]
scheme = scheme_from_name(opt.scheme)

device = choose_device(opt.device, opt.L * length(models) * length(opt.density))
b = RoadBatch(opt.L; model=models, density=opt.density, seed=opt.seed, device, init=Symbol(opt.init))
frames = run!(b, opt.steps, scheme; burnin=opt.burnin, record=true)

fig = Figure(size=GRID)
for (k, m) in enumerate(models), (j, ρ) in enumerate(opt.density)
    col = findfirst(c -> b.columns.model[c] == m && b.columns.density[c] ≈ round(ρ * opt.L) / opt.L, 1:ncolumns(b))
    ax = Axis(fig[k, j]; title=L"p = %$(fmt(m.p)),\ \rho = %$(fmt(ρ))",
              xlabel=k == length(models) ? L"\mathrm{site}\ i" : "", ylabel=j == 1 ? L"\mathrm{time}\ t" : "",
              xticklabelsvisible=k == length(models), yticklabelsvisible=j == 1)
    spacetime!(ax, frames[:, col, :]; vmax)
end
Colorbar(fig[1:3, 4]; colormap=velocity_colormap(vmax), limits=(-0.5, vmax + 0.5),
         ticks=0:vmax, label=L"\mathrm{velocity}\ v", height=Relative(0.5))
name = isvdr ? "VDR (vmax = $vmax, p0 = $(fmt(opt.p0)))" : "NaSch (vmax = $vmax)"
Label(fig[0, :], "$name on a ring, $(scheme_name(scheme)) update, L = $(opt.L)" *
                 (opt.burnin > 0 ? ", after $(opt.burnin) burn-in steps" : ", starting evenly spaced at rest"); fontsize=15, font=:bold)
save_figure(fig, (isvdr ? "vdr" : "nasch") * "_spacetime"; dir=FIGURES)
