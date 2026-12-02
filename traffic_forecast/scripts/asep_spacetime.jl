# Space-time diagrams of the ASEP on a ring (report Figures 1.1–1.4).
#
# For every update scheme, a 3 × 3 grid: hopping probability q (rows) ×
# density ρ (columns). Each panel is one road; time runs downwards and
# particles move to the right. Jams show up as dark bands drifting backwards.
#
#     julia --project=scripts scripts/asep_spacetime.jl
#     julia --project=scripts scripts/asep_spacetime.jl --schemes parallel --steps 200

include("common.jl")

opt = options((L=100, steps=80, burnin=0, q=[1.0, 0.5, 0.2], density=[0.2, 0.5, 0.8],
               schemes="parallel,sequential,backward,shuffle,random", init="even", seed=1, device="auto"),
              "Space-time diagrams of the ASEP on a ring, one figure per update scheme.")

device = choose_device(opt.device, opt.L * length(opt.q) * length(opt.density))
for name in split(opt.schemes, ",")
    scheme = scheme_from_name(name)
    b = RoadBatch(opt.L; model=ASEP.(opt.q), density=opt.density, seed=opt.seed, device, init=Symbol(opt.init))
    frames = run!(b, opt.steps, scheme; burnin=opt.burnin, record=true)        # (L, columns, steps)

    fig = Figure(size=GRID)
    for (k, q) in enumerate(opt.q), (j, ρ) in enumerate(opt.density)
        col = findfirst(c -> b.columns.model[c] == ASEP(q) && b.columns.density[c] ≈ round(ρ * opt.L) / opt.L,
                        1:ncolumns(b))
        ax = Axis(fig[k, j]; title=L"q = %$(fmt(q)),\ \rho = %$(fmt(ρ))",
                  xlabel=k == length(opt.q) ? L"\mathrm{site}\ i" : "", ylabel=j == 1 ? L"\mathrm{time}\ t" : "",
                  xticklabelsvisible=k == length(opt.q), yticklabelsvisible=j == 1)
        spacetime!(ax, frames[:, col, :]; vmax=1)
    end
    Label(fig[0, :], "ASEP on a ring, $(scheme_name(scheme)) update, L = $(opt.L)"; fontsize=15, font=:bold)
    save_figure(fig, "asep_spacetime_" * replace(scheme_name(scheme), " " => "_"); dir=FIGURES)
end
