# Phase diagram of the ASEP on an open road (report Figure 1.7).
#
# A grid of entry rates α and exit rates β, all simulated in one batch. Three
# heatmaps: the average density, the current, and the boundary density
# difference Δρ = ⟨n_1⟩ − ⟨n_L⟩. For random-sequential update (the default) the
# exact phase boundaries are drawn on top: α = β (LD | HD, for α, β < q/2),
# α = q/2 (LD | MC) and β = q/2 (HD | MC).
#
#     julia --project=scripts scripts/asep_open_phase_diagram.jl
#     julia --project=scripts scripts/asep_open_phase_diagram.jl --device gpu --step 0.01

include("common.jl")

opt = options((L=100, steps=5000, burnin=2000, replicas=4, q=0.75, step=0.025, density=0.0,
               scheme="random", seed=1, device="auto"),
              "α–β phase diagram of the open ASEP: density, current and Δρ heatmaps.")

scheme = scheme_from_name(opt.scheme)
rates = collect(opt.step:opt.step:1.0 + 1e-9)
bounds = [Open(a, bt) for bt in rates for a in rates]          # α varies fastest
device = choose_device(opt.device, opt.L * length(bounds) * opt.replicas)
b = RoadBatch(opt.L; model=ASEP(opt.q), boundary=bounds, density=opt.density, replicas=opt.replicas, seed=opt.seed, device)
timed("simulation of $(length(bounds)) (α, β) points × $(opt.replicas) replicas") do
    run!(b, opt.steps, scheme; burnin=opt.burnin)
end

n = length(rates)
grid(v) = reshape(v, n, n)                                       # [α index, β index]
ρ = grid(summarize(b, mean_density(b)).mean)
J = grid(summarize(b, current(b)).mean)
prof = summarize(b, density_profile(b)).mean
Δρ = grid(prof[1, :] .- prof[end, :])

write_table("asep_open_phase_diagram_" * replace(scheme_name(scheme), " " => "_"), ["alpha", "beta", "density", "current", "delta_rho"],
            repeat(rates, n), repeat(rates; inner=n), vec(ρ), vec(J), vec(Δρ))

fig = Figure(size=(860, 300))
h = opt.q / 2
panels = [(ρ, L"\mathrm{density}\ \rho", (0, 1), SEQUENTIAL),
          (J, L"\mathrm{current}\ J", (0, maximum(J)), SEQUENTIAL),
          (Δρ, L"\Delta\rho = \langle n_1\rangle - \langle n_L\rangle", (-1, 1), cgrad(["#2370cd", "#efefef", "#d03b3c"]))]
for (k, (Z, label, crange, cmap)) in enumerate(panels)
    ax = Axis(fig[1, 2k-1]; xlabel=L"\mathrm{entry}\ \alpha", ylabel=k == 1 ? L"\mathrm{exit}\ \beta" : "", aspect=1,
              limits=(0, 1, 0, 1), yticklabelsvisible=k == 1)
    hm = heatmap!(ax, rates, rates, Z; colormap=cmap, colorrange=crange)
    lc = k == 3 ? INK_SECONDARY : :white      # boundaries must stand out on each colour map
    if scheme isa RandomSequential
        lines!(ax, [0, h], [0, h]; color=lc, linewidth=1.5)
        lines!(ax, [h, h], [h, 1]; color=lc, linewidth=1.5)
        lines!(ax, [h, 1], [h, h]; color=lc, linewidth=1.5)
        if k == 1
            text!(ax, 0.42h, 0.9; text="LD", color=INK, align=(:center, :center), fontsize=12)
            text!(ax, 0.9, 0.42h; text="HD", color=:white, align=(:center, :center), fontsize=12)
            text!(ax, (1 + h) / 2, (1 + h) / 2; text="MC", color=INK, align=(:center, :center), fontsize=12)
        end
    end
    Colorbar(fig[1, 2k], hm; label, height=Relative(0.8))
end
Label(fig[0, :], "Open ASEP, $(scheme_name(scheme)) update, q = $(fmt(opt.q)), L = $(opt.L)" *
                 (scheme isa RandomSequential ? "; lines: exact phase boundaries" : ""); fontsize=13)
save_figure(fig, "asep_open_phase_diagram_" * replace(scheme_name(scheme), " " => "_"); dir=FIGURES)
