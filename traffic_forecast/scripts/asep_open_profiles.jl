# Density profiles of the ASEP on an open road (report Figure 1.6).
#
# Particles enter at site 1 with probability α, hop with probability q and
# leave from site L with probability β. Depending on α and β the road settles
# into a low-density (LD), high-density (HD) or maximal-current (MC) phase.
# With random-sequential update (the default) the bulk density is known
# exactly and is drawn as a dashed line.
#
#     julia --project=scripts scripts/asep_open_profiles.jl
#     julia --project=scripts scripts/asep_open_profiles.jl --scheme parallel

include("common.jl")

opt = options((L=100, steps=9000, burnin=1000, replicas=16, q=0.95, alpha=[0.1, 0.4, 1.0], beta=[0.1, 0.6, 1.0],
               density=0.4, scheme="random", seed=1, device="auto"),
              "Density profiles of the open ASEP on an α × β grid.")

scheme = scheme_from_name(opt.scheme)
bounds = [Open(a, bt) for bt in opt.beta for a in opt.alpha]
device = choose_device(opt.device, opt.L * length(bounds) * opt.replicas)
b = RoadBatch(opt.L; model=ASEP(opt.q), boundary=bounds, density=opt.density, replicas=opt.replicas, seed=opt.seed, device)
timed("simulation") do
    run!(b, opt.steps, scheme; burnin=opt.burnin)
end
prof = summarize(b, density_profile(b))
J = summarize(b, current(b))

sites = 1:opt.L
fig = Figure(size=GRID)
for (g, bd) in enumerate(prof.boundary)
    j = findfirst(==(bd.α), opt.alpha); k = findfirst(==(bd.β), opt.beta)
    th = asep_open_phase(bd.α, bd.β, opt.q)
    phase = scheme isa RandomSequential ? " ($(th.phase))" : ""
    ax = Axis(fig[k, j]; title="α = $(fmt(bd.α)), β = $(fmt(bd.β))" * phase,
              xlabel=k == length(opt.beta) ? L"\mathrm{site}\ i" : "", ylabel=j == 1 ? L"\langle n_i \rangle" : "",
              limits=(0, opt.L + 1, 0, 1), xticklabelsvisible=k == length(opt.beta), yticklabelsvisible=j == 1)
    band!(ax, sites, prof.mean[:, g] .- prof.sem[:, g], prof.mean[:, g] .+ prof.sem[:, g]; color=(SERIES[1], 0.25))
    lines!(ax, sites, prof.mean[:, g]; color=SERIES[1], linewidth=1.5)
    scheme isa RandomSequential && hlines!(ax, th.density; color=THEORY_GREY, linestyle=:dash, linewidth=1.5)
    text!(ax, 0.5, 0.72; text=@sprintf("J = %.3f", J.mean[g]), space=:relative, align=(:center, :center), fontsize=11,
          color=INK_SECONDARY)
end
note = scheme isa RandomSequential ? "line: simulation (band ± 1 s.e.m.), dashed: exact bulk density" : "band: ± 1 s.e.m."
Label(fig[0, :], "Open ASEP, $(scheme_name(scheme)) update, q = $(fmt(opt.q)), L = $(opt.L). $note"; fontsize=13)
save_figure(fig, "asep_open_profiles_" * replace(scheme_name(scheme), " " => "_"); dir=FIGURES)
write_table("asep_open_profiles_" * replace(scheme_name(scheme), " " => "_"),
            vcat(["site"], ["mean_a$(bd.α)_b$(bd.β)" for bd in prof.boundary]), sites, prof.mean)
