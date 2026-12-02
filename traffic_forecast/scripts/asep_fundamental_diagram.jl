# Fundamental diagrams J(ρ) of the ASEP on a ring for every update scheme
# (report Figure 1.5), measured and compared with exact results.
#
# The old notebook plotted q ρ (1 − ρ) as "theory" for every scheme. That
# formula is exact only for random-sequential update. Here each scheme is
# compared with its own exact result where one is known:
#   parallel             J = (1 − √(1 − 4 q ρ(1 − ρ))) / 2
#   sequential           the same as parallel for a long ring (each car moves
#                        before the car ahead, so it sees the old configuration)
#   backward sequential  J = q ρ (1 − ρ) / (1 − q ρ) for q < 1. At q = 1 the
#                        dynamics is deterministic and the site where each
#                        sweep starts acts as a bottleneck: a platoon crossing
#                        it is split, so J is capped at 1/2 on a finite ring.
#   random sequential    J = q ρ (1 − ρ)   (finite-ring form q N(L−N)/(L(L−1)))
#   shuffle              no closed form; shown without a theory curve
#
#     julia --project=scripts scripts/asep_fundamental_diagram.jl
#     julia --project=scripts scripts/asep_fundamental_diagram.jl --device gpu --L 1000 --replicas 32

include("common.jl")

opt = options((L=500, steps=2000, burnin=1000, replicas=8, q=[1.0, 0.5, 0.2], drho=0.02, seed=1, device="auto"),
              "Fundamental diagrams of the ASEP on a ring for all five update schemes.")

ρs = collect(opt.drho:opt.drho:1.0 - opt.drho / 2)
ncols = length(ρs) * length(opt.q) * opt.replicas
device = choose_device(opt.device, opt.L * ncols)

theory(::Parallel, ρ, q, L) = J_parallel_asep(ρ, q)
theory(::Sequential, ρ, q, L) = J_parallel_asep(ρ, q)
theory(::BackwardSequential, ρ, q, L) = J_backward_sequential(ρ, q)
theory(::RandomSequential, ρ, q, L) = J_random_sequential(ρ, q; L)
theory(::Shuffle, ρ, q, L) = NaN

results = Dict{Any,Any}()
for scheme in ALL_SCHEMES
    b = RoadBatch(opt.L; model=ASEP.(opt.q), density=ρs, replicas=opt.replicas, seed=opt.seed, device)
    timed("$(scheme_name(scheme))") do
        run!(b, opt.steps, scheme; burnin=opt.burnin)
    end
    s = summarize(b, current(b))
    results[scheme] = s
    q = hopping_probability.(s.model)
    write_table("asep_fd_" * replace(scheme_name(scheme), " " => "_"), ["q", "density", "J_mean", "J_sem", "J_exact"],
                q, s.density, s.mean, s.sem, theory.(Ref(scheme), s.density, q, opt.L))
end

# --- figure: one panel per scheme, plus a comparison of all schemes at one q
ρfine = range(0, 1; length=301)
fig = Figure(size=(860, 560))
positions = [(1, 1), (1, 2), (1, 3), (2, 1), (2, 2)]
for (scheme, (r, c)) in zip(ALL_SCHEMES, positions)
    s = results[scheme]
    ax = Axis(fig[r, c]; title=scheme_name(scheme), xlabel=r == 2 ? L"\mathrm{density}\ \rho" : "",
              ylabel=c == 1 ? L"\mathrm{current}\ J" : "", limits=(0, 1, 0, 0.52))
    for (i, q) in enumerate(opt.q)
        sel = hopping_probability.(s.model) .≈ q         # ≈: 1 - 0.8 is not exactly 0.2
        if !(scheme isa Shuffle) && !(scheme isa BackwardSequential && q == 1)
            theory!(ax, ρfine, theory.(Ref(scheme), ρfine, q, nothing); i)
        end
        simulation!(ax, s.density[sel], s.mean[sel], s.sem[sel]; i, label=L"q = %$(fmt(q))", markersize=5)
    end
end
# comparison panel at the middle q
qc = opt.q[cld(length(opt.q), 2)]
ax = Axis(fig[2, 3]; title=L"\mathrm{all\ schemes},\ q = %$(fmt(qc))", xlabel=L"\mathrm{density}\ \rho", limits=(0, 1, nothing, nothing))
for (i, scheme) in enumerate(ALL_SCHEMES)
    s = results[scheme]
    sel = hopping_probability.(s.model) .≈ qc
    scatterlines!(ax, s.density[sel], s.mean[sel]; color=SERIES[i], marker=MARKERS[i], markersize=5, linewidth=1,
                  label=scheme_name(scheme))
end
axislegend(ax; position=:cb, labelsize=10, rowgap=0)
Legend(fig[3, 1:2], [[LineElement(color=SERIES[i]), MarkerElement(color=SERIES[i], marker=MARKERS[i])] for i in eachindex(opt.q)],
       [L"q = %$(fmt(q))" for q in opt.q]; orientation=:horizontal, tellwidth=false)
Label(fig[3, 3], "markers: simulation ± 1 s.e.m.\nlines: exact result"; fontsize=11, color=INK_SECONDARY, tellwidth=false)
save_figure(fig, "asep_fundamental_diagrams"; dir=FIGURES)
