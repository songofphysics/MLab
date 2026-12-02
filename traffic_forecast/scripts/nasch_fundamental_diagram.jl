# Fundamental diagrams J(ρ) of the NaSch model and of VDR on a ring
# (report Figures 2.3 and 2.5).
#
# The current is measured (J = total distance travelled / (L · T)) after a
# burn-in, and averaged over independent replicas; error bars are ±1 standard
# error. The dashed grey line is the exact result without dawdling (p = 0),
# J = min(vmax ρ, 1 − ρ): free flow on the left, jammed traffic on the right.
#
#     julia --project=scripts scripts/nasch_fundamental_diagram.jl
#     julia --project=scripts scripts/nasch_fundamental_diagram.jl --device gpu --L 2000 --replicas 32

include("common.jl")

opt = options((L=500, steps=2000, burnin=2000, replicas=8, p=[0.2, 0.5, 0.8], vmax_nasch=5, vmax_vdr=7, p0=0.8,
               drho=0.02, scheme="parallel", seed=1, device="auto"),
              "Fundamental diagrams of NaSch and VDR on a ring.")

scheme = scheme_from_name(opt.scheme)
ρs = collect(opt.drho:opt.drho:1.0 - opt.drho / 2)
families = [("NaSch", L"\mathrm{NaSch},\ v_\mathrm{max} = %$(opt.vmax_nasch)", [NaSch(vmax=opt.vmax_nasch, p=p) for p in opt.p], opt.vmax_nasch),
            ("VDR", L"\mathrm{VDR},\ v_\mathrm{max} = %$(opt.vmax_vdr),\ p_0 = %$(fmt(opt.p0))",
             [VDR(vmax=opt.vmax_vdr, p=p, p0=opt.p0) for p in opt.p], opt.vmax_vdr)]
device = choose_device(opt.device, opt.L * length(ρs) * 2length(opt.p) * opt.replicas)

fig = Figure(size=WIDE)
ρfine = range(0, 1; length=401)
for (k, (tag, title, models, vmax)) in enumerate(families)
    b = RoadBatch(opt.L; model=models, density=ρs, replicas=opt.replicas, seed=opt.seed, device)
    timed("$tag ($(scheme_name(scheme)))") do
        run!(b, opt.steps, scheme; burnin=opt.burnin)
    end
    s = summarize(b, current(b))
    write_table(lowercase(tag) * "_fd", ["p", "p0", "vmax", "density", "J_mean", "J_sem"],
                getfield.(s.model, :p), getfield.(s.model, :p0), getfield.(s.model, :vmax), s.density, s.mean, s.sem)

    ax = Axis(fig[1, k]; title, xlabel=L"\mathrm{density}\ \rho", ylabel=k == 1 ? L"\mathrm{current}\ J" : "",
              limits=(0, 1, 0, nothing))
    theory!(ax, ρfine, J_deterministic_nasch.(ρfine, vmax); label=L"p = 0\ \mathrm{(exact)}")
    for (i, m) in enumerate(models)
        sel = s.model .== Ref(m)
        simulation!(ax, s.density[sel], s.mean[sel], s.sem[sel]; i, label=L"p = %$(fmt(m.p))", markersize=5)
    end
    axislegend(ax; position=:rt)
end
Label(fig[0, :], "$(scheme_name(scheme)) update, L = $(opt.L); markers: simulation ± 1 s.e.m., dashed: exact result for p = 0";
      fontsize=12, color=INK_SECONDARY)
save_figure(fig, "nasch_vdr_fundamental_diagrams"; dir=FIGURES)
