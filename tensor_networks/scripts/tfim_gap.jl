# Transverse-field Ising chain: the energy gap and the dynamical exponent z.
#
# The gap ΔE is the difference between the lowest energies of the odd and
# the even spin-flip sector, two ground-state DMRG runs. (The manual's
# alternative, an excited state orthogonal to the ground state, gives the same
# number; test/test_models.jl checks that.)
#
# (a) ΔE against g, DMRG as markers and the exact free-fermion gap as lines;
# (b) scaling collapse L^z ΔE against (g - g_c)/g_c · L^{1/ν}, which fixes z.
#
#     bash run.sh tfim_gap [--Ls 40,60,80,100] [--nu 0] [--device auto]
# --nu 0 (the default) takes ν from data/tfim_nu.csv (written by tfim_order), or 1.

include("common.jl")

opts = options((Ls=[40, 60, 80, 100], maxdim=200, gc=0.5, window=0.03, nu=0.0, device="auto", precision="64"),
               "TFIM energy gap and the exponent z")
T = precision_type(opts.precision)
dev = choose_device(opts.device; maxdim=opts.maxdim)
set = DMRGSettings(maxdim=[10, 20, 40, 80, opts.maxdim], cutoff=T == Float64 ? 1e-10 : 1e-7,
                   energy_tol=T == Float64 ? 1e-11 : 1e-6)
gs = sort(unique(round.([0.2:0.02:1.0; 0.44:0.0025:0.56]; digits=4)))

ν = opts.nu
if ν <= 0
    f = joinpath(DATA, "tfim_nu.csv")
    ν = isfile(f) ? readdlm(f, ','; skipstart=1)[1, 1] : 1.0
end
@printf("using ν = %.3f\n", ν)

function sector_energies(L, parity)
    s = tfim_sites(L)
    prep(x) = on_device(with_eltype(T, x), dev)
    r = scan(g -> prep(tfim_mpo(s, g)), gs, () -> prep(tfim_product_state(s, parity)), set;
             threads=dev === :gpu ? 1 : Threads.nthreads(), measure=r -> r.energy)
    return Float64.(r)
end

gap = zeros(length(gs), length(opts.Ls))
exact = similar(gap)
for (k, L) in enumerate(opts.Ls)
    t = @elapsed gap[:, k] = abs.(sector_energies(L, :odd) .- sector_energies(L, :even))
    exact[:, k] = [tfim_free_fermion(L, g).gap for g in gs]
    big = exact[:, k] .> 1e-6        # deep in the ordered phase the gap is below DMRG's accuracy
    @printf("L = %3d: %.1f s, largest gap error vs exact %.1e (where ΔE > 1e-6)\n",
            L, t, maximum(abs.(gap[big, k] .- exact[big, k])))
end
write_table("tfim_gap", ["L", "g", "gap", "gap_exact"], [L for L in opts.Ls for _ in gs],
            [g for _ in opts.Ls for g in gs], vec(gap), vec(exact))

z = collapse_z(gs, gap, opts.Ls; ν, gc=opts.gc, window=opts.window, range=(0.5, 1.5))
zex = collapse_z(gs, exact, opts.Ls; ν=1.0, gc=opts.gc, window=opts.window, range=(0.5, 1.5))
@printf("scaling collapse: z = %.3f ± %.3f (exact gaps with ν = 1 give %.3f; theory 1)\n", z.value, z.error, zex.value)
write_table("tfim_z", ["z", "z_err", "nu"], [z.value], [z.error], [ν])

# ---- figure
fig = Figure(size=WIDE)
ax1 = Axis(fig[1, 1]; xlabel=L"transverse field $g$", ylabel=L"energy gap $\Delta E$", title="(a) gap", yscale=log10)
ax2 = Axis(fig[1, 2]; xlabel=L"(g - g_c)\, L^{1/\nu} / g_c", ylabel=L"L^z\, \Delta E", title=@sprintf("(b) collapse, z = %.2f", z.value),
           yscale=log10)
fine = findall(g -> abs(g - opts.gc) <= opts.window, gs)
for (i, L) in enumerate(opts.Ls)
    ok = exact[:, i] .> 1e-6
    theory!(ax1, gs[ok], exact[ok, i]; i)
    scatter!(ax1, gs[ok], gap[ok, i]; color=SERIES[i], marker=MARKERS[i], markersize=6, label=L"L = %$L")
    scatter!(ax2, (gs[fine] .- opts.gc) ./ opts.gc .* L^(1 / ν), gap[fine, i] .* L^z.value;
             color=SERIES[i], marker=MARKERS[i], markersize=6, label=L"L = %$L")
end
vlines!(ax1, [opts.gc]; color=THEORY_GREY, linestyle=:dash)
lines!(ax1, [NaN], [NaN]; color=THEORY_GREY, label="exact (free fermions)")
axislegend(ax1; position=:rb, merge=true)
axislegend(ax2; position=:lt)
save_figure(fig, "tfim_gap"; dir=FIGURES)
