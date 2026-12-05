# Transverse-field Ising chain at the critical point g = 1/2: the central charge.
#
# (a) half-chain entropy of many system sizes against ln L, with slope c/6;
# (b) one ground state (the largest L): entropy of every cut against the
#     Calabrese–Cardy chord length ln[(2L/π) sin(πl/L)], again with slope c/6.
# DMRG as markers, the exact free-fermion entropies as lines.
#
#     bash run.sh tfim_entropy [--Ls 20,30,...,120] [--maxdim 200] [--device auto]

include("common.jl")

opts = options((Ls=collect(20:10:120), g=0.5, maxdim=200, skip=4, device="auto", precision="64"),
               "TFIM entanglement at the critical point and the central charge")
T = precision_type(opts.precision)
dev = choose_device(opts.device; maxdim=opts.maxdim)
set = DMRGSettings(maxdim=[10, 20, 40, 80, opts.maxdim], cutoff=T == Float64 ? 1e-10 : 1e-7,
                   energy_tol=T == Float64 ? 1e-11 : 1e-6)

profiles = Dict{Int,Vector{Float64}}()
for L in opts.Ls
    s = tfim_sites(L)
    prep(x) = on_device(with_eltype(T, x), dev)
    t = @elapsed r = ground_state(prep(tfim_mpo(s, opts.g)), prep(tfim_product_state(s, :even)), set)
    profiles[L] = entanglement_profile(with_eltype(Float64, on_device(r.psi, :cpu)))
    ex = tfim_entropy_profile(L, opts.g)
    @printf("L = %3d: %5.1f s, χ = %3d, S(L/2) = %.6f (exact %.6f)\n", L, t, r.maxlinkdim, profiles[L][L÷2], ex[L÷2])
end

half = [profiles[L][L÷2] for L in opts.Ls]
half_exact = [tfim_entropy_profile(L, opts.g)[L÷2] for L in opts.Ls]
c1 = central_charge_sizes(opts.Ls, half)
c1ex = central_charge_sizes(opts.Ls, half_exact)
Lmax = maximum(opts.Ls)
c2 = central_charge_profile(profiles[Lmax]; L=Lmax, skip=opts.skip)
c2ex = central_charge_profile(tfim_entropy_profile(Lmax, opts.g); L=Lmax, skip=opts.skip)
@printf("half-chain entropies of %d sizes: c = %.3f ± %.3f (exact entropies give %.3f; theory 1/2)\n",
        length(opts.Ls), c1.c, c1.c_err, c1ex.c)
@printf("one state, L = %d, all cuts:     c = %.3f ± %.3f (exact entropies give %.3f)\n", Lmax, c2.c, c2.c_err, c2ex.c)

write_table("tfim_entropy_sizes", ["L", "S_half", "S_half_exact"], opts.Ls, half, half_exact)
write_table("tfim_entropy_profile", ["l", "S", "S_exact", "chord"], 1:Lmax-1, profiles[Lmax],
            tfim_entropy_profile(Lmax, opts.g), chord_length.(1:Lmax-1, Lmax))
write_table("tfim_central_charge", ["method", "c", "c_err"], ["sizes", "profile"], [c1.c, c2.c], [c1.c_err, c2.c_err])

# ---- figure
fig = Figure(size=WIDE)
ax1 = Axis(fig[1, 1]; xlabel=L"\ln L", ylabel=L"half-chain entropy $S_{\mathrm{vN}}(L/2)$",
           title=@sprintf("(a) many sizes, c = %.3f", c1.c))
ax2 = Axis(fig[1, 2]; xlabel=L"\ln\left[\frac{2L}{\pi}\sin\frac{\pi l}{L}\right]", ylabel=L"S_{\mathrm{vN}}(l)",
           title=@sprintf("(b) one state, L = %d, c = %.3f", Lmax, c2.c))
lnL = log.(opts.Ls)
theory!(ax1, lnL, c1.fit.intercept .+ c1.fit.slope .* lnL; label="fit")
scatter!(ax1, lnL, half_exact; color=:white, strokecolor=SERIES[2], strokewidth=1.2, markersize=10, label="exact")
scatter!(ax1, lnL, half; color=SERIES[1], markersize=6, label="DMRG")
x = chord_length.(1:Lmax-1, Lmax)
theory!(ax2, x, c2.fit.intercept .+ c2.fit.slope .* x; label="fit")
scatter!(ax2, x, tfim_entropy_profile(Lmax, opts.g); color=:white, strokecolor=SERIES[2], strokewidth=1.2, markersize=10, label="exact")
scatter!(ax2, x, profiles[Lmax]; color=SERIES[1], markersize=6, label="DMRG")
axislegend(ax1; position=:lt)
axislegend(ax2; position=:lt)
save_figure(fig, "tfim_entropy"; dir=FIGURES)
