# The AKLT point of the spin-1 chain, tan θ = 1/3.
#
# DMRG finds the ground state with bond dimension 2 (as the exact AKLT
# construction predicts) and the exact energy. Then two of its hallmarks:
# (a) in the S^z = 1 sector the extra half spin sits at the two ends: the
#     magnetisation ⟨S^z_i⟩ piles up near each edge, ≈ 1/2 per edge;
# (b) the ordinary spin correlation decays fast, |⟨S^z_i S^z_{i+r}⟩| = (4/3)(1/3)^r,
#     while the string correlator stays at -4/9 at every distance.
#
#     bash run.sh aklt [--L 100] [--device auto]

include("common.jl")

opts = options((L=100, rmax=30, device="auto"), "Ground state of the AKLT chain")
L = opts.L
dev = choose_device(opts.device; maxdim=16)
set = DMRGSettings(maxdim=[4, 8, 16], cutoff=1e-12, energy_tol=1e-12)
s = blbq_sites(L)
H = blbq_mpo(s, θ_AKLT)
prep(x) = on_device(x, dev)

r0 = ground_state(prep(H), prep(blbq_product_state(s)), set)
r1 = ground_state(prep(H), prep(blbq_product_state(s; Sz=1)), set)
ψ0, ψ1 = on_device(r0.psi, :cpu), on_device(r1.psi, :cpu)
@printf("S^z = 0: E = %.10f (exact %.10f), largest χ = %d, Schmidt weights at the middle: %s\n",
        r0.energy, aklt_energy(L), maxlinkdim(ψ0), join((@sprintf("%.4f", p) for p in schmidt_probabilities(ψ0, L ÷ 2)[1:2]), ", "))
@printf("S^z = 1: E = %.10f, gap to S^z = 0 %.1e (edge states are degenerate as L → ∞)\n", r1.energy, r1.energy - r0.energy)

# (a) edge magnetisation
mz = real.(expect(ψ1, "Sz"))
@printf("edge magnetisation: Σ_{i ≤ L/2} ⟨S^z⟩ = %.4f, Σ_{i > L/2} ⟨S^z⟩ = %.4f\n", sum(mz[1:L÷2]), sum(mz[L÷2+1:end]))

# (b) correlations from the middle of the chain
i0 = L ÷ 2 - opts.rmax ÷ 2
rs = 1:opts.rmax
zz = real.(correlation_matrix(ψ0, "Sz", "Sz"; sites=i0:i0+opts.rmax))[1, 2:end]
str = [string_correlator(ψ0, i0, i0 + r) for r in rs]
@printf("string order at r = 2 … %d: between %.6f and %.6f (exact -4/9 = %.6f)\n", opts.rmax,
        minimum(str[2:end]), maximum(str[2:end]), -4 / 9)

write_table("aklt_edge", ["site", "Sz"], 1:L, mz)
write_table("aklt_correlations", ["r", "SzSz", "string", "SzSz_exact"], rs, zz, str, (4 / 3) .* (-1 / 3) .^ rs)

# ---- figure
fig = Figure(size=WIDE)
ax1 = Axis(fig[1, 1]; xlabel=L"site $i$", ylabel=L"\langle S^z_i \rangle", title=L"(a) the $S^z = 1$ state: two half spins at the edges")
ax2 = Axis(fig[1, 2]; xlabel=L"distance $r = |i - j|$", ylabel="correlation", title="(b) hidden order", yscale=log10)
lines!(ax1, 1:L, mz; color=SERIES[1], linewidth=1)
scatter!(ax1, 1:L, mz; color=SERIES[1], markersize=5)
ok = abs.(zz) .> 1e-14
theory!(ax2, rs, (4 / 3) .* (1 / 3) .^ rs; i=1)
scatter!(ax2, rs[ok], abs.(zz[ok]); color=SERIES[1], marker=MARKERS[1], markersize=7, label=L"|\langle S^z_i S^z_j \rangle|")
theory!(ax2, rs, fill(4 / 9, length(rs)); i=2)
scatter!(ax2, rs, abs.(str); color=SERIES[2], marker=MARKERS[2], markersize=7, label=L"|\mathcal{C}^{\mathrm{string}}_{ij}|")
lines!(ax2, [NaN], [NaN]; color=THEORY_GREY, label="exact")
ylims!(ax2, 1e-12, 2)
axislegend(ax2; position=:lb, merge=true)
save_figure(fig, "aklt"; dir=FIGURES)
