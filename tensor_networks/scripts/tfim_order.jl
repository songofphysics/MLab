# Transverse-field Ising chain: long-range order, Binder cumulant and ν.
#
# (a) ⟨M²⟩ against g: ordered (M² → 1/4) for small g, disordered for large g;
# (b) the Binder cumulant U_L near g = 1/2: the curves of different L cross
#     at the critical point;
# (c) scaling collapse U_L against (g - g_c)/g_c · L^{1/ν}, which fixes ν.
#
#     bash run.sh tfim_order [--Ls 40,60,80,100] [--maxdim 200] [--device auto]

include("common.jl")

opts = options((Ls=[40, 60, 80, 100], maxdim=200, gc=0.5, window=0.03, device="auto", precision="64"),
               "TFIM order parameter, Binder cumulant and the exponent ν")
T = precision_type(opts.precision)
dev = choose_device(opts.device; maxdim=opts.maxdim)
set = DMRGSettings(maxdim=[10, 20, 40, 80, opts.maxdim], cutoff=T == Float64 ? 1e-10 : 1e-7,
                   energy_tol=T == Float64 ? 1e-11 : 1e-6)
gs = sort(unique(round.([0.0:0.025:1.0; 0.44:0.0025:0.56]; digits=4)))

# ground states in the even sector, warm-started along g; measure as we go
function order_scan(L)
    s = tfim_sites(L)
    M2op = magnetisation_mpo(s, TFIM_ORDER_OP)
    prep(x) = on_device(with_eltype(T, x), dev)
    measure(r) = (ψ = with_eltype(Float64, on_device(r.psi, :cpu));
                  m = moments(ψ, M2op);
                  (; r.energy, m.M2, m.M4, U=binder(m.M2, m.M4), S=entanglement_entropy(ψ, L ÷ 2), r.maxlinkdim))
    # the GPU runs one scan at a time; the CPU splits the g list over threads
    return scan(g -> prep(tfim_mpo(s, g)), gs, () -> prep(tfim_product_state(s, :even)), set;
                threads=dev === :gpu ? 1 : Threads.nthreads(), measure)
end

res = Dict{Int,Any}()
for L in opts.Ls
    t = @elapsed res[L] = order_scan(L)
    dE = maximum(abs(r.energy - tfim_free_fermion(L, g).energy) for (g, r) in zip(gs, res[L]))
    @printf("L = %3d: %d fields in %.1f s, largest χ %d, largest energy error vs exact %.1e\n",
            L, length(gs), t, maximum(r.maxlinkdim for r in res[L]), dE)
end

U = hcat([[r.U for r in res[L]] for L in opts.Ls]...)
column(f) = [getfield(r, f) for L in opts.Ls for r in res[L]]
write_table("tfim_order", ["L", "g", "M2", "M4", "U", "S_half", "chi"],
            [L for L in opts.Ls for _ in gs], [g for _ in opts.Ls for g in gs],
            column(:M2), column(:M4), column(:U), column(:S), column(:maxlinkdim))

# crossings of neighbouring sizes, and the collapse
println("Binder crossings of neighbouring sizes:")
fine = findall(g -> 0.44 <= g <= 0.56, gs)
for k in 1:length(opts.Ls)-1
    x = crossing(gs[fine], U[fine, k], U[fine, k+1])
    @printf("  L = %d and %d cross at g = %s\n", opts.Ls[k], opts.Ls[k+1], x === nothing ? "-" : @sprintf("%.4f", x))
end
ν = collapse_nu(gs, U, opts.Ls; gc=opts.gc, window=opts.window, range=(0.6, 1.6))
@printf("scaling collapse: ν = %.3f ± %.3f (exact 1)\n", ν.value, ν.error)
write_table("tfim_nu", ["nu", "nu_err", "gc", "window"], [ν.value], [ν.error], [opts.gc], [opts.window])

# ---- figure
fig = Figure(size=WIDE)
ax1 = Axis(fig[1, 1]; xlabel=L"transverse field $g$", ylabel=L"$\langle M_z^2 \rangle$", title="(a) order parameter")
ax2 = Axis(fig[1, 2]; xlabel=L"transverse field $g$", ylabel=L"Binder cumulant $U_L$", title="(b) Binder cumulant")
ax3 = Axis(fig[1, 3]; xlabel=L"(g - g_c)\, L^{1/\nu} / g_c", ylabel=L"U_L", title=@sprintf("(c) collapse, ν = %.2f", ν.value))
coarse = findall(g -> isapprox(g / 0.025, round(g / 0.025); atol=1e-6), gs)
for (i, L) in enumerate(opts.Ls)
    lbl = L"L = %$L"
    lines!(ax1, gs, [r.M2 for r in res[L]]; color=SERIES[i], linewidth=1)
    scatter!(ax1, gs[coarse], [res[L][k].M2 for k in coarse]; color=SERIES[i], marker=MARKERS[i], markersize=6, label=lbl)
    lines!(ax2, gs[fine], U[fine, i]; color=SERIES[i], linewidth=1)
    scatter!(ax2, gs[fine], U[fine, i]; color=SERIES[i], marker=MARKERS[i], markersize=6, label=lbl)
    x = (gs[fine] .- opts.gc) ./ opts.gc .* L^(1 / ν.value)
    scatter!(ax3, x, U[fine, i]; color=SERIES[i], marker=MARKERS[i], markersize=6, label=lbl)
end
hlines!(ax1, [0.25]; color=THEORY_GREY, linestyle=:dash)
vlines!(ax2, [opts.gc]; color=THEORY_GREY, linestyle=:dash)
xlims!(ax3, -3, 3)
axislegend(ax1; position=:rt)
axislegend(ax3; position=:lb)
save_figure(fig, "tfim_order"; dir=FIGURES)
