# Spin-1 chain: the string order parameter across θ, and the critical point θ_c.
#
# For each θ we take the ground state and measure the string correlator
# between two bulk sites a distance L/2 apart (centred, so the edges do not
# spoil it). It is -4/9 at the AKLT point, stays finite in the whole Haldane
# phase, and goes to zero at θ_c = -π/4 (the Takhtajan–Babujian point), below
# which the chain dimerises.
#
#     bash run.sh string_order [--Ls 40,80] [--maxdim 100] [--device auto]

include("common.jl")

opts = options((Ls=[40, 80], maxdim=100, device="auto", precision="64"),
               "String order of the spin-1 chain against θ")
T = precision_type(opts.precision)
dev = choose_device(opts.device; maxdim=opts.maxdim)
set = DMRGSettings(maxdim=[10, 20, 40, 80, opts.maxdim], cutoff=T == Float64 ? 1e-10 : 1e-7,
                   energy_tol=T == Float64 ? 1e-10 : 1e-6)
θs = sort(unique(round.([-π/2:0.1:0.5; -π/4-0.09:0.03:-π/4+0.09; θ_AKLT]; digits=6)))

strings = zeros(length(θs), length(opts.Ls))
for (k, L) in enumerate(opts.Ls)
    s = blbq_sites(L)
    prep(x) = on_device(with_eltype(T, x), dev)
    i, j = bulk_pairs(L, (L ÷ 2,))[1]
    measure(r) = string_correlator(with_eltype(Float64, on_device(r.psi, :cpu)), i, j)
    t = @elapsed strings[:, k] = scan(θ -> prep(blbq_mpo(s, θ)), θs, () -> prep(blbq_product_state(s)), set;
                                      threads=dev === :gpu ? 1 : Threads.nthreads(), measure)
    @printf("L = %3d: %d angles in %.1f s; at the AKLT point C = %.6f\n", L, length(θs), t,
            strings[findfirst(≈(θ_AKLT; atol=1e-6), θs), k])
    flush(stdout)
end
write_table("string_order", ["L", "theta", "string"], [L for L in opts.Ls for _ in θs],
            [θ for _ in opts.Ls for θ in θs], vec(strings))

# ---- figure
fig = Figure(size=SINGLE .* (1.3, 1.1))
ax = Axis(fig[1, 1]; xlabel=L"\theta", ylabel=L"string correlator $\mathcal{C}^{\mathrm{string}}_{i,\,i+L/2}$",
          xticks=([-π / 2, -π / 4, 0, θ_AKLT], [L"-\pi/2", L"-\pi/4", L"0", L"\arctan\frac{1}{3}"]))
vlines!(ax, [-π / 4]; color=THEORY_GREY, linestyle=:dash)
vlines!(ax, [θ_AKLT]; color=THEORY_GREY, linestyle=:dot)
hlines!(ax, [-4 / 9]; color=THEORY_GREY, linestyle=:dash, label=L"-4/9")
for (i, L) in enumerate(opts.Ls)
    lines!(ax, θs, strings[:, i]; color=SERIES[i], linewidth=1)
    scatter!(ax, θs, strings[:, i]; color=SERIES[i], marker=MARKERS[i], markersize=6, label=L"L = %$L")
end
axislegend(ax; position=:rt)
save_figure(fig, "string_order"; dir=FIGURES)
