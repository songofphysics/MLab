# Spin-1 chain at the critical point θ_c = -π/4: the central charge.
#
# Theory (the SU(2)₂ Wess–Zumino–Witten model) says c = 3/2. Two ways to see it:
# (a) the half-chain entropy of several system sizes against ln L;
# (b) one ground state: the entropy of every cut against the chord length.
# With open ends the entropy alternates between even and odd cuts (the chain
# wants to form singlets on alternate bonds), so the fits use even cuts only.
# The critical chain needs a large bond dimension; (b) is repeated with a
# growing χ to show the estimate converging. This is the expensive script and
# the one where the GPU can help.
#
#     bash run.sh blbq_entropy [--Ls 20,40,60,80] [--maxdims 64,128,256] [--device auto]

include("common.jl")

opts = options((Ls=[20, 40, 60, 80], maxdims=[64, 128, 256], skip=4, device="auto", precision="64"),
               "Entanglement of the critical spin-1 chain and its central charge")
T = precision_type(opts.precision)
χmax = maximum(opts.maxdims)
dev = choose_device(opts.device; maxdim=χmax)
θc = -π / 4
tol = T == Float64 ? (cutoff=1e-10, energy_tol=1e-9) : (cutoff=1e-7, energy_tol=1e-6)
prep(x) = on_device(with_eltype(T, x), dev)
tocpu(ψ) = with_eltype(Float64, on_device(ψ, :cpu))

even_cuts(L) = 2:2:L-2

# (a) several sizes at the largest bond dimension
half = Float64[]
for L in opts.Ls
    s = blbq_sites(L)
    set = DMRGSettings(maxdim=[10, 20, 50, 100, χmax], nsweeps=30; tol...)
    t = @elapsed r = ground_state(prep(blbq_mpo(s, θc)), prep(blbq_product_state(s)), set)
    push!(half, entanglement_entropy(tocpu(r.psi), L ÷ 2))
    @printf("L = %3d: %6.1f s, %2d sweeps, χ = %d, truncation %.1e, S(L/2) = %.5f\n",
            L, t, r.sweeps, r.maxlinkdim, r.truncation, half[end])
    flush(stdout)
end
# L/2 is even only when L is a multiple of 4; keep the sizes consistent
c1 = central_charge_sizes(opts.Ls, half)
@printf("half-chain entropies: c = %.3f ± %.3f (theory 3/2)\n", c1.c, c1.c_err)

# (b) one size, growing χ (each run starts from the previous state)
Lmax = maximum(opts.Ls)
s = blbq_sites(Lmax)
H = prep(blbq_mpo(s, θc))
ψ = prep(blbq_product_state(s))
profiles = Dict{Int,Vector{Float64}}()
cχ = Float64[]
times = Float64[]
for χ in sort(opts.maxdims)
    set = DMRGSettings(maxdim=[min(χ, 50), min(χ, 100), χ], nsweeps=20; tol...)
    t = @elapsed r = ground_state(H, ψ, set)
    global ψ = r.psi
    profiles[χ] = entanglement_profile(tocpu(ψ))
    c = central_charge_profile(profiles[χ]; L=Lmax, cuts=even_cuts(Lmax), skip=opts.skip)
    push!(cχ, c.c); push!(times, t)
    @printf("L = %d, χ = %4d: %6.1f s, E = %.10f, c (even cuts) = %.3f ± %.3f\n", Lmax, χ, t, r.energy, c.c, c.c_err)
    flush(stdout)
end
c2 = central_charge_profile(profiles[χmax]; L=Lmax, cuts=even_cuts(Lmax), skip=opts.skip)

write_table("blbq_entropy_sizes", ["L", "S_half"], opts.Ls, half)
write_table("blbq_entropy_profile", ["l", ["S_chi$(χ)" for χ in sort(opts.maxdims)]...], 1:Lmax-1,
            [profiles[χ] for χ in sort(opts.maxdims)]...)
write_table("blbq_central_charge", ["chi", "c_profile", "seconds"], sort(opts.maxdims), cχ, times)

# ---- figure
fig = Figure(size=WIDE)
ax1 = Axis(fig[1, 1]; xlabel=L"cut position $l$", ylabel=L"S_{\mathrm{vN}}(l)",
           title=@sprintf("(a) θ = -π/4, L = %d, χ = %d", Lmax, χmax))
ax2 = Axis(fig[1, 2]; xlabel=L"\ln\left[\frac{2L}{\pi}\sin\frac{\pi l}{L}\right]", ylabel=L"S_{\mathrm{vN}}(l)",
           title=@sprintf("(b) even cuts, c = %.2f (sizes: %.2f)", c2.c, c1.c))
P = profiles[χmax]
ev, od = collect(even_cuts(Lmax)), collect(1:2:Lmax-1)
scatter!(ax1, ev, P[ev]; color=SERIES[1], marker=MARKERS[1], markersize=6, label="even l")
scatter!(ax1, od, P[od]; color=SERIES[2], marker=MARKERS[2], markersize=6, label="odd l")
axislegend(ax1; position=:cb)
x = chord_length.(ev, Lmax)
theory!(ax2, x, c2.fit.intercept .+ c2.fit.slope .* x; label="fit")
for (i, χ) in enumerate(sort(opts.maxdims))
    scatter!(ax2, x, profiles[χ][ev]; color=SERIES[i], marker=MARKERS[i], markersize=6, label=L"\chi = %$χ")
end
axislegend(ax2; position=:lt)
save_figure(fig, "blbq_entropy"; dir=FIGURES)
