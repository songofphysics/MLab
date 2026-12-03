# Tasks 3, 4 and 5: magnetisation, spreading of correlations and entanglement
# after a quench from the fully polarised state.
#
#   Task 3: h_z = 0 and a few transverse fields 0 < h_x < 1  (no confinement)
#   Task 4: h_x = 0.2 and a few longitudinal fields 0 < h_z < 0.5 (confinement)
#   Task 5: entanglement entropy of the half chain for both
#
# All six parameter sets evolve together as one batch (one kernel launch per
# gate layer for all of them). At every sample time we record, from that
# single evolution:
#   M(t)   = (1/L) Σ_i ⟨Z_i⟩
#   C(x,t) = (1/L) Σ_i [⟨Z_i Z_{i+x}⟩ − ⟨Z_i⟩⟨Z_{i+x}⟩]   for all x
#   S(t)   = half-chain entanglement entropy
# The old notebook re-ran the evolution once for every x, and its entropy kept
# only the last Schmidt value.
#
#     julia --project=scripts scripts/quench_dynamics.jl
#     julia --project=scripts scripts/quench_dynamics.jl --L 20 --device gpu

include("common.jl")

opt = options((L=16, J=1.0, hx_scan=[0.25, 0.5, 0.75], hz_scan=[0.15, 0.3, 0.45], hx_fixed=0.2,
               tmax=25.0, dt=0.1, every=0.1, initial="up", device="auto"),
              "Quench dynamics: magnetisation, C(x,t) and entanglement entropy (Tasks 3–5).")

hx = vcat(opt.hx_scan, fill(opt.hx_fixed, length(opt.hz_scan)))
hz = vcat(zeros(length(opt.hx_scan)), opt.hz_scan)
B = length(hx)
n3 = length(opt.hx_scan)
L = opt.L
device = choose_device(opt.device; L, batch=B)
ch = IsingChain(L; J=opt.J, hx, hz)
ψ = initial_state(opt.initial, L; batch=B, device)
st = TrotterStepper(ch, opt.dt, ψ)
ws = ObservableWorkspace(ψ)
k = round(Int, opt.every / opt.dt)
isapprox(k * opt.dt, opt.every; atol=1e-9) || error("--every must be a multiple of --dt")
nt = round(Int, opt.tmax / opt.every)
ts = collect(0:nt) .* opt.every

M = zeros(nt + 1, B)
S = zeros(nt + 1, B)
C = zeros(L, nt + 1, B)            # (x + 1, time, column)
function measure!(j)
    Mi = magnetisation(ψ; ws)
    M[j, :] .= vec(sum(Mi; dims=1)) ./ L
    C[:, j, :] .= correlation_profile(ψ; ws, M=Mi)
    S[j, :] .= entanglement_entropy(ψ)
end
timed("evolution and measurements ($(nt) samples)") do
    measure!(1)
    for j in 2:(nt + 1)
        evolve!(ψ, st, k)
        measure!(j)
    end
end
labels = ["hx=$(fmt(hx[c]))_hz=$(fmt(hz[c]))" for c in 1:B]
write_table("quench_magnetisation", vcat("t", ["M_" * l for l in labels]), ts, M)
write_table("quench_entropy", vcat("t", ["S_" * l for l in labels]), ts, S)
xs = 0:(L - 1)
write_table("quench_correlations", vcat(["t", "x"], ["C_" * l for l in labels]),
            repeat(ts; inner=L), repeat(collect(xs), nt + 1), reshape(C, L * (nt + 1), B))

# --- figures -----------------------------------------------------------------
tl = L"\mathrm{time}\ t\ (1/J)"
lab3 = [L"h_x = %$(fmt(h))" for h in opt.hx_scan]
lab4 = [L"h_z = %$(fmt(h))" for h in opt.hz_scan]
init = opt.initial == "up" ? L"|0\cdots0\rangle" : L"|1\cdots1\rangle"

fig = Figure(size=(860, 370))
ax1 = Axis(fig[1, 1]; xlabel=tl, ylabel=L"M(t) = \langle Z_i \rangle", title=L"h_z = 0\ \mathrm{(no\ confinement)}")
for c in 1:n3
    lines!(ax1, ts, M[:, c]; color=SERIES[c], label=lab3[c])
end
Legend(fig[2, 1], ax1; orientation=:horizontal, framevisible=false)
ax2 = Axis(fig[1, 2]; xlabel=tl, ylabel=L"M(t)", title=L"h_x = %$(fmt(opt.hx_fixed))\ \mathrm{(confinement)}")
for c in (n3 + 1):B
    lines!(ax2, ts, M[:, c]; color=SERIES[c - n3], label=lab4[c - n3])
end
Legend(fig[2, 2], ax2; orientation=:horizontal, framevisible=false)
save_figure(fig, "quench_magnetisation"; dir=FIGURES)

# C(x, t) for 1 ≤ x ≤ L/2 (on a ring C(x) = C(L − x)); colour range symmetric about 0 per row
xs_show = 1:(L ÷ 2)
fig = Figure(size=GRID)
for (row, cols, labs) in ((1, 1:n3, lab3), (2, (n3 + 1):B, lab4))
    lim = maximum(abs, C[xs_show .+ 1, :, cols])
    local hm
    for (i, c) in enumerate(cols)
        ax = Axis(fig[row, i]; xlabel=L"\mathrm{distance}\ x", ylabel=i == 1 ? tl : "",
                  title=labs[i], yticklabelsvisible=i == 1, xticks=collect(xs_show))
        hm = heatmap!(ax, collect(xs_show), ts, C[xs_show .+ 1, :, c]; colormap=DIVERGING, colorrange=(-lim, lim))
    end
    Colorbar(fig[row, length(cols) + 1], hm; label=L"C(x,t)")
end
Label(fig[0, :], L"\mathrm{connected\ correlation}\ C(x,t),\ L = %$L,\ \mathrm{from}\ %$init"; fontsize=13)
save_figure(fig, "quench_correlations"; dir=FIGURES)

fig = Figure(size=(860, 370))
ax1 = Axis(fig[1, 1]; xlabel=tl, ylabel=L"S(t)", title=L"h_z = 0")
for c in 1:n3
    lines!(ax1, ts, S[:, c]; color=SERIES[c], label=lab3[c])
end
Legend(fig[2, 1], ax1; orientation=:horizontal, framevisible=false)
ax2 = Axis(fig[1, 2]; xlabel=tl, ylabel=L"S(t)", title=L"h_x = %$(fmt(opt.hx_fixed))")
for c in (n3 + 1):B
    lines!(ax2, ts, S[:, c]; color=SERIES[c - n3], label=lab4[c - n3])
end
Legend(fig[2, 2], ax2; orientation=:horizontal, framevisible=false)
save_figure(fig, "quench_entanglement"; dir=FIGURES)

@printf("final S(t_max): %s\n", join(["$(labels[c]): $(round(S[end, c], digits=3))" for c in 1:B], ", "))
