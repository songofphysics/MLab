# Task 6: the meson masses, read off the frequencies in M(t).
#
# With h_z > 0 two domain walls (kinks) feel a linear potential that grows with
# their distance, so they cannot separate: they bind into "mesons" (Kormos,
# Collura, Takács & Calabrese, Nat. Phys. 13, 246 (2017)). After the quench,
# M(t) oscillates at frequencies equal to the meson masses (E_n − E_0) and to
# their differences.
#
# The power spectrum of the simulated M(t) is compared with the exact masses
# from diagonalising H in the momentum-zero sector at the same L (src/spectrum.jl),
# and the simulated M(t) with the exact one.
#
# The old notebook plotted its FFT against t/250 instead of ω = 2πk/t_max and
# marked meson masses by hand, so its peaks and lines sat at meaningless
# frequencies. It also started from |1…1⟩, the state against the field.
#
#     julia --project=scripts scripts/meson_spectrum.jl
#     julia --project=scripts scripts/meson_spectrum.jl --L 18 --tmax 300 --device gpu

include("common.jl")

opt = options((L=16, J=1.0, hx=0.2, hz=[0.15, 0.3, 0.45], tmax=200.0, dt=0.05, every=0.1, ωmax=6.0,
               initial="up", device="auto"),
              "Power spectrum of M(t) and the meson masses (Task 6).")

L, B = opt.L, length(opt.hz)
device = choose_device(opt.device; L, batch=B)
ch = IsingChain(L; J=opt.J, hx=opt.hx, hz=opt.hz)
ψ = initial_state(opt.initial, L; batch=B, device)
st = TrotterStepper(ch, opt.dt, ψ)
ws = ObservableWorkspace(ψ)
k = round(Int, opt.every / opt.dt)
nt = round(Int, opt.tmax / opt.every)
ts = collect(0:nt) .* opt.every
M = zeros(nt + 1, B)
timed("Trotter evolution to t = $(opt.tmax)") do
    M[1, :] .= vec(sum(magnetisation(ψ; ws); dims=1)) ./ L
    for j in 2:(nt + 1)
        evolve!(ψ, st, k)
        M[j, :] .= vec(sum(magnetisation(ψ; ws); dims=1)) ./ L
    end
end
write_table("meson_magnetisation", vcat("t", ["M_hz=$(fmt(h))" for h in opt.hz]), ts, M)

ω = collect(range(0.02, opt.ωmax; length=6000))
P = hcat([power_spectrum(ts, M[:, c], ω) for c in 1:B]...)

specs = timed("exact diagonalisation, momentum-zero sector") do
    [QuenchSpectrum(L, opt.J, opt.hx, h; initial=initial_index(opt.initial, L)) for h in opt.hz]
end
rows = []
for (c, h) in enumerate(opt.hz)
    masses, w = meson_masses(specs[c]; nmax=4, cutoff=1e-4)
    Mex = exact_magnetisation(specs[c], ts)
    peaks = find_peaks(ω, P[:, c]; n=8, rel=1e-3)
    @printf("h_z = %.2f: max |M_Trotter − M_exact| = %.1e\n", h, maximum(abs.(M[:, c] .- Mex)))
    for (n, m) in enumerate(masses)
        near = isempty(peaks) ? NaN : peaks[argmin(abs.(peaks .- m))]
        @printf("   meson %d: exact mass %.4f   nearest spectral peak %.4f   weight %.1e\n", n, m, near, w[n])
        push!(rows, (h, n, m, near, w[n]))
    end
end
write_table("meson_masses", ["hz", "n", "mass_exact", "peak_simulated", "weight"],
            [r[1] for r in rows], [r[2] for r in rows], [r[3] for r in rows], [r[4] for r in rows], [r[5] for r in rows])

fig = Figure(size=GRID)
for (c, h) in enumerate(opt.hz)
    masses, _ = meson_masses(specs[c]; nmax=4, cutoff=1e-4)
    diffs = [masses[j] - masses[i] for i in eachindex(masses) for j in eachindex(masses) if j > i]
    ax = Axis(fig[1, c]; xlabel=L"t\ (1/J)", ylabel=c == 1 ? L"M(t)" : "", title=L"h_x = %$(fmt(opt.hx)),\ h_z = %$(fmt(h))")
    show = ts .<= 40
    lines!(ax, ts[show], M[show, c]; color=SERIES[1])
    ax2 = Axis(fig[2, c]; xlabel=L"\mathrm{angular\ frequency}\ \omega\ (J)", ylabel=c == 1 ? L"|\hat{M}(\omega)|^2" : "",
               yscale=log10, yticks=DECADE_TICKS)
    floorP = maximum(P[:, c]) * 1e-7
    vlines!(ax2, masses; color=SERIES[2], linestyle=:dash, linewidth=1.2, label=L"\mathrm{meson\ masses}\ m_n")
    isempty(diffs) || vlines!(ax2, diffs; color=SERIES[3], linestyle=:dot, linewidth=1.2, label=L"m_n - m_k")
    lines!(ax2, ω, max.(P[:, c], floorP); color=INK, linewidth=1.2, label="spectrum of M(t)")
    ylims!(ax2, floorP, 10 * maximum(P[:, c]))
    c == B && Legend(fig[3, :], ax2; orientation=:horizontal, framevisible=false)
end
rowsize!(fig.layout, 1, Relative(0.35))
save_figure(fig, "meson_spectrum"; dir=FIGURES)
