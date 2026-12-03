# Task 7: what a real quantum computer would measure.
#
# A quantum computer never shows the state ψ, only bit strings drawn with
# probability |ψ_n|² (one per run of the circuit). M(t) must then be estimated
# by a sample mean over N shots, with a statistical error ∝ 1/√N. This script
#   (a) compares sample means for a few N with the exact M(t),
#   (b) measures the error versus N and estimates how many shots give a target
#       accuracy: an rms error of --tol-rel (default 10 %) of the size of the
#       signal, std_t M(t) (M stays close to 1 here, so an absolute target such
#       as 0.01 would be meaningless),
#   (c) adds readout errors (a 1 misread as 0 with probability p_err, manual
#       Sec. 1.4.3), shows the bias they cause, which is exactly
#       E[M̃] − M = p_err (1 − M), and that a simple correction removes it when
#       p_err is known: M = (M̃ − p_err) / (1 − p_err).
#
# Each shot gives all L qubits at once, so the estimator used is the chain
# average z̄ = (1/L) Σ_i z_i per shot, then the mean over shots.
#
#     julia --project=scripts scripts/sampled_magnetisation.jl
#     julia --project=scripts scripts/sampled_magnetisation.jl --shots 100,1000,10000,100000

include("common.jl")
using Random
using Statistics: mean, std

opt = options((L=12, J=1.0, hx=0.2, hz=[0.15, 0.3, 0.45], tmax=25.0, dt=0.1, every=0.1, show_tmax=10.0,
               shots=[100, 1000, 10000], perr=[0.0, 0.01, 0.02, 0.05, 0.1, 0.2], tol_rel=0.1, show_hz=0.3,
               initial="up", seed=1, device="auto"),
              "Sample means of M(t) from simulated projective measurements, with readout errors (Task 7).")

L, B = opt.L, length(opt.hz)
device = choose_device(opt.device; L, batch=B)
ch = IsingChain(L; J=opt.J, hx=opt.hx, hz=opt.hz)
ψ = initial_state(opt.initial, L; batch=B, device)
st = TrotterStepper(ch, opt.dt, ψ)
ws = ObservableWorkspace(ψ)
k = round(Int, opt.every / opt.dt)
nt = round(Int, opt.tmax / opt.every)
ts = collect(0:nt) .* opt.every
Nmax = maximum(opt.shots)
rng = Xoshiro(opt.seed)

zbar(n) = (L - 2 * count_ones(n)) / L
Mexact = zeros(nt + 1, B)
shots = zeros(Int, Nmax, nt + 1, B)
timed("evolution and $(Nmax) shots per time and field") do
    for j in 1:(nt + 1)
        j > 1 && evolve!(ψ, st, k)
        Mexact[j, :] .= vec(sum(magnetisation(ψ; ws); dims=1)) ./ L
        shots[:, j, :] .= sample_bitstrings(ψ, Nmax; rng)
    end
end

# sample mean and standard error from the first N shots
function estimate(sh, N)
    z = zbar.(view(sh, 1:N))
    return mean(z), std(z) / sqrt(N)
end
est = Dict(N => [estimate(view(shots, :, j, c), N) for j in 1:(nt + 1), c in 1:B] for N in opt.shots)
rms(x) = sqrt(mean(abs2, x))
tol = opt.tol_rel .* [std(Mexact[:, c]) for c in 1:B]     # target rms error per field
err = Dict(N => [rms(first.(est[N][:, c]) .- Mexact[:, c]) for c in 1:B] for N in opt.shots)
for (c, h) in enumerate(opt.hz)
    σ1 = err[Nmax][c] * sqrt(Nmax)                      # error of a single shot
    @printf("h_z = %.2f: signal std %.2g; rms error %s;  shots for rms error %.2g: ≈ %d\n", h, std(Mexact[:, c]),
            join(["N=$N: $(round(err[N][c], sigdigits=2))" for N in opt.shots], ", "), tol[c], ceil(Int, (σ1 / tol[c])^2))
end
write_table("sampling_error", vcat("shots", ["rms_hz=$(fmt(h))" for h in opt.hz]), opt.shots,
            permutedims(hcat([err[N] for N in opt.shots]...)))

# readout errors on the full sample
raw = zeros(length(opt.perr), B)
mit = zeros(length(opt.perr), B)
for (a, p) in enumerate(opt.perr), c in 1:B
    m̃ = [mean(zbar.(readout_errors!(shots[:, j, c], L, p; rng))) for j in 1:(nt + 1)]
    raw[a, c] = rms(m̃ .- Mexact[:, c])
    mit[a, c] = rms((m̃ .- p) ./ (1 - p) .- Mexact[:, c])
end
for (c, h) in enumerate(opt.hz)
    # the readout bias is exactly E[M̃] − M = p_err (1 − M), independent of N
    pmax = tol[c] / rms(1 .- Mexact[:, c])
    @printf("h_z = %.2f: readout bias p_err·(1 − M) stays below %.2g (rms) for p_err ≤ %.3f; the correction removes it\n",
            h, tol[c], pmax)
end
write_table("readout_error", vcat("perr", ["raw_hz=$(fmt(h))" for h in opt.hz], ["corrected_hz=$(fmt(h))" for h in opt.hz]),
            opt.perr, raw, mit)

# --- figure ------------------------------------------------------------------
cs = argmin(abs.(opt.hz .- opt.show_hz))
fig = Figure(size=(860, 360))
ax1 = Axis(fig[1, 1]; xlabel=L"\mathrm{time}\ t\ (1/J)", ylabel=L"M(t)", title=L"h_x = %$(fmt(opt.hx)),\ h_z = %$(fmt(opt.hz[cs]))")
sh = ts .<= opt.show_tmax
lines!(ax1, ts[sh], Mexact[sh, cs]; color=THEORY_GREY, label="exact")
for (i, N) in enumerate(opt.shots[2:min(3, end)])
    μ = first.(est[N][sh, cs]); se = last.(est[N][sh, cs])
    simulation!(ax1, ts[sh], μ, se; i, label=L"N = %$N", markersize=5)
end
Legend(fig[2, 1], ax1; orientation=:horizontal, framevisible=false, labelsize=10)
ax2 = Axis(fig[1, 2]; xlabel=L"\mathrm{shots\ per\ time}\ N", ylabel=L"\mathrm{rms\ error\ of}\ M(t)", xscale=log10, yscale=log10, yticks=DECADE_TICKS,
           xticks=(opt.shots, string.(opt.shots)), title="statistical error")
for c in 1:B
    simulation!(ax2, opt.shots, [err[N][c] for N in opt.shots], fill(NaN, length(opt.shots)); i=c, label=L"h_z = %$(fmt(opt.hz[c]))")
end
theory!(ax2, opt.shots, err[opt.shots[1]][cs] .* sqrt.(opt.shots[1] ./ opt.shots); label=L"\propto 1/\sqrt{N}")
Legend(fig[2, 2], ax2; orientation=:horizontal, framevisible=false, labelsize=10, nbanks=2)
ax3 = Axis(fig[1, 3]; xlabel=L"\mathrm{readout\ error}\ p_{\mathrm{err}}", ylabel=L"\mathrm{rms\ error\ of}\ M(t)",
           title=L"N = %$Nmax\ \mathrm{shots}")
simulation!(ax3, opt.perr, raw[:, cs], fill(NaN, length(opt.perr)); i=1, label="uncorrected")
simulation!(ax3, opt.perr, mit[:, cs], fill(NaN, length(opt.perr)); i=2, label="corrected")
hlines!(ax3, [tol[cs]]; color=THEORY_GREY, linestyle=:dot, label=L"%$(round(Int, 100opt.tol_rel))\%\ \mathrm{of\ signal}")
Legend(fig[2, 3], ax3; orientation=:horizontal, framevisible=false, labelsize=10, nbanks=2)
save_figure(fig, "sampled_magnetisation"; dir=FIGURES)
