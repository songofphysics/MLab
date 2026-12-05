# Warm-up: random states cut into MPS by successive SVDs.
#
# (a) entanglement entropy of every cut, averaged over realisations, against
#     Page's formula for random states (a volume law);
# (b) the ranked Schmidt values of the middle cut against the Marchenko–Pastur
#     prediction: they fall off slowly, so a random state does not compress.
#
#     bash run.sh random_state [--Ls 10,14,18] [--samples 50] [--device auto]

include("common.jl")
using Random, Statistics

opts = options((Ls=[10, 14, 18], samples=50, seed=1, device="auto", precision="64"),
               "Entanglement of random states, decomposed into MPS by successive SVDs")
T = precision_type(opts.precision) == Float64 ? ComplexF64 : ComplexF32
# SVDs of up to 2^(L/2) × 2^(L/2) matrices: worth the GPU from L ≈ 18
dev = choose_device(opts.device; maxdim=2^(maximum(opts.Ls) ÷ 2))
rng = Xoshiro(opts.seed)

profiles = Dict{Int,Matrix{Float64}}()          # samples × cuts
spectra = Dict{Int,Matrix{Float64}}()           # samples × Schmidt values (middle cut)
for L in opts.Ls
    S = zeros(opts.samples, L - 1)
    mid = L ÷ 2
    spec = zeros(opts.samples, 2^min(mid, L - mid))
    t = @elapsed for k in 1:opts.samples
        c = on_device(random_state(L; T, rng), dev)
        mps = mps_decomposition(c, L)
        S[k, :] = vn_entropy.(mps.schmidt)
        spec[k, :] = mps.schmidt[mid]
    end
    profiles[L], spectra[L] = S, spec
    @printf("L = %2d: %d states in %.1f s, middle-cut entropy %.4f (Page %.4f)\n", L, opts.samples, t,
            mean(S[:, mid]), page_entropy(2^mid, 2^(L - mid)))
end

# ---- data
let rows = [(L, l, mean(profiles[L][:, l]), std(profiles[L][:, l]) / sqrt(opts.samples),
             page_entropy(2^l, 2^(L - l))) for L in opts.Ls for l in 1:L-1]
    write_table("random_state_entropy", ["L", "cut", "S_mean", "S_err", "S_page"],
                [getindex.(rows, j) for j in 1:5]...)
end

# ---- figure
fig = Figure(size=(WIDE[1], WIDE[2] + 30))
ax1 = Axis(fig[1, 1]; xlabel=L"cut position $l$", ylabel=L"entanglement entropy $S_{\mathrm{vN}}(l)$",
           title="(a) entropy of every cut")
ax2 = Axis(fig[1, 2]; xlabel=L"rank $a/\chi$", ylabel=L"Schmidt value $s_a$ (middle cut)",
           title="(b) entanglement spectrum", yscale=log10)
for (i, L) in enumerate(opts.Ls)
    S = profiles[L]
    l = 1:L-1
    theory!(ax1, l, [page_entropy(2^x, 2^(L - x)) for x in l]; i)
    simulation!(ax1, l, vec(mean(S; dims=1)), vec(std(S; dims=1)) ./ sqrt(opts.samples); i, label=L"L = %$L")
    m = 2^min(L ÷ 2, L - L ÷ 2)
    x, s = marchenko_pastur_ranked(m, 2^(L - L ÷ 2))
    theory!(ax2, x, s; i)
    sa = vec(mean(spectra[L]; dims=1))
    stride = max(1, m ÷ 32)                       # thin the markers for large χ
    simulation!(ax2, (1:stride:m) ./ m, sa[1:stride:m], fill(NaN, length(1:stride:m)); i, label=L"L = %$L")
end
lines!(ax1, [NaN], [NaN]; color=THEORY_GREY, label="Page formula")
Legend(fig[2, 1], ax1; orientation=:horizontal, merge=true, nbanks=1)
lines!(ax2, [NaN], [NaN]; color=THEORY_GREY, label="Marchenko–Pastur")
Legend(fig[2, 2], ax2; orientation=:horizontal, merge=true, nbanks=1)
save_figure(fig, "random_state_entanglement"; dir=FIGURES)
