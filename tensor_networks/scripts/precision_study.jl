# Is single precision (Float32) good enough for the TFIM critical analysis?
#
# Runs the same Binder-cumulant and gap scans near g = 1/2 in three ways,
#   f64    Float64 throughout, cutoff 1e-10
#   f32    Float32 throughout, cutoff 1e-7 (smaller cutoffs are below rounding)
#   mixed  Float32 sweeps, then two Float64 sweeps from that state
# and compares energies, gaps and entropies with the exact free-fermion
# values, and U_L, ν and z between the three. Runs on the CPU, where Float32
# is not faster, so the timings say nothing about the GPU; the point is accuracy.
#
#     bash run.sh precision_study [--Ls 40,60,80] [--gmin 0.4] [--gmax 0.6] [--dg 0.01]

include("common.jl")

opts = options((Ls=[40, 60, 80], gmin=0.40, gmax=0.60, dg=0.01, maxdim=200, window=0.03),
               "Float32 vs Float64 DMRG for the TFIM near its critical point")
gs = collect(opts.gmin:opts.dg:opts.gmax)

const MODES = Dict(
    "f64" => (T=Float64, set=DMRGSettings(maxdim=[10, 20, 40, 80, opts.maxdim], cutoff=1e-10, energy_tol=1e-11)),
    "f32" => (T=Float32, set=DMRGSettings(maxdim=[10, 20, 40, 80, opts.maxdim], cutoff=1e-7, energy_tol=1e-6)),
)
const POLISH = DMRGSettings(maxdim=[opts.maxdim], cutoff=1e-10, noise=[0.0], nsweeps=2, energy_tol=0.0)

# One sector scan for one size and mode; returns ground_state-like results.
function sector_scan(L, mode, parity)
    s = tfim_sites(L)
    m = mode == "mixed" ? MODES["f32"] : MODES[mode]
    res = scan(g -> with_eltype(m.T, tfim_mpo(s, g)), gs,
               () -> with_eltype(m.T, tfim_product_state(s, parity)), m.set)
    if mode == "mixed"
        res = [ground_state(tfim_mpo(s, g), with_eltype(Float64, r.psi), POLISH) for (g, r) in zip(gs, res)]
    end
    return s, res
end

rows = []
U = Dict{String,Matrix{Float64}}()
gap = Dict{String,Matrix{Float64}}()
for mode in ("f64", "f32", "mixed")
    U[mode] = zeros(length(gs), length(opts.Ls))
    gap[mode] = zeros(length(gs), length(opts.Ls))
    for (k, L) in enumerate(opts.Ls)
        t = @elapsed begin
            s, even = sector_scan(L, mode, :even)
            _, odd = sector_scan(L, mode, :odd)
        end
        M2 = magnetisation_mpo(s, TFIM_ORDER_OP)
        for (i, g) in enumerate(gs)
            ψ = with_eltype(Float64, even[i].psi)
            m = moments(ψ, M2)
            ex = tfim_free_fermion(L, g)
            Sx = tfim_entropy_profile(L, g)[L÷2]
            U[mode][i, k] = binder(m.M2, m.M4)
            gap[mode][i, k] = odd[i].energy - even[i].energy
            push!(rows, (mode, L, g, even[i].energy - ex.energy, gap[mode][i, k] - ex.gap,
                         entanglement_entropy(ψ, L ÷ 2) - Sx, m.M2, U[mode][i, k], even[i].maxlinkdim, even[i].sweeps))
        end
        @printf("%-5s L = %3d: %6.1f s\n", mode, L, t)
    end
end

cols = [getindex.(rows, j) for j in 1:10]
write_table("precision_study", ["mode", "L", "g", "dE", "dgap", "dS_half", "M2", "U", "chi", "sweeps"], cols...)

println("\nLargest errors against the exact free-fermion values, and differences from Float64:")
@printf("%-6s %10s %10s %10s %12s %8s %8s\n", "mode", "|dE|", "|dgap|", "|dS|", "max|U-U64|", "nu", "z")
exact_gap = hcat([[tfim_free_fermion(L, g).gap for g in gs] for L in opts.Ls]...)
for mode in ("f64", "f32", "mixed")
    sel = filter(r -> r[1] == mode, rows)
    ν = collapse_nu(gs, U[mode], opts.Ls; window=opts.window, range=(0.6, 1.6))
    z = collapse_z(gs, abs.(gap[mode]), opts.Ls; ν=1.0, window=opts.window, range=(0.5, 1.5))
    @printf("%-6s %10.1e %10.1e %10.1e %12.1e %8.3f %8.3f\n", mode, maximum(abs, getindex.(sel, 4)),
            maximum(abs, getindex.(sel, 5)), maximum(abs, getindex.(sel, 6)),
            maximum(abs, U[mode] .- U["f64"]), ν.value, z.value)
end
zex = collapse_z(gs, exact_gap, opts.Ls; ν=1.0, window=opts.window, range=(0.5, 1.5))
@printf("exact gaps (free fermions): z = %.3f\n", zex.value)
