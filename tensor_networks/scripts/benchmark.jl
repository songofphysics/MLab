# How long one DMRG sweep takes on the CPU and on the GPU, against bond dimension.
#
# The test case is the hardest one in this project: the critical spin-1 chain
# (θ = -π/4), where the bond dimension really grows. A warm-up at small χ
# brings the state close to the ground state; then each χ gets two sweeps
# with no cutoff, so the bond dimension is χ in the bulk, and the second
# sweep is timed, with and without the S^z quantum number (block-sparse
# tensors are faster on the CPU, dense ones may suit the GPU better). Prints
# a Markdown table for the README and writes data/benchmark.csv.
#
#     bash run.sh benchmark [--L 60] [--chis 32,64,128,256,512]

include("common.jl")
using LinearAlgebra

opts = options((L=60, chis=[32, 64, 128, 256, 512]), "DMRG sweep time, CPU vs GPU")
choose_device("auto"; maxdim=maximum(opts.chis))
devices = gpu_available() ? [:cpu, :gpu] : [:cpu]
gpu_available() || println("no GPU found: timing the CPU only")

rows = []
for qns in (true, false)
s = blbq_sites(opts.L; conserve_qns=qns)
H = blbq_mpo(s, -π / 4)
warm = ground_state(H, blbq_product_state(s), DMRGSettings(maxdim=[16, 32], nsweeps=4, noise=[0.0]))
for dev in devices, T in (Float64, Float32), χ in opts.chis
    Hd = on_device(with_eltype(T, H), dev)
    ψ = on_device(with_eltype(T, warm.psi), dev)
    set = DMRGSettings(maxdim=[χ], cutoff=0.0, noise=[0.0], nsweeps=1, energy_tol=0.0)
    r = ground_state(Hd, ψ, set)                       # grows χ (and compiles)
    t = @elapsed r = ground_state(Hd, r.psi, set)      # one timed sweep at full χ
    kind = qns ? "block-sparse" : "dense"
    push!(rows, (string(dev), string(T), kind, χ, maxlinkdim(r.psi), t))
    @printf("%-4s %-8s %-12s χ = %4d: %8.2f s per sweep\n", dev, T, kind, χ, t)
    flush(stdout)
end
end
write_table("benchmark", ["device", "precision", "tensors", "chi", "chi_reached", "seconds_per_sweep"],
            [getindex.(rows, j) for j in 1:6]...)

cases = [(d, T, k) for k in ("block-sparse", "dense") for d in string.(devices) for T in ("Float64", "Float32")]
println("\n| χ | ", join(["$d $T $k" for (d, T, k) in cases], " | "), " |")
println("|---|", repeat("---|", length(cases)))
for χ in opts.chis
    ts = [r[6] for (d, T, k) in cases for r in rows if (r[1], r[2], r[3], r[4]) == (d, T, k, χ)]
    println("| $χ | ", join([@sprintf("%.2f s", t) for t in ts], " | "), " |")
end
@printf("\n%s, %d Julia threads, BLAS threads %d, %s\n", Sys.cpu_info()[1].model, Threads.nthreads(),
        BLAS.get_num_threads(), gpu_available() ? gpu_name() : "no GPU")
