# Shared figure style for every plot of this project (CairoMakie). The same
# palette and layout as the other MLab projects (traffic_forecast, quantum_emulator).
#
# This file is not part of the TensorNets module, so that the simulation
# package does not depend on a plotting library. Scripts load it with
#     include(joinpath(@__DIR__, "..", "src", "plot_style.jl"))
#
# Style: light background, thin marks, recessive grid, a colourblind-safe
# categorical palette used in a fixed order, theory as lines and simulation
# as markers with error bars, every axis labelled with its symbol.

using CairoMakie

# Categorical colours, always assigned in this order (validated for
# colour-vision deficiencies: the first three are distinguishable as all
# pairs, the first five as neighbours in a legend).
const SERIES = ["#257de0",   # 1 blue
                "#f47230",   # 2 orange
                "#00b894",   # 3 aqua
                "#f2a600",   # 4 yellow
                "#ee7fac"]   # 5 magenta
# Different marker shapes as a second cue besides colour.
const MARKERS = [:circle, :rect, :utriangle, :diamond, :dtriangle]

const INK = "#191919"          # text
const INK_SECONDARY = "#666666"
const THEORY_GREY = "#8a8a8a"

# One-hue sequential ramp (light → dark blue) for magnitudes: heatmaps and
# velocities in space-time diagrams.
const BLUE_RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
                   "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
const SEQUENTIAL = cgrad(BLUE_RAMP)

# Diverging ramp for signed quantities such as the connected correlation
# C(x, t): blue for negative, red for positive, neutral grey at zero. Always
# used with a colour range symmetric about zero.
const DIVERGING = cgrad(["#0e3d7e", "#2370cd", "#6aabf1", "#b6d5f8", "#efefef",
                         "#f8c2c2", "#f28585", "#ec4647", "#b52a2b", "#7d1718"])

# Log axes: ticks at whole powers of ten only (10⁻³, 10⁻², …).
const DECADE_TICKS = LogTicks(WilkinsonTicks(6; k_min=2, Q=[(1.0, 1.0)]))

# Figure sizes in points (1 pt = 1/72 inch). PNGs are written at 300 dpi.
const SINGLE = (430, 320)     # one plot, single column
const WIDE = (860, 330)       # a row of panels, full width
const GRID = (860, 560)       # 2 × 3 panels, full width

function mlab_theme()
    grid = (:black, 0.07)
    return Theme(
        fontsize=13,
        backgroundcolor=:white,
        textcolor=INK,
        palette=(color=SERIES, marker=MARKERS),
        Axis=(backgroundcolor=:white, xgridcolor=grid, ygridcolor=grid,
              topspinevisible=false, rightspinevisible=false,
              spinewidth=0.8, xtickwidth=0.8, ytickwidth=0.8,
              xtickcolor=INK_SECONDARY, ytickcolor=INK_SECONDARY,
              leftspinecolor=INK_SECONDARY, bottomspinecolor=INK_SECONDARY,
              titlefont=:regular, titlesize=13, xlabelsize=14, ylabelsize=14),
        Lines=(linewidth=2,),
        Scatter=(markersize=8, strokewidth=0),
        Errorbars=(whiskerwidth=4, linewidth=1),
        Legend=(framevisible=false, labelsize=12, patchsize=(18, 10), rowgap=2),
        Colorbar=(spinewidth=0, ticklabelsize=11, labelsize=13),
    )
end

set_theme!(mlab_theme())

"""
    save_figure(fig, name; dir)

Write `name.svg` (vector, for the record) and `name.png` (300 dpi, for the web)
into `dir`, and print the paths.
"""
function save_figure(fig, name; dir)
    mkpath(dir)
    svg = joinpath(dir, name * ".svg")
    png = joinpath(dir, name * ".png")
    save(svg, fig)
    save(png, fig; px_per_unit=300 / 72)
    println("  wrote ", png, " and .svg")
    return png
end

"""
    simulation!(ax, x, y, err; i, label)

Simulation data in series slot `i`: markers with ±1 standard-error bars.
"""
function simulation!(ax, x, y, err; i::Integer, label=nothing, markersize=7)
    any(isfinite, err) && errorbars!(ax, x, y, err; color=SERIES[i])
    return scatter!(ax, x, y; color=SERIES[i], marker=MARKERS[i], markersize, label)
end

"""
    theory!(ax, x, y; i=nothing, label=nothing)

A theory curve: a line in series slot `i`, or dashed grey if `i` is nothing.
"""
function theory!(ax, x, y; i=nothing, label=nothing, linestyle=nothing)
    color = i === nothing ? THEORY_GREY : SERIES[i]
    ls = linestyle === nothing ? (i === nothing ? :dash : :solid) : linestyle
    return lines!(ax, x, y; color, linestyle=ls, label)
end
