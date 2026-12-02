# Shared figure style for every traffic plot (CairoMakie).
#
# This file is not part of the TrafficForecast module, so that the simulation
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

const INK = "#191919"          # text and car marks
const INK_SECONDARY = "#666666"
const THEORY_GREY = "#8a8a8a"

# One-hue sequential ramp (light → dark blue) for magnitudes: heatmaps and
# velocities in space-time diagrams.
const BLUE_RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
                   "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
const SEQUENTIAL = cgrad(BLUE_RAMP)

# Figure sizes in points (1 pt = 1/72 inch). PNGs are written at 300 dpi.
const SINGLE = (430, 320)     # one plot, single column
const WIDE = (860, 330)       # a row of panels, full width
const GRID = (860, 800)       # 3 × 3 panels, full width

function traffic_theme()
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

set_theme!(traffic_theme())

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

"""
    velocity_colormap(vmax)

Discrete colours for velocities 0…vmax: stopped cars dark blue, fast cars light blue.
"""
velocity_colormap(vmax) = cgrad(reverse(BLUE_RAMP[4:end]), vmax + 1; categorical=true)

"""
    spacetime!(ax, frames; vmax)

Space-time diagram of one road: `frames` is an (L, T) matrix of lattice
states (−1 empty, otherwise velocity). Time runs downwards, cars move to the
right. Cars are coloured by velocity on the blue ramp when vmax > 1, with
stopped cars darkest so that jams stand out; ASEP particles are drawn in ink.
"""
function spacetime!(ax, frames::AbstractMatrix; vmax::Integer)
    L, T = size(frames)
    img = Float32.(frames)
    img[frames .< 0] .= NaN                 # empty sites show the background
    if vmax == 1
        heatmap!(ax, 1:L, 1:T, img; colormap=[INK, INK], colorrange=(0, 1), nan_color=:white)
    else
        heatmap!(ax, 1:L, 1:T, img; colormap=velocity_colormap(vmax),
                 colorrange=(-0.5, vmax + 0.5), nan_color=:white)
    end
    ax.yreversed = true
    xlims!(ax, 0.5, L + 0.5); ylims!(ax, T + 0.5, 0.5)
    return ax
end
