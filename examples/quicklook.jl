# Quick look at a 3D cut-cell state (Leipzig, Dresden, Bolund, …): horizontal sections at a height above the ground
# (wind speed with arrows, vertical velocity) and a vertical section along x, as a PNG; optionally the VTK file for
# ParaView (buildings and terrain: contour Vf = 0.5 after Cell Data to Point Data).
#
#     julia -t 8 --project=examples examples/quicklook.jl GRID STATE [h = 10] [out.png] [vtk]
#
# GRID: serialized FV3D.Grid3D (or a tuple whose first element is one, e.g. the Bolund grid file); STATE: the state
# vector (or a tuple (q, …) as written by the examples). QL_TERRAIN: a terrain file (Dresden: (Terrain, zr)) for the
# height above the terrain (default: above z = 0; QL_GROUND = solid: above the lowest solid, roofs included); QL_OPEN = 1: open lateral boundaries; QL_Y: y of the
# vertical section (default the middle); QL_ZMAX: top of the vertical section (default 4 h + highest ground).
using MultiRate, Serialization, Printf, CairoMakie
const F3 = MultiRate.FV3D
args = ARGS
length(args) >= 2 || error("usage: quicklook.jl GRID STATE [h] [out.png] [vtk]")
first_of(x) = x isa Tuple ? x[1] : x
g = first_of(deserialize(args[1]))
q = first_of(deserialize(args[2]))
h = length(args) >= 3 ? parse(Float64, args[3]) : 10.0
png = length(args) >= 4 ? args[4] : splitext(args[2])[1] * "_quicklook.png"
open = get(ENV, "QL_OPEN", "0") == "1"
length(q) == F3.nunknowns(g) || error("state of length $(length(q)), grid expects $(F3.nunknowns(g))")

t = @elapsed F = F3.cell_fields(g, q; open)
zs = if haskey(ENV, "QL_TERRAIN")
    T = deserialize(ENV["QL_TERRAIN"]); T isa Tuple ? T[1] : T              # a callable zs(x, y) in local coordinates
elseif get(ENV, "QL_GROUND", "") == "solid"
    F3.ground_height(g)                                                     # the lowest solid (roofs included)
else
    zeros(g.nx, g.ny)                                                       # flat: heights above z = 0
end
zsm = zs isa AbstractMatrix ? zs : [zs((i - 0.5) * g.dx, (j - 0.5) * g.dy) for i in 1:g.nx, j in 1:g.ny]
S = F3.level_slice(g, F.speed, h; zs = zsm); W = F3.level_slice(g, F.w, h; zs = zsm)
U = F3.level_slice(g, F.u, h; zs = zsm); V = F3.level_slice(g, F.v, h; zs = zsm)
@printf("%d × %d × %d, fields %.1f s; at %.0f m above ground: speed mean %.2f max %.2f m/s, |w| max %.2f m/s\n",
        g.nx, g.ny, g.nz, t, h, sum(filter(isfinite, S)) / count(isfinite, S), maximum(filter(isfinite, S)),
        maximum(abs, filter(isfinite, W)))

x = (collect(1:g.nx) .- 0.5) .* g.dx; y = (collect(1:g.ny) .- 0.5) .* g.dy
jy = haskey(ENV, "QL_Y") ? clamp(round(Int, parse(Float64, ENV["QL_Y"]) / g.dy + 0.5), 1, g.ny) : g.ny ÷ 2
zmax = haskey(ENV, "QL_ZMAX") ? parse(Float64, ENV["QL_ZMAX"]) : min(g.zf[end], maximum(zsm) + 4h)
kt = F3.level(g, min(zmax, g.zf[end] - 1e-6))
aspect = g.ny * g.dy / (g.nx * g.dx)
fig = Figure(size = (1400, round(Int, 1400 * aspect) * 2 + 420))
smax = quantile_max(A) = (v = sort(filter(isfinite, vec(A))); isempty(v) ? 1.0 : v[clamp(round(Int, 0.995length(v)), 1, length(v))])
ax1 = Axis(fig[1, 1]; title = @sprintf("wind speed at %g m above ground", h), aspect = DataAspect(), xlabel = "x (m)", ylabel = "y (m)")
hm = heatmap!(ax1, x, y, S; colormap = :viridis, colorrange = (0, smax(S)), nan_color = :gray25)
st = max(1, round(Int, max(g.nx, g.ny) / 45))
I = 1:st:g.nx; J = 1:st:g.ny
arrows2d!(ax1, vec([x[i] for i in I, j in J]), vec([y[j] for i in I, j in J]),
          vec([isfinite(U[i, j]) ? U[i, j] : 0.0 for i in I, j in J]), vec([isfinite(V[i, j]) ? V[i, j] : 0.0 for i in I, j in J]);
          lengthscale = st * g.dx / max(smax(S), 1e-6), color = :white, shaftwidth = 1, tipwidth = 5, tiplength = 5)
Colorbar(fig[1, 2], hm; label = "m/s")
wl = max(smax(abs.(W)), 1e-6)
ax2 = Axis(fig[2, 1]; title = @sprintf("vertical velocity at %g m above ground", h), aspect = DataAspect(), xlabel = "x (m)", ylabel = "y (m)")
hw = heatmap!(ax2, x, y, W; colormap = :balance, colorrange = (-wl, wl), nan_color = :gray25)
Colorbar(fig[2, 2], hw; label = "m/s")
ax3 = Axis(fig[3, 1]; title = @sprintf("wind speed, vertical section y = %.0f m", y[jy]), xlabel = "x (m)", ylabel = "z (m)")
sec = F.speed[:, jy, 1:kt]
hs = heatmap!(ax3, x, g.zc[1:kt], sec; colormap = :viridis, colorrange = (0, smax(sec)), nan_color = :gray25)
lines!(ax3, x, zsm[:, jy] .+ h; color = :white, linestyle = :dash, linewidth = 1)
Colorbar(fig[3, 2], hs; label = "m/s")
rowsize!(fig.layout, 3, Relative(0.22))
save(png, fig)
println("plot: ", png)
if length(args) >= 5 && args[5] == "vtk"
    using WriteVTK
    t = @elapsed f = F3.write_vtk(splitext(png)[1], g, q; open, zs = zs isa AbstractMatrix ? nothing : zs)
    @printf("ParaView: %s (%.1f s)\n", join(f, ", "), t)
end
