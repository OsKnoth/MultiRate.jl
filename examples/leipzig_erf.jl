# The Leipzig Eisenbahnstraße case of examples/leipzig_eisenbahnstrasse.jl as input for ERF (erf-model/ERF, AMReX):
# the same buildings (LoD2, flattened onto z = 0, from the roofs of MultiRate.Buildings), domain, levels, wind and
# stratification. Writes into LEIP_ERF_DIR (default examples/out/erf_leipzig[_large]):
#
#   buildings.stl     the solid as a closed, non-overlapping surface (union of 2 m raster columns, z from -3 m to the
#                     roof height; raised where AMReX EB would fail (check below); optional closing/opening;
#                     roof height; top faces merged along x): ERF EB, erf.buildings_stl_file
#   buildings_if.txt  roof heights at the ERF grid nodes (nx+1, ny+1, x, y, h with y fastest): ERF immersed forcing,
#                     erf.buildings_file_name
#   input_sounding    θ(z) = θ0 exp(N² z / g), u = U, v = 0
#   inflow.txt        z u v w θ (xlo.dirichlet_file)
#   zlevels.txt       the stretched levels (erf.terrain_z_levels)
#
#     julia -t 16 --project=examples examples/leipzig_erf.jl
#
# LEIP_CASE, LEIP_DIR, LEIP_U as in examples/leipzig_eisenbahnstrasse.jl; LEIP_ERF_RES raster spacing of the STL (Δx/2 = 2 m).
using MultiRate, Printf
const BD = MultiRate.Buildings

const CASE = get(ENV, "LEIP_CASE", "street")
const LARGE = CASE == "large"
const X0, Y0 = LARGE ? (318533.0 - 1152.0, 5691170.0 - 768.0) : (318533.0, 5691170.0)
const Lx, Ly, Δx = LARGE ? 4608.0 : 2304.0, LARGE ? 2048.0 : 512.0, 4.0
const LN = parse(Float64, get(ENV, "LEIP_NUDGE", LARGE ? "192" : "96"))
const U0 = parse(Float64, get(ENV, "LEIP_U", "5.0"))
const RES = parse(Float64, get(ENV, "LEIP_ERF_RES", "2.0"))
const ZB = -3.0                                   # bottom of the solid columns (below the domain)
outdir = get(ENV, "LEIP_ERF_DIR", joinpath(@__DIR__, "out", "erf_leipzig" * (LARGE ? "_large" : "")))
mkpath(outdir)

# the buildings: as street_buildings in examples/leipzig_eisenbahnstrasse.jl (all vertices inside the margins, each
# building on z = 0 with its height above its lowest vertex)
function street_buildings(dir)
    files = filter(f -> endswith(f, ".gml") && (LARGE || any(occursin(s, f) for s in ("_01_", "_10_", "_11_", "_20_", "_21_",
                                                                                        "_22_", "_23_", "_30_"))),
                   readdir(dir; join = true))
    polys = BD.read_citygml(files)
    byb = Dict{Int,Vector{BD.BuildingPolygon}}()
    for P in polys
        push!(get!(byb, P.building, BD.BuildingPolygon[]), P)
    end
    keep = BD.BuildingPolygon[]; nb = 0
    for (b, Ps) in byb
        pts = [p for P in Ps for r in P.rings for p in r]
        xmin, xmax = extrema(p[1] - X0 for p in pts); ymin, ymax = extrema(p[2] - Y0 for p in pts)
        (xmin >= 8 && xmax <= Lx - LN - 8 && ymin >= 8 && ymax <= Ly - 8) || continue
        zg = minimum(p[3] for p in pts); nb += 1
        for P in Ps
            push!(keep, BD.BuildingPolygon(nb, [[(p[1], p[2], p[3] - zg) for p in r] for r in P.rings]))
        end
    end
    @printf("%d files, %d buildings in the domain\n", length(files), nb)
    return keep
end

polys = street_buildings(expanduser(get(ENV, "LEIP_DIR", "~/CityLeipzig")))
φ = BD.building_levelset(polys; origin = (X0, Y0), L = (Lx, Ly), z0 = 0.0)
@printf("level set: %d roofs, highest %.1f m\n", length(φ.roofs), φ.hmax)

# ---------------------------------------------------------------- heights at the ERF nodes (immersed forcing)
nx, ny = round(Int, Lx / Δx), round(Int, Ly / Δx)
hn = zeros(nx + 1, ny + 1)
Threads.@threads for j in 0:ny
    for i in 0:nx
        hn[i+1, j+1] = BD.height_at(φ, i * Δx, j * Δx)
    end
end
open(joinpath(outdir, "buildings_if.txt"), "w") do io
    println(io, nx + 1); println(io, ny + 1)
    for i in 0:nx; @printf(io, "%.3f\n", i * Δx); end
    for j in 0:ny; @printf(io, "%.3f\n", j * Δx); end
    for i in 0:nx, j in 0:ny; @printf(io, "%.3f\n", hn[i+1, j+1]); end
end
@printf("buildings_if.txt: %d × %d nodes, %d inside buildings\n", nx + 1, ny + 1, count(>(0), hn))

# ---------------------------------------------------------------- STL: union of raster columns
# raster cell i centred at x = (i - 1) RES (the ERF nodes at raster centres: their inside/outside sign is never on a wall)
mx, my = round(Int, Lx / RES) + 1, round(Int, Ly / RES) + 1
xe(i) = (i - 1.5) * RES                                       # left (lower) edge of raster cell i
hr = zeros(mx, my)
Threads.@threads for j in 1:my
    for i in 1:mx
        h = BD.height_at(φ, (i - 1) * RES, (j - 1) * RES)
        hr[i, j] = h > 0.05 ? h : ZB                          # ZB: no building
    end
end
# AMReX EB (its face-centred levels of the staggered grid) needs at most one cut per cell edge: gaps between
# buildings and thin parts narrower than 2 LEIP_ERF_CLOSE are removed by a grey-value closing (max, then min
# filter) and opening (min, then max) of the heights with a square of half-width LEIP_ERF_CLOSE (0: as is).
const RCLOSE = parse(Float64, get(ENV, "LEIP_ERF_CLOSE", "0.0"))
function filt(h, r, op)                                       # separable square filter, half-width r cells
    g = similar(h); out = similar(h); mx, my = size(h)
    Threads.@threads for j in 1:my
        for i in 1:mx; g[i, j] = reduce(op, @view h[max(1, i - r):min(mx, i + r), j]); end
    end
    Threads.@threads for i in 1:mx
        for j in 1:my; out[i, j] = reduce(op, @view g[i, max(1, j - r):min(my, j + r)]); end
    end
    return out
end
if RCLOSE > 0
    r = round(Int, RCLOSE / RES); v0 = sum(h -> max(h, 0.0), hr)
    hr = filt(filt(hr, r, max), r, min)                       # closing: fills gaps
    hr = filt(filt(hr, r, min), r, max)                       # opening: removes thin parts
    @printf("closing/opening with half-width %.1f m: building volume × %.3f\n", RCLOSE, sum(h -> max(h, 0.0), hr) / v0)
end
# Walls and roofs in the middle of the cells of the twice refined EB level (Δx/2 = 2 m): raster 2 m centred on the
# even metres (walls at odd metres), heights rounded to odd metres; no cut cell of the refined level is small, so
# AMReX changes nothing there (small cells, multicuts) and the check below is the one it does. No building: ZB.
RES == Δx / 2 || @warn "LEIP_ERF_RES ≠ Δx/2: the walls are not in the middle of the refined EB cells"
hr .= ifelse.(hr .> 0.05, max.(1.0, 2 .* round.((hr .- 1) ./ 2) .+ 1), ZB)

# ---------------------------------------------------------------- the AMReX EB check (ERF BuildingsIF + EB2)
# ERF (BuildingsIF) samples the signed distance to the STL at the cell centres of the (uniform: no terrain_z_levels)
# geometry and interpolates it trilinearly; EB2 evaluates that on the twice refined level and GShopLevel::buildFCData
# aborts (MVMC) unless every face of every cell has 0 or 2 cuts on its refined perimeter (check_mvmc,
# AMReX_EB2_3D_C.H). The same is done here with the exact distance to the union of the raster columns; at a failing
# cell the columns within 4 m of it are filled to their highest (mostly solid at the cell centre) or cut to their
# lowest, until no cell fails.
const NZU = parse(Int, get(ENV, "LEIP_ERF_NZ", "80"))     # uniform EB levels, dz = Δx
const RSD = 16.0                                          # distances beyond RSD do not matter (clamped)
function sdf(hr, x, y, z)                                 # > 0 in the solid
    mx, my = size(hr)
    ic, jc = round(Int, x / RES) + 1, round(Int, y / RES) + 1; r = ceil(Int, RSD / RES)
    inside = 1 <= ic <= mx && 1 <= jc <= my && ZB < z < hr[ic, jc]
    d = inside ? min(RSD, z - ZB) : RSD
    for jj in max(1, jc - r):min(my, jc + r), ii in max(1, ic - r):min(mx, ic + r)
        x0 = (ii - 1.5) * RES; y0 = (jj - 1.5) * RES
        ddx = max(x0 - x, 0.0, x - x0 - RES); ddy = max(y0 - y, 0.0, y - y0 - RES)
        dxy2 = ddx^2 + ddy^2
        dxy2 >= d^2 && continue
        h = hr[ii, jj]
        if inside                                         # distance to the fluid above column (ii, jj)
            d = min(d, sqrt(dxy2 + max(h - z, 0.0)^2))
        elseif h > ZB                                     # distance to the solid of column (ii, jj)
            d = min(d, sqrt(dxy2 + max(z - h, ZB - z, 0.0)^2))
        end
    end
    return inside ? d : -d
end
ncut(a, b) = Int((a >= 0) != (b >= 0))
function mvmc_cells(hr)
    kmax = min(NZU - 1, ceil(Int, maximum(hr) / Δx) + 1)
    # S at the cell centres i = -1 … nx, k = -1 … kmax + 1 (offset 2)
    S = zeros(nx + 2, ny + 2, kmax + 3)
    Threads.@threads for j in -1:ny
        for k in -1:kmax+1, i in -1:nx
            S[i+2, j+2, k+2] = sdf(hr, (i + 0.5) * Δx, (j + 0.5) * Δx, (k + 0.5) * Δx)
        end
    end
    # refined node value: node n at x = n Δx/2: odd n on a centre, even n between two centres
    @inline cidx(n) = isodd(n) ? ((n - 1) ÷ 2, (n - 1) ÷ 2) : (n ÷ 2 - 1, n ÷ 2)
    @inline function fine(a, b, c)
        (i0, i1), (j0, j1), (k0, k1) = cidx(a), cidx(b), cidx(c)
        s = 0.0
        for kk in (k0, k1), jj in (j0, j1), ii in (i0, i1)
            s += S[ii+2, jj+2, kk+2]
        end
        return s / 8
    end
    bad = [Tuple{Int,Int,Int}[] for _ in 1:Threads.maxthreadid()]
    Threads.@threads for j in 0:ny-1
        for k in 0:kmax, i in 0:nx-1
            a, b, c = 2i, 2j, 2k
            f = [fine(a + p, b + q, c + r) for p in 0:2, q in 0:2, r in 0:2]
            ex(q, r) = ncut(f[1, q, r], f[2, q, r]) + ncut(f[2, q, r], f[3, q, r])
            ey(p, r) = ncut(f[p, 1, r], f[p, 2, r]) + ncut(f[p, 2, r], f[p, 3, r])
            ez(p, q) = ncut(f[p, q, 1], f[p, q, 2]) + ncut(f[p, q, 2], f[p, q, 3])
            faces = (ey(1, 1) + ey(1, 3) + ez(1, 1) + ez(1, 3), ey(3, 1) + ey(3, 3) + ez(3, 1) + ez(3, 3),
                     ex(1, 1) + ex(1, 3) + ez(1, 1) + ez(3, 1), ex(3, 1) + ex(3, 3) + ez(1, 3) + ez(3, 3),
                     ex(1, 1) + ex(3, 1) + ey(1, 1) + ey(3, 1), ex(1, 3) + ex(3, 3) + ey(1, 3) + ey(3, 3))
            err = any(n -> n != 0 && n != 2, faces)
            if !err && all(==(2), faces)
                nopen = count(<(0), (f[1, 1, 1], f[3, 1, 1], f[1, 3, 1], f[3, 3, 1], f[1, 1, 3], f[3, 1, 3], f[1, 3, 3], f[3, 3, 3]))
                err = nopen != 4
            end
            err && push!(bad[Threads.threadid()], (i, j, k))
        end
    end
    return reduce(vcat, bad)
end
let v0 = sum(h -> max(h, 0.0), hr), pass = 0, nfix = 0
    while true
        pass += 1
        bad = mvmc_cells(hr)
        @printf("EB check pass %d: %d cells fail\n", pass, length(bad)); flush(stdout)
        (isempty(bad) || pass > 40) && break
        nfix += length(bad)
        s = round(Int, Δx / RES)
        for (i, j, k) in bad                              # columns within 4 m of the cell: filled to their highest
            ir = max(1, 1 + (i - 1) * s):min(mx, 1 + (i + 2) * s); jr = max(1, 1 + (j - 1) * s):min(my, 1 + (j + 2) * s)
            w = @view hr[ir, jr]                          # if mostly solid at the cell centre, else cut to the lowest
            zc = (k + 0.5) * Δx
            if count(>(zc), w) >= length(w) / 2
                w .= max.(w, maximum(w))
            else
                w .= min.(w, minimum(w))
            end
        end
    end
    @printf("EB check: %d cell repairs, building volume × %.3f\n", nfix, sum(h -> max(h, 0.0), hr) / v0)
end
tris = NTuple{4,NTuple{3,Float32}}[]                          # (normal, a, b, c)
function quad!(n, a, b, c, d)                                 # counter-clockwise seen from the side of n
    push!(tris, (n, a, b, c)); push!(tris, (n, a, c, d))
end
f32(x, y, z) = (Float32(x), Float32(y), Float32(z))
for j in 1:my
    y0, y1 = xe(j), xe(j + 1)
    i = 1
    while i <= mx                                             # top and bottom faces, runs of equal height along x
        h = hr[i, j]
        if h == ZB; i += 1; continue; end
        i1 = i
        while i1 < mx && hr[i1+1, j] == h; i1 += 1; end
        x0, x1 = xe(i), xe(i1 + 1)
        quad!(f32(0, 0, 1), f32(x0, y0, h), f32(x1, y0, h), f32(x1, y1, h), f32(x0, y1, h))
        i = i1 + 1
    end
    i = 1
    while i <= mx
        if hr[i, j] == ZB; i += 1; continue; end
        i1 = i
        while i1 < mx && hr[i1+1, j] != ZB; i1 += 1; end
        x0, x1 = xe(i), xe(i1 + 1)
        quad!(f32(0, 0, -1), f32(x0, y0, ZB), f32(x0, y1, ZB), f32(x1, y1, ZB), f32(x1, y0, ZB))
        i = i1 + 1
    end
end
# vertical faces between neighbouring columns of different height (outward: towards the lower column)
for j in 1:my, i in 0:mx
    hl = i >= 1 ? hr[i, j] : ZB; hrr = i < mx ? hr[i+1, j] : ZB
    hl == hrr && continue
    x = xe(i + 1); y0, y1 = xe(j), xe(j + 1)
    lo, hi = minmax(hl, hrr)
    hl > hrr ? quad!(f32(1, 0, 0), f32(x, y0, lo), f32(x, y1, lo), f32(x, y1, hi), f32(x, y0, hi)) :
               quad!(f32(-1, 0, 0), f32(x, y0, lo), f32(x, y0, hi), f32(x, y1, hi), f32(x, y1, lo))
end
for i in 1:mx, j in 0:my
    hs = j >= 1 ? hr[i, j] : ZB; hn_ = j < my ? hr[i, j+1] : ZB
    hs == hn_ && continue
    y = xe(j + 1); x0, x1 = xe(i), xe(i + 1)
    lo, hi = minmax(hs, hn_)
    hs > hn_ ? quad!(f32(0, 1, 0), f32(x0, y, lo), f32(x0, y, hi), f32(x1, y, hi), f32(x1, y, lo)) :
               quad!(f32(0, -1, 0), f32(x0, y, lo), f32(x1, y, lo), f32(x1, y, hi), f32(x0, y, hi))
end
open(joinpath(outdir, "buildings.stl"), "w") do io                # binary STL
    hdr = zeros(UInt8, 80); s = codeunits("Leipzig LoD2 buildings, union of $(RES) m columns"); hdr[1:length(s)] .= s
    write(io, hdr); write(io, UInt32(length(tris)))
    for t in tris
        for v in t; write(io, v[1], v[2], v[3]); end
        write(io, UInt16(0))
    end
end
vol = sum(h -> h == ZB ? 0.0 : h, hr) * RES^2
@printf("buildings.stl: %d triangles, %.1f MB; building volume %.3e m³ (raster %.1f m)\n", length(tris),
        (84 + 50length(tris)) / 1e6, vol, RES)

# ---------------------------------------------------------------- EB as terrain (eb2.geometry = terrain)
# ERF TerrainIF: f = h(x, y) - z with h bilinear between the heights at the nodes and z through the stretched levels
# (erf.terrain_z_levels). On the twice refined level of AMReX (GShopLevel::buildFCData, check_mvmc) vertical faces
# never fail for a height field; a cell fails where its corner heights form a saddle about a refined level, or by the
# 3D corner test. Roofs are put halfway between two refined levels (no thin cut cells under flat roofs), the ground
# 1 m below the domain (the domain bottom stays the ground); a failing cell has its lowest corners raised to the next height.
zlev = BD.stretched_levels(300.0; dz0 = 4.0, z1 = 32.0, r = 1.1)
let dz = zlev[end] - zlev[end-1]
    for _ in 1:3; dz *= 1.1; push!(zlev, zlev[end] + dz); end      # 32 levels (as zlevels32.txt)
end
zfine = sort(vcat(zlev, 0.5 .* (zlev[1:end-1] .+ zlev[2:end])))
zmid = 0.5 .* (zfine[1:end-1] .+ zfine[2:end])
const HG = -1.0
ht = [h > 0.5 ? zmid[argmin(abs.(zmid .- h))] : HG for h in hn]
# features one node wide (a ridge between two ground nodes in x or y, a pit between two building nodes) become knife
# edges with the bilinear surface: first all pits filled (to the lower neighbour), then all ridges removed (filling
# never creates a ridge, removing never a pit of this kind: each phase is repeated until nothing changes)
const CLEAN = get(ENV, "LEIP_ERF_CLEAN", "0") == "1"          # off: with it AMReX's own small-cell fixes hit MVMC
CLEAN && let nr = 0, np = 0
    pit(i, j) = ht[i+1, j+1] <= 0 && ((0 < i < nx && ht[i, j+1] > 0 && ht[i+2, j+1] > 0) ||
                                      (0 < j < ny && ht[i+1, j] > 0 && ht[i+1, j+2] > 0))
    ridge(i, j) = ht[i+1, j+1] > 0 && ((0 < i < nx && ht[i, j+1] <= 0 && ht[i+2, j+1] <= 0) ||
                                       (0 < j < ny && ht[i+1, j] <= 0 && ht[i+1, j+2] <= 0))
    for _ in 1:20
        P = [(i, j) for j in 0:ny, i in 0:nx if pit(i, j)]
        isempty(P) && break
        for (i, j) in P
            c = Float64[]
            0 < i < nx && append!(c, (ht[i, j+1], ht[i+2, j+1]))
            0 < j < ny && append!(c, (ht[i+1, j], ht[i+1, j+2]))
            filter!(>(0), c)
            ht[i+1, j+1] = minimum(c)
        end
        np += length(P)
    end
    for _ in 1:20
        R = [(i, j) for j in 0:ny, i in 0:nx if ridge(i, j)]
        isempty(R) && break
        for (i, j) in R; ht[i+1, j+1] = HG; end
        nr += length(R)
    end
    @printf("EB terrain: %d one-node pits filled, %d ridges removed (%d left)\n", np, nr,
            count(ridge(i, j) for j in 0:ny, i in 0:nx))
end
function terrain_fails(ht)
    kmax = searchsortedfirst(zlev, maximum(ht)) + 1
    @inline H(a, b) = (ia = (a ÷ 2, (a + 1) ÷ 2); jb = (b ÷ 2, (b + 1) ÷ 2);
                       0.25 * (ht[ia[1]+1, jb[1]+1] + ht[ia[2]+1, jb[1]+1] + ht[ia[1]+1, jb[2]+1] + ht[ia[2]+1, jb[2]+1]))
    bad = [Tuple{Int,Int}[] for _ in 1:Threads.maxthreadid()]
    Threads.@threads for j in 0:ny-1
        for i in 0:nx-1
            Hs = [H(2i + p, 2j + q) for p in 0:2, q in 0:2]
            (maximum(Hs) < 0) && continue
            for k in 0:min(kmax, length(zlev) - 2)
                f = [Hs[p, q] - zfine[2k+r] for p in 1:3, q in 1:3, r in 1:3]
                ex(q, r) = ncut(f[1, q, r], f[2, q, r]) + ncut(f[2, q, r], f[3, q, r])
                ey(p, r) = ncut(f[p, 1, r], f[p, 2, r]) + ncut(f[p, 2, r], f[p, 3, r])
                ez(p, q) = ncut(f[p, q, 1], f[p, q, 2]) + ncut(f[p, q, 2], f[p, q, 3])
                faces = (ey(1, 1) + ey(1, 3) + ez(1, 1) + ez(1, 3), ey(3, 1) + ey(3, 3) + ez(3, 1) + ez(3, 3),
                         ex(1, 1) + ex(1, 3) + ez(1, 1) + ez(3, 1), ex(3, 1) + ex(3, 3) + ez(1, 3) + ez(3, 3),
                         ex(1, 1) + ex(3, 1) + ey(1, 1) + ey(3, 1), ex(1, 3) + ex(3, 3) + ey(1, 3) + ey(3, 3))
                err = any(n -> n != 0 && n != 2, faces)
                if !err && all(==(2), faces)
                    err = count(<(0), (f[1, 1, 1], f[3, 1, 1], f[1, 3, 1], f[3, 3, 1], f[1, 1, 3], f[3, 1, 3], f[1, 3, 3], f[3, 3, 3])) != 4
                end
                err && (push!(bad[Threads.threadid()], (i, j)); break)
            end
        end
    end
    return reduce(vcat, bad)
end
let pass = 0, nfix = 0, v0 = sum(h -> max(h, 0.0), ht)
    while true
        pass += 1
        bad = terrain_fails(ht)
        @printf("EB terrain check pass %d: %d cells fail\n", pass, length(bad))
        (isempty(bad) || pass > 60) && break
        nfix += length(bad)
        for (i, j) in bad                                 # the lowest corners up to the next higher corner height
            c = [ht[i+1+p, j+1+q] for p in 0:1, q in 0:1]
            lo = minimum(c); up = filter(>(lo), c); hi = isempty(up) ? lo : minimum(up)
            for p in 0:1, q in 0:1
                ht[i+1+p, j+1+q] == lo && (ht[i+1+p, j+1+q] = hi)
            end
        end
    end
    @printf("EB terrain check: %d repairs, building volume (nodes) × %.3f\n", nfix, sum(h -> max(h, 0.0), ht) / v0)
end
# averages of 2 or 4 node heights (the refined nodes) must not fall exactly on a refined level (f = 0: zero-volume
# cells, which AMReX then covers): a deterministic offset of up to ±0.4 m on the building heights
let jit(i, j) = 0.4 * (2 * ((i * 7919 + j * 104729) % 1000) / 999 - 1)
    for j in 0:ny, i in 0:nx
        ht[i+1, j+1] > 0 && (ht[i+1, j+1] += jit(i, j))
    end
    @printf("EB terrain after the offsets: %d cells fail the check\n", length(terrain_fails(ht)))
end
open(joinpath(outdir, "buildings_eb_terrain.txt"), "w") do io
    println(io, nx + 1); println(io, ny + 1)
    for i in 0:nx; @printf(io, "%.3f\n", i * Δx); end
    for j in 0:ny; @printf(io, "%.3f\n", j * Δx); end
    for i in 0:nx, j in 0:ny; @printf(io, "%.4f\n", ht[i+1, j+1]); end
end

# ---------------------------------------------------------------- sounding, inflow, levels
zf = BD.stretched_levels(300.0; dz0 = 4.0, z1 = 32.0, r = 1.1)
θ0, N, g = 300.0, 0.01, 9.81
θz(z) = θ0 * exp(N^2 * z / g)
open(joinpath(outdir, "input_sounding"), "w") do io
    @printf(io, "%.2f %.4f 0.0\n", 1000.0, θ0)
    for z in 0.0:2.0:400.0; @printf(io, "%.1f %.4f 0.0 %.3f 0.0\n", z, θz(z), U0); end
end
open(joinpath(outdir, "inflow.txt"), "w") do io
    for z in 0.0:2.0:400.0; @printf(io, "%.1f %.3f 0.0 0.0 %.4f\n", z, U0, θz(z)); end
end
open(joinpath(outdir, "zlevels.txt"), "w") do io
    println(io, join((@sprintf("%.3f", z) for z in zf), " "))
end
@printf("levels: %d (dz %.1f … %.1f m), files in %s\n", length(zf) - 1, minimum(diff(zf)), maximum(diff(zf)), outdir)
