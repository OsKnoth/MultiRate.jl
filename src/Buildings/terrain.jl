# Orography for the cut-cell geometry: a terrain height z_s(x, y) on a regular grid (digital elevation model, DEM) or
# from the base heights of the buildings; it enters the level set of the buildings as a further solid, the ground
# below z_s, so that terrain and buildings are one cut-cell geometry (as in ASAM).

"""
Terrain heights on a regular grid in GIS coordinates: h[i, j] at (x0 + (i - 1) δx, y0 + (j - 1) δy) (metres above sea
level). Callable: `T(x, y)` (bilinear, clamped at the edges of the grid).
"""
struct Terrain
    x0::Float64; y0::Float64
    δx::Float64; δy::Float64
    h::Matrix{Float64}
end
function (T::Terrain)(x, y)
    nx, ny = size(T.h)
    sx = clamp((x - T.x0) / T.δx, 0.0, nx - 1.0); sy = clamp((y - T.y0) / T.δy, 0.0, ny - 1.0)
    i = min(floor(Int, sx), nx - 2); j = min(floor(Int, sy), ny - 2)
    a, b = sx - i, sy - j
    h = T.h
    @inbounds return (1 - b) * ((1 - a) * h[i+1, j+1] + a * h[i+2, j+1]) + b * ((1 - a) * h[i+1, j+2] + a * h[i+2, j+2])
end

"""
    read_terrain(files) -> Terrain

A DEM from XYZ text files (one point `x y z` per line, separators blank, comma or semicolon, e.g. the DGM1 / DGM2 of
the German states, several tiles allowed), an ESRI ASCII grid (`.asc`: ncols, nrows, xllcorner / xllcenter, …,
cellsize, NODATA_value) or a Surfer ASCII grid (`.grd`, DSAA, e.g. the Bolund orography). The points of the XYZ files must lie on one regular grid (gaps are filled from the nearest
neighbours of the same row or column).
"""
function read_terrain(files)
    files isa AbstractString && (files = [files])
    all(f -> lowercase(splitext(f)[2]) == ".asc", files) && length(files) == 1 && return _read_asc(files[1])
    all(f -> lowercase(splitext(f)[2]) == ".grd", files) && length(files) == 1 && return _read_grd(files[1])
    X = Float64[]; Y = Float64[]; Z = Float64[]
    for f in files
        for line in eachline(f)
            s = split(strip(line), (' ', '\t', ',', ';'); keepempty = false)
            length(s) >= 3 || continue
            v = tryparse.(Float64, s[1:3])
            any(isnothing, v) && continue
            push!(X, v[1]); push!(Y, v[2]); push!(Z, v[3])
        end
    end
    isempty(X) && error("read_terrain: no points")
    _spacing(v) = (u = sort!(unique(v)); length(u) > 1 ? minimum(diff(u)) : 1.0)
    δx, δy = _spacing(X), _spacing(Y)
    x0, y0 = minimum(X), minimum(Y)
    nx, ny = round(Int, (maximum(X) - x0) / δx) + 1, round(Int, (maximum(Y) - y0) / δy) + 1
    h = fill(NaN, nx, ny)
    for n in eachindex(X)
        h[round(Int, (X[n] - x0) / δx) + 1, round(Int, (Y[n] - y0) / δy) + 1] = Z[n]
    end
    _fill_gaps!(h)
    return Terrain(x0, y0, δx, δy, h)
end
"""Surfer GRD ASCII (DSAA): nx ny, xmin xmax, ymin ymax, zmin zmax, then the values row by row from ymin (south)."""
function _read_grd(f)
    v = Float64[]; hdr = String[]
    for line in eachline(f)
        s = split(strip(line))
        isempty(s) && continue
        if length(hdr) < 5
            push!(hdr, strip(line)); continue
        end
        append!(v, parse.(Float64, s))
    end
    hdr[1] == "DSAA" || error("read_terrain: $f is no Surfer DSAA grid")
    nx, ny = parse.(Int, split(hdr[2]))
    xa, xb = parse.(Float64, split(hdr[3])); ya, yb = parse.(Float64, split(hdr[4]))
    length(v) == nx * ny || error("read_terrain: $f has $(length(v)) values, $(nx * ny) expected")
    h = collect(reshape(v, nx, ny))                                # h[i, j], i along x, row j at y_j
    h[h .>= 1.70141e38] .= NaN                                     # Surfer blanking value
    _fill_gaps!(h)
    return Terrain(xa, ya, (xb - xa) / (nx - 1), (yb - ya) / (ny - 1), h)
end
function _read_asc(f)
    hdr = Dict{String,Float64}()
    rows = Vector{Float64}[]
    for line in eachline(f)
        s = split(strip(line))
        isempty(s) && continue
        if tryparse(Float64, s[1]) === nothing
            hdr[lowercase(s[1])] = parse(Float64, s[2])
        else
            push!(rows, parse.(Float64, s))
        end
    end
    nc, nr, cs = Int(hdr["ncols"]), Int(hdr["nrows"]), hdr["cellsize"]
    x0 = haskey(hdr, "xllcenter") ? hdr["xllcenter"] : hdr["xllcorner"] + cs / 2
    y0 = haskey(hdr, "yllcenter") ? hdr["yllcenter"] : hdr["yllcorner"] + cs / 2
    nd = get(hdr, "nodata_value", -9999.0)
    v = reduce(vcat, rows)
    length(v) == nc * nr || error("read_terrain: $f has $(length(v)) values, $(nc * nr) expected")
    h = Matrix{Float64}(undef, nc, nr)
    for r in 1:nr, c in 1:nc                       # first row of the file: the northern edge
        z = v[(r - 1) * nc + c]
        h[c, nr - r + 1] = z == nd ? NaN : z
    end
    _fill_gaps!(h)
    return Terrain(x0, y0, cs, cs, h)
end
"""Fill NaN entries by repeated averaging of the defined neighbours."""
function _fill_gaps!(h)
    nx, ny = size(h)
    all(isnan, h) && error("terrain: no defined heights")
    while any(isnan, h)
        g = copy(h)
        for j in 1:ny, i in 1:nx
            isnan(h[i, j]) || continue
            s = 0.0; n = 0
            for (a, b) in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1))
                (1 <= a <= nx && 1 <= b <= ny && !isnan(h[a, b])) || continue
                s += h[a, b]; n += 1
            end
            n > 0 && (g[i, j] = s / n)
        end
        h .= g
    end
    return h
end

"""
    terrain_from_buildings(polys; origin, L, δ = 8.0, tol = 0.5, smooth = 2) -> Terrain

A terrain without a DEM: the ground heights of LoD1/LoD2 buildings (the vertices of a building within `tol` of its
lowest vertex: the footprint on its ground) interpolated to the grid of spacing δ over the domain `origin`,
`L = (Lx, Ly)` (GIS coordinates) by inverse distance weighting (the 8 nearest footprint points, searched in growing
rings of bins), then `smooth` passes of a 1-2-1 filter. A rough substitute: streets and open land get the heights of
the surrounding houses.
"""
function terrain_from_buildings(polys::Vector{BuildingPolygon}; origin, L, δ::Real = 8.0, tol::Real = 0.5, smooth::Int = 2)
    x0, y0 = Float64.(origin); Lx, Ly = Float64.(L)
    byb = Dict{Int,Vector{V3}}()
    for P in polys, r in P.rings, p in r
        push!(get!(byb, P.building, V3[]), p)
    end
    pts = V3[]
    for (_, ps) in byb
        zg = minimum(p[3] for p in ps)
        for p in ps
            p[3] <= zg + tol && push!(pts, p)
        end
    end
    isempty(pts) && error("terrain_from_buildings: no buildings")
    nx, ny = ceil(Int, Lx / δ) + 1, ceil(Int, Ly / δ) + 1
    bs = 4δ
    bins = Dict{Tuple{Int,Int},Vector{Int}}()
    for (n, p) in enumerate(pts)
        push!(get!(bins, (floor(Int, (p[1] - x0) / bs), floor(Int, (p[2] - y0) / bs)), Int[]), n)
    end
    nbx, nby = ceil(Int, Lx / bs) + 1, ceil(Int, Ly / bs) + 1
    rmax = max(nbx, nby) + maximum(abs(k[1]) + abs(k[2]) for k in keys(bins))
    h = zeros(nx, ny)
    @threads for j in 1:ny
        cand = Tuple{Float64,Int}[]
        for i in 1:nx
            x, y = x0 + (i - 1) * δ, y0 + (j - 1) * δ
            bx, by = floor(Int, (x - x0) / bs), floor(Int, (y - y0) / bs)
            empty!(cand)
            r = 0
            while r <= rmax
                for a in bx-r:bx+r, b in by-r:by+r
                    max(abs(a - bx), abs(b - by)) == r || continue
                    for n in get(bins, (a, b), Int[])
                        p = pts[n]
                        push!(cand, ((p[1] - x)^2 + (p[2] - y)^2, n))
                    end
                end
                # points of ring r + 1 are farther than r bs: enough candidates within that distance
                count(c -> c[1] <= (r * bs)^2, cand) >= 8 && break
                r += 1
            end
            sort!(cand)
            s = 0.0; w = 0.0
            for (d2, n) in cand[1:min(8, length(cand))]
                d2 < 1e-6 && (s = pts[n][3]; w = 1.0; break)
                s += pts[n][3] / d2; w += 1 / d2
            end
            h[i, j] = s / w
        end
    end
    for _ in 1:smooth
        g = copy(h)
        for j in 1:ny, i in 1:nx
            s = 0.0; w = 0.0
            for a in -1:1, b in -1:1
                (1 <= i + a <= nx && 1 <= j + b <= ny) || continue
                c = (2 - abs(a)) * (2 - abs(b))
                s += c * g[i+a, j+b]; w += c
            end
            h[i, j] = s / w
        end
    end
    return Terrain(x0, y0, Float64(δ), Float64(δ), h)
end

"""
The terrain in the local coordinates of the level set: z_s(x, y) = T(x + x0, y + y0) - zr for a `Terrain` in GIS
coordinates, or a function zs(x, y) given in local coordinates; `δ`: the step of the slope (finite differences),
`zmax`: the highest point in the domain, `cmax`: the maxima of the cells of the bin grid (size `bs`, for
`solid_near`).
"""
struct LocalTerrain{F}
    zs::F
    δ::Float64
    zmin::Float64
    zmax::Float64
    bs::Float64
    cmax::Matrix{Float64}
end
"""Local terrain of the domain [0, Lx] × [0, Ly]: z_s sampled with spacing ≤ δ (the maxima of every bin of size bs
over its nodes plus `pad`, conservative for a bilinear DEM of spacing ≥ the sampling)."""
function LocalTerrain(zs, Lx, Ly; δ::Real = 1.0, bs::Real = 16.0, pad::Real = 1.0)
    nbx, nby = ceil(Int, Lx / bs), ceil(Int, Ly / bs)
    m = max(1, ceil(Int, bs / δ))
    cmax = fill(-Inf, nbx, nby)
    zmin = Inf
    for b in 1:nby, a in 1:nbx, q in 0:m, p in 0:m
        z = zs((a - 1 + p / m) * bs, (b - 1 + q / m) * bs)
        cmax[a, b] = max(cmax[a, b], z + pad)
        zmin = min(zmin, z)
    end
    return LocalTerrain(zs, Float64(δ), zmin, maximum(cmax), Float64(bs), cmax)
end
@inline (T::LocalTerrain)(x, y) = T.zs(x, y)
"""Signed distance (first order) to the terrain: (z - z_s) / √(1 + |∇z_s|²), negative below the ground."""
@inline function terrain_phi(T::LocalTerrain, x, y, z)
    d = T.δ
    gx = (T.zs(x + d, y) - T.zs(x - d, y)) / 2d
    gy = (T.zs(x, y + d) - T.zs(x, y - d)) / 2d
    return (z - T.zs(x, y)) / sqrt(1 + gx^2 + gy^2)
end
"""Whether the terrain may reach above z0 in the box [x0, x1] × [y0, y1] (bins of the maxima)."""
function terrain_near(T::LocalTerrain, x0, x1, y0, y1, z0)
    nbx, nby = size(T.cmax)
    a0, a1 = clamp(floor(Int, x0 / T.bs) + 1, 1, nbx), clamp(floor(Int, x1 / T.bs) + 1, 1, nbx)
    b0, b1 = clamp(floor(Int, y0 / T.bs) + 1, 1, nby), clamp(floor(Int, y1 / T.bs) + 1, 1, nby)
    for b in b0:b1, a in a0:a1
        z0 <= T.cmax[a, b] && return true
    end
    return false
end

"""
    periodic_terrain(zs, Lx, Ly; wx = 0, wy = 0) -> function (x, y)

A terrain of local coordinates made periodic for the periodic lateral boundaries: in the strips of width wx at the
east and wy at the north edge the difference to the opposite edge is blended in with a smoothstep,
z(x, y) = z_s(x, y) + S((x - Lx + wx)/wx) (z_s(0, y) - z_s(Lx, y)) (then the same in y); wx = 0: unchanged in x.
Buildings in the strips are partly buried where the ground is raised (their prisms reach below the terrain).
"""
function periodic_terrain(zs, Lx::Real, Ly::Real; wx::Real = 0.0, wy::Real = 0.0)
    S(s) = (s = clamp(s, 0.0, 1.0); s^2 * (3 - 2s))
    zx(x, y) = wx > 0 ? zs(x, y) + S((x - Lx + wx) / wx) * (zs(0.0, y) - zs(Float64(Lx), y)) : zs(x, y)
    return (x, y) -> wy > 0 ? zx(x, y) + S((y - Ly + wy) / wy) * (zx(x, 0.0) - zx(x, Float64(Ly))) : zx(x, y)
end

"""The terrain of the level set φ sampled to a `Terrain` in local coordinates with spacing δ (to save with the grid,
e.g. for `cut_surface(…; zs)`)."""
function sample_terrain(φ, δ::Real = 2.0)
    nx, ny = round(Int, φ.Lx / δ) + 1, round(Int, φ.Ly / δ) + 1
    return Terrain(0.0, 0.0, Float64(δ), Float64(δ), [ground_at(φ, (i - 1) * δ, (j - 1) * δ) for i in 1:nx, j in 1:ny])
end
