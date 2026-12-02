# Flow over the campus of the TU Dresden with orography (DGM1) and buildings (LoD2) as one cut-cell geometry, driven
# by ICON-D2 (demonstration): the column of ICON-D2 above the campus gives the initial state and the time-dependent
# targets u(z, t), v(z, t), θ(z, t) of a lateral nudging frame along all four edges. DD_LATERAL = open (default): open
# lateral boundaries (CutGrid lateral = :open, Davies: the targets in the halo and on the boundary faces, the mass of
# the domain kept by the normal velocity), the real terrain up to the edges; DD_LATERAL = periodic: the periodic domain
# as a limited area, the terrain made periodic in the frame. FV3DKA.CutKA with Ros2AMF + acoustic multigrid, ASAM wall
# functions, surface energy balance, Smagorinsky.
#
# Domain: E 409 400 … 411 704, N 5 652 500 … 5 654 292 (EPSG:25833; 2304 m × 1792 m, Δx = 4 m, 576 × 448 columns), from
# the Weißeritz valley in the west over the campus to the Räcknitz heights in the south-east; terrain 113 … 223 m a.s.l.
# Levels 4 m up to 170 m above the lowest point, stretched (× 1.15) to H = 600 m, sponge above 450 m. Nudging frame of
# width DD_FRAME = 192 m (rate DD_ALPHA = 0.02 1/s at the edges); buildings that reach into the frame are left out;
# periodic: the terrain is made periodic in the frame at the east and north edges (Buildings.periodic_terrain).
#
# Data (GeoSN open data, dl-de/by-2-0; DWD open data): DD_DIR (default /scratch/b/b383021/CityDresden) with
#     lod2/lod2_33EEE_NNNN_2_sn.gml     LoD2 CityGML tiles (2 km)
#     dgm1_tu.asc                       DGM1 cut to the domain (+ margin) as ESRI ASCII grid (gdal_translate)
#     icon/icon_column.txt              ICON-D2 column above the campus: hour level z_full u v w T p qv (icon_column.sh)
#
#     julia -t 16 --project=gpuenv examples/dresden_tu.jl geometry           (writes out/dresden_grid[_open].bin, dresden_terrain[_open].bin)
#     DD_PX=2 DD_PY=2 BUILDINGS_GPU=1 srun -n 4 gpu_wrapper.sh -n 4 -e "julia --project=gpuenv examples/dresden_tu.jl [T] [Δt] [nout]"
#
# DD_HOUR0: the ICON hour (UTC) at t = 0 (default 10); DD_Z0 (0.1), DD_SURF (1), DD_SMAG (1), DD_CS (0.2).

using MultiRate, Printf, LinearAlgebra, SparseArrays, Serialization, KernelAbstractions
const ONGPU = get(ENV, "BUILDINGS_GPU", "0") == "1"
ONGPU && @eval using CUDA
const PX, PY = parse(Int, get(ENV, "DD_PX", "1")), parse(Int, get(ENV, "DD_PY", "1"))
const PAR = PX * PY > 1
PAR && @eval (using MPI; MPI.Init())
const MODE = length(ARGS) >= 1 && ARGS[1] == "geometry" ? "geometry" : "run"
const TS = MultiRate.TimeStepping
const F3 = MultiRate.FV3D
const K = MultiRate.FV3DKA
const CM = MultiRate.Common
const BD = MultiRate.Buildings
include(joinpath(@__DIR__, "..", "test", "cutka_projection.jl"))
out = joinpath(@__DIR__, "out"); mkpath(out)
const DIR = get(ENV, "DD_DIR", "/scratch/b/b383021/CityDresden")

# ------------------------------------------------------------------ geometry
const X0, Y0 = 409400.0, 5652500.0
const Δx = 4.0
const Lx, Ly = 2304.0, 1792.0
const FRAME = parse(Float64, get(ENV, "DD_FRAME", "192"))
const LATERAL = Symbol(get(ENV, "DD_LATERAL", "open"))
LATERAL in (:open, :periodic) || error("DD_LATERAL: open or periodic")
const LTAG = LATERAL === :open ? "_open" : ""
gridfile = joinpath(out, "dresden_grid$LTAG.bin"); terrainfile = joinpath(out, "dresden_terrain$LTAG.bin")
zf = BD.stretched_levels(600.0; dz0 = 4.0, z1 = 170.0, r = 1.15)

if MODE == "geometry"
    files = [joinpath(DIR, "lod2", "lod2_33$(e)_$(n)_2_sn.gml") for e in 408:2:410 for n in 5652:2:5654]
    t = @elapsed polys = BD.read_citygml(files)
    byb = Dict{Int,Vector{BD.BuildingPolygon}}()
    for P in polys; push!(get!(byb, P.building, BD.BuildingPolygon[]), P); end
    keep = BD.BuildingPolygon[]; nb = 0
    for (b, Ps) in byb               # inside the domain, outside the nudging frame
        pts = [p for P in Ps for r in P.rings for p in r]
        xmin, xmax = extrema(p[1] - X0 for p in pts); ymin, ymax = extrema(p[2] - Y0 for p in pts)
        (xmin >= FRAME && xmax <= Lx - FRAME && ymin >= FRAME && ymax <= Ly - FRAME) || continue
        global nb += 1
        for P in Ps; push!(keep, BD.BuildingPolygon(nb, P.rings)); end
    end
    @printf("CityGML: %d files, %d polygons in %.1f s; %d buildings in the domain\n", length(files), length(polys), t, nb)
    t = @elapsed T = BD.read_terrain(joinpath(DIR, "dgm1_tu.asc"))
    zl(x, y) = T(x + X0, y + Y0)
    zr = minimum(zl(x, y) for x in 0:2:Lx, y in 0:2:Ly)
    zsp = LATERAL === :open ? (x, y) -> zl(x, y) - zr : BD.periodic_terrain((x, y) -> zl(x, y) - zr, Lx, Ly; wx = FRAME, wy = FRAME)
    t = @elapsed φ = BD.building_levelset(keep; origin = (X0, Y0), L = (Lx, Ly), z0 = zr, terrain = zsp)
    tl = BD.sample_terrain(φ, 2.0)
    @printf("terrain (DGM1): %.1f … %.1f m a.s.l.; level set: %d solids, highest point %.1f m above %.1f m, %.1f s\n",
            zr, zr + maximum(tl.h), length(φ.solids), φ.hmax, zr, t); flush(stdout)
    t = @elapsed cg = BD.cut_geometry(φ; Δx, zf, nsub = (8, 8), δsub = 0.5)
    nr, vr, nf = BD.remove_small_cells!(cg; vmin = 0.1, amin = 0.1, periodic = LATERAL === :periodic)
    @printf("small cells removed: %d, %.1e of the fluid volume; small faces closed: %d\n", nr, vr, nf)
    g3 = BD.fv3d_grid(cg; limiter = :koren)
    @printf("grid %d × %d × %d (dz %.0f … %.1f m), %d cut cells, %d solid, %d masked, geometry %.0f s\n", g3.nx, g3.ny, g3.nz,
            minimum(g3.dzc), maximum(g3.dzc), count(0 .< g3.Vf .< 1), count(g3.Vf .== 0), count(g3.mask), t)
    serialize(gridfile, g3); serialize(terrainfile, (tl, zr))
    println("grid: ", gridfile)
    exit()
end

g3 = deserialize(gridfile)
const ZS, ZR = deserialize(terrainfile)               # ground height (local coordinates), height of z = 0 a.s.l.
const RANK = PAR ? MPI.Comm_rank(MPI.COMM_WORLD) : 0
macro root(ex); :(RANK == 0 && $(esc(ex))); end
k10(i, j) = F3.level(g3, ZS((i - 0.5) * g3.dx, (j - 0.5) * g3.dy) + 10.0)
Tend = length(ARGS) >= 1 ? parse(Float64, ARGS[1]) : 1800.0
Δt = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : 0.5
nout = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 18
hour0 = parse(Float64, get(ENV, "DD_HOUR0", "10"))
z0 = parse(Float64, get(ENV, "DD_Z0", "0.1"))
surf = get(ENV, "DD_SURF", "1") == "1" && z0 > 0
smag = get(ENV, "DD_SMAG", "1") == "1"
cs = parse(Float64, get(ENV, "DD_CS", "0.2"))
αn = parse(Float64, get(ENV, "DD_ALPHA", "0.02"))

# ------------------------------------------------------------------ ICON-D2 column: profiles of the hours
gas = CM.Gas()
const cp = gas.R * gas.γ / (gas.γ - 1)
A = reduce(vcat, [parse.(Float64, split(l))' for l in eachline(joinpath(DIR, "icon", "icon_column.txt")) if !startswith(l, "#")])
                                                                        # hour level z_full u v w T p qv
hours = sort(unique(A[:, 1]))
"""Profiles of ICON hour h at the model heights z (local): u, v, θ by linear interpolation in the height above sea
level (constant extrapolation below the lowest and above the highest level); p at the lowest level."""
function icon_profiles(h)
    B = sortslices(A[A[:, 1] .== h, :]; dims = 1, by = r -> r[3])
    zi = B[:, 3] .- ZR
    θi = B[:, 7] .* (gas.p00 ./ B[:, 8]) .^ (gas.R / cp)
    ip(v) = z -> (k = searchsortedlast(zi, z); k == 0 ? v[1] : k == length(zi) ? v[end] :
                  v[k] + (v[k+1] - v[k]) * (z - zi[k]) / (zi[k+1] - zi[k]))
    return (u = ip(B[:, 4]), v = ip(B[:, 5]), θ = ip(θi), p1 = B[1, 8], z1 = zi[1], θ1 = θi[1])
end
P = Dict(h => icon_profiles(h) for h in hours)
"""Targets at the time t (s) after hour0: linear in time between the ICON hours."""
function targets(t)
    h = hour0 + t / 3600
    a = clamp(searchsortedlast(hours, h), 1, length(hours) - 1); b = a + 1
    s = clamp((h - hours[a]) / (hours[b] - hours[a]), 0.0, 1.0)
    f(sym) = z -> (1 - s) * getfield(P[hours[a]], sym)(z) + s * getfield(P[hours[b]], sym)(z)
    return (u = f(:u), v = f(:v), θ = f(:θ))
end
tg0 = targets(0.0)
# hydrostatic start from θ(z) of ICON: Exner function upwards from the lowest ICON level
p0 = P[hour0]
πs = (p0.p1 / gas.p00)^(gas.R / cp)
zq = range(min(0.0, p0.z1), g3.zf[end]; step = 1.0); πq = similar(collect(zq))
πq[1] = πs + gas.g / cp * sum(1 / tg0.θ(z) for z in zq[1]:1.0:p0.z1-1; init = 0.0)   # from z1 down to zq[1]
for n in 2:length(zq); πq[n] = πq[n-1] - gas.g / (cp * tg0.θ(zq[n] - 0.5)); end
ρz(z) = (n = clamp(round(Int, z - zq[1]) + 1, 1, length(zq)); π = πq[n]; gas.p00 * π^(cp / gas.R) / (gas.R * π * tg0.θ(z)))
Θz(z) = ρz(z) * tg0.θ(z)
@root @printf("ICON-D2: hours %s UTC, start %g UTC; at %.0f m above z = 0: u %.1f v %.1f m/s θ %.1f K; at 300 m: u %.1f v %.1f θ %.1f\n",
              string(Int.(hours)), hour0, 10.0, tg0.u(10.0), tg0.v(10.0), tg0.θ(10.0), tg0.u(300.0), tg0.v(300.0), tg0.θ(300.0))
@root @printf("grid %d × %d × %d, %d cut cells; Δt %.2f s, %d × %d %s; %s, frame %.0f m, α %.3f 1/s\n", g3.nx, g3.ny, g3.nz,
              count(0 .< g3.Vf .< 1), Δt, PX, PY, ONGPU ? "GPUs" : "CPU tiles", LATERAL, FRAME, αn)

# ------------------------------------------------------------------ model and initial state
F3.FV3D_PRESSURE_FORM[] = :product
F3.FV3D_MASK_JFORM[] = :partial
F3.FV3D_HEVI_BETA[] = 0.5
m3 = F3.Model3D(g3, gas, ρz, Θz)
ρa = F3.hydrostatic_column(m3, Θz; ρbottom = ρz(g3.zc[1]))
q0file = joinpath(out, "dresden_q0_$(Int(hour0))$LTAG.bin")
if RANK == 0 && !(isfile(q0file) && mtime(q0file) > mtime(gridfile))
    t = @elapsed q0 = project_divfree(m3, F3.project3d(m3, (x, y, z) -> (k = F3.level(g3, z);
                         (ρa[k], ρa[k] * tg0.u(g3.zc[k]), ρa[k] * tg0.v(g3.zc[k]), 0.0, Θz(g3.zc[k])))); tol = 1e-6, maxit = 400)
    serialize(q0file, q0)
    @printf("divergence-free start: %.0f s\n", t); flush(stdout)
end
PAR && MPI.Barrier(MPI.COMM_WORLD)
q0 = deserialize(q0file)
backend = ONGPU ? CUDABackend() : KernelAbstractions.CPU()
if PAR
    dec = K.mpi_decomp(PX, PY); cx, cy = K.decomp_coords(dec)
    cgrid = K.CutGrid(g3; px = PX, py = PY, cx, cy, backend, lateral = LATERAL)
else
    cgrid = K.CutGrid(g3; backend, lateral = LATERAL)
end
doy = 334.0                                                     # 30 November
kw = (gas, sponge = (450.0, 0.05), nudge = (; frame = FRAME, αmax = αn, tg0..., ρ = ρa), jform = :partial, vertical = :implicit,
      prec = :columns, drag = z0 > 0 ? (; z0) : nothing,
      surface = surf ? (; forcing = K.SolarForcing(lat = 51.03, lon = 13.73, doy = doy, t0 = hour0 * 3600.0), nrays = 64, zs = ZS) : nothing,
      smagorinsky = smag ? F3.Smagorinsky(; cs) : nothing)
m = PAR ? K.CutKA(cgrid, dec; kw...) : K.CutKA(cgrid; kw...)
Q = K.ka_state(m, g3, q0)
if surf
    K.ka_surface_init!(m, Q)
    r = K.ka_radiation!(m)
    sfi = K.surface_fields(m)
    @root @printf("surface: %d facets (ground %d, walls %d, roofs %d), mean SVF %.2f / %.2f / %.2f, sun %s, S_dir %.0f, S_dif %.0f W/m², lit %d (rank 0 tile)\n",
                  length(sfi.cls), (count(==(c), sfi.cls) for c in 1:3)..., (sum(sfi.svf[sfi.cls .== c]) / max(1, count(==(c), sfi.cls)) for c in 1:3)...,
                  round.(r.sun, digits = 3), r.Sdir, r.Sdif, r.lit)
end
tabr = TS.ros_tableau(:Ros2AMF)
wr = K.CutRos(m, tabr.s; aprec = :mgp, jgrav = :explicit, restart = parse(Int, get(ENV, "DD_RESTART", "30")))   # 2 restart vectors of the whole state each
K.ros_energy_norm!(wr)
U0 = max(2.0, hypot(tg0.u(100.0), tg0.v(100.0)))
atol = 1e-4 * 0.5 * ρa[1] * U0^2
gstate(Q) = PAR ? K.allreduce_sum(dec, K.global_state(m, g3, Q)) : K.global_state(m, g3, Q)

# ------------------------------------------------------------------ run
nsteps = round(Int, Tend / Δt); t0 = time()
tw = @elapsed for n in 1:nsteps
    n % max(1, round(Int, 60 / Δt)) == 0 && K.ka_set_nudging!(m; targets(n * Δt)...)    # new targets every minute
    K.ka_ros_step!(m, Q, Δt, tabr, wr; tol = 1e-3, atol, ros = :amf)
    surf && K.ka_surface_step!(m, Δt)
    if n % max(1, nsteps ÷ nout) == 0 || n == nsteps
        q = gstate(Q)
        if RANK == 0
            wv = F3.vertical_velocity(m3, q)
            wm, iw = findmax(abs, wv)
            sp10 = [hypot(q[F3.iU(g3, i, j, k10(i, j))], q[F3.iV(g3, i, j, k10(i, j))]) / q[F3.iρ(g3, i, j, k10(i, j))]
                    for i in 1:g3.nx, j in 1:g3.ny if g3.Vf[i, j, k10(i, j)] > 0]
            tg = targets(n * Δt)
            @printf("t = %6.1f s (%.2f UTC): max|w| %.2f m/s at %s, |u|(10 m) mean %.2f max %.2f m/s (target at 100 m: %.1f, %.1f), its %.1f, ΔΘ %.1e, ΔM %.1e%s, %.0f s\n",
                    n * Δt, hour0 + n * Δt / 3600, wm, Tuple(iw), sum(sp10) / length(sp10), maximum(sp10), tg.u(100.0), tg.v(100.0),
                    sum(wr.its) / max(1, length(wr.its)), F3.total3d(m3, q, :Θ) / F3.total3d(m3, q0, :Θ) - 1,
                    F3.total3d(m3, q, :ρ) / F3.total3d(m3, q0, :ρ) - 1, m.ob === nothing ? "" : @sprintf(" (δu %.1e m/s)", m.ob.δu), time() - t0)
            if smag
                νt = K.eddy_viscosity(m, Q)
                @printf("              eddy viscosity max %.2f, mean %.3f m²/s (rank 0 tile)\n", maximum(νt), sum(νt) / count(>(0), νt))
            end
            if surf
                sfo = K.surface_fields(m)
                mT(c) = (v = sfo.Ts[sfo.cls .== c]; isempty(v) ? NaN : sum(v) / length(v))
                @printf("              T_s mean ground %.1f, walls %.1f, roofs %.1f K (rank 0 tile)\n", mT(1), mT(2), mT(3))
            end
            any(isnan, q) && error("NaN at step $n")
            serialize(joinpath(out, "dresden_state$LTAG.bin"), (q, n, Δt))
            flush(stdout)
        end
        empty!(wr.its)
    end
end
tot = sum(wr.tsec)
@root @printf("%d steps (Δt %.2f s) in %.0f s: %.2f s per step; setup %.0f %%, N(Y) %.0f %%, acoustic %.0f %%, advection %.0f %% of the solver time\n",
              nsteps, Δt, tw, tw / nsteps, (100 .* wr.tsec ./ tot)...)
@root println("state: ", joinpath(out, "dresden_state$LTAG.bin"))
PAR && MPI.Finalize()
