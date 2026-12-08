# The MUST wind-tunnel experiment (COST 732, EWTL Hamburg, scale 1:75; Mock Urban Setting Test, Biltoft 2001, Yee and
# Biltoft 2004): neutral flow through the array of 10 × 12 shipping containers (12.2 × 2.42 × 2.54 m, the VIP car H5
# 6.1 × 2.44 × 3.51 m), recomputed at full scale with FV3DKA.CutKA (containers as cut cells, open lateral boundaries with
# a nudging frame, turbulent inflow by recycling, log-law wall functions, Smagorinsky) and compared with the wind-tunnel
# data: U/Uref, V/Uref, rms values and fluxes in the horizontal planes Z = 0.5 H, H, 2 H (coarse grid), the fine patches,
# the vertical profiles, the UW planes and the approach flow at X = -144 m. Uref: the mean speed of the undisturbed
# approach flow at zref = 7.29 m (wind tunnel), in the LES the mean at X = -144 m, zref.
#
# The wind-tunnel frame: X along the mean wind, origin in the array centre; the container corners for the wind
# directions 0, -30, -45, -60, -90° are given in this frame (geometry table), the model x, y are X, Y shifted.
#
# Data: the COST732-MUST tables as CSV (one file per sheet, `<book>__<sheet>.csv`, converted from the .xls) in MU_DATA
# (default /scratch/b/b383021/MUST/windtunnel/csv).
#
#     julia -t 16 --project=gpuenv examples/must.jl geometry            (writes out/must_grid_<D>_<Δx>.bin)
#     BUILDINGS_GPU=1 julia --project=gpuenv examples/must.jl [Tspin = 200] [Tavg = 400] [Δt = 0.1]
#
# Environment: MU_DIR = 0 (wind direction: 0, -30, -45, -60, -90), MU_DX = 1 (m), MU_FUP = 200 (fetch upstream of the
# array), MU_FDN = 100 (downstream), MU_YM = 50 (lateral margin), MU_H = 80 (lid), MU_UREF = 8 (m/s at zref = 7.29 m),
# MU_Z0 = 0.0165 (roughness length of the log-law inflow; MU_Z0W: of the wall functions, default MU_Z0), MU_ROUGH = 1
# (the roughness blocks of the wind tunnel in the fetch, recycling plane midway between two rows), MU_FRAME = 16 (m),
# MU_INFLOW = recycle (plane x = MU_XR,
# default 0.6 MU_FUP from the inflow) | cell, MU_CS = 0.1 (Smagorinsky), MU_NOISE = 2 (m/s, initial block noise below
# 20 m), MU_OUT = 0 (ADIOS2 output every MU_OUT s, out/must_<tag>.bp), MU_OUTMPI = 1, MU_PX, MU_PY (MPI).

using MultiRate, Printf, LinearAlgebra, SparseArrays, Serialization, KernelAbstractions
const ONGPU = get(ENV, "BUILDINGS_GPU", "0") == "1"
ONGPU && @eval using CUDA
const OUTEVERY = parse(Float64, get(ENV, "MU_OUT", "0"))
OUTEVERY > 0 && @eval using ADIOS2
const PX, PY = parse(Int, get(ENV, "MU_PX", "1")), parse(Int, get(ENV, "MU_PY", "1"))
const PAR = PX * PY > 1
PAR && @eval (using MPI; MPI.Init())
const MODE = length(ARGS) >= 1 && ARGS[1] == "geometry" ? "geometry" : "run"
const TS = MultiRate.TimeStepping; const F3 = MultiRate.FV3D; const K = MultiRate.FV3DKA
const CM = MultiRate.Common; const BD = MultiRate.Buildings
include(joinpath(@__DIR__, "..", "test", "cutka_projection.jl"))
out = joinpath(@__DIR__, "out"); mkpath(out)
const DATA = get(ENV, "MU_DATA", "/scratch/b/b383021/MUST/windtunnel/csv")
envf(k, d) = parse(Float64, get(ENV, k, string(d)))
const WDIR = round(Int, envf("MU_DIR", 0)); const Δx = envf("MU_DX", 1.0)
WDIR in (0, -30, -45, -60, -90) || error("MU_DIR: 0, -30, -45, -60 or -90")
const FUP, FDN, YM, H = envf("MU_FUP", 200), envf("MU_FDN", 100), envf("MU_YM", 50), envf("MU_H", 80)
const ZREF = 7.29; const HC = 2.54                                   # reference height, container height

# ------------------------------------------------------------------ data tables
function splitcsv(l)
    f = String[]; b = IOBuffer(); q = false
    for c in l
        if c == '"'
            q = !q
        elseif c == ',' && !q
            push!(f, String(take!(b)))
        else
            print(b, c)
        end
    end
    push!(f, String(take!(b)))
    return f
end
csvrows(name) = [splitcsv(l) for l in eachline(joinpath(DATA, name))]
num(s) = (v = tryparse(Float64, strip(s)); v === nothing ? NaN : v)
"""Containers of the wind direction WDIR: (code, corners [(X, Y)] in ring order, height)."""
function containers()
    rows = csvrows("COST-MUST_geometry_data__location_of_the_obstacles.csv")
    c = findfirst(==(WDIR), (0, -30, -45, -60, -90)) - 1
    o = 3 + 9c                                                      # first column (1-based) of the case
    out = Tuple{String,Vector{NTuple{2,Float64}},Float64}[]
    for r in rows[4:end]
        length(r) >= o + 7 || continue
        code = strip(r[2]); isempty(code) && continue
        P = [(num(r[o+2s]), num(r[o+2s+1])) for s in 0:3]
        all(p -> isfinite(p[1]) && isfinite(p[2]), P) || continue
        cx, cy = sum(first, P) / 4, sum(last, P) / 4
        sort!(P; by = p -> atan(p[2] - cy, p[1] - cx))               # ring order (counter-clockwise)
        push!(out, (code, P, occursin("H5", code) ? 3.51 : HC))
    end
    length(out) == 120 || @warn "MUST: $(length(out)) obstacles (expected 120)"
    return out
end
"""Wind-tunnel table: the numeric rows (X, Y, Z, the 9 values) after the header row `variable`; the UW planes are
filtered by the wind direction in the first column."""
function wttable(name; bydir = false)
    rows = csvrows(name)
    h = findfirst(r -> length(r) >= 3 && strip(r[2]) == "variable", rows)
    vars = strip.(rows[h][6:end])
    T = NTuple{12,Float64}[]
    for r in rows[h+3:end]
        length(r) >= 14 || continue
        v = num.(r[3:14]); all(isfinite, v[1:3]) || continue
        bydir && num(r[1]) != WDIR && continue
        push!(T, Tuple(v))
    end
    return vars, T
end

const OBS = containers()
xa0, xa1 = extrema(p[1] for o in OBS for p in o[2]); ya0, ya1 = extrema(p[2] for o in OBS for p in o[2])
ceilto(x, s) = s * ceil(x / s)
const X0, Y0 = xa0 - FUP, ya0 - YM                                   # wind-tunnel X, Y of the model origin
const Lx, Ly = ceilto(xa1 + FDN - X0, 16), ceilto(ya1 + YM - Y0, 16)
loc(X, Y) = (X - X0, Y - Y0)
const LIM = Symbol(get(ENV, "MU_LIM", "koren"))
# roughness elements of the wind tunnel (EWTL report, Fig. 3 and 5): plates 20 mm tall, 20 mm wide, 2 mm thick (full
# scale 1.5 × 1.5 × 0.15 m), rows and elements 200 mm (15 m) apart, staggered; the last whole row at x = -1814 mm
# (X = -136 m), then 4 incomplete rows outside the turntable (radius 1750 mm = 131 m). Fixed in the tunnel frame (the
# model turns on the turntable), so the same for all wind directions. Here blocks 1.5 m wide, 1.5 m tall and
# max(0.5, Δx) m thick (the plate thickness is not resolved), outside the frame of the open boundaries.
const ROUGH = get(ENV, "MU_ROUGH", "1") == "1"
const XLAST, DR, HR, RTT = -135.6, 15.0, 1.5, 131.25
function roughness_blocks(frame)
    B = NTuple{4,Float64}[]                                         # (Xc, Yc, depth, width)
    d = max(0.5, Δx)
    for r in 0:200
        X = XLAST + DR * (4 - r)                                    # r = 0 … 3: the incomplete rows downstream
        X - d / 2 < X0 + frame + 8 && break
        off = isodd(r) ? DR / 2 : 0.0
        for Y in (floor((Y0 - off) / DR) * DR + off):DR:(Y0 + Ly)
            (Y - 0.75 > Y0 + frame + 2 && Y + 0.75 < Y0 + Ly - frame - 2) || continue
            r < 4 && hypot(X, Y) < RTT + 3 && continue               # incomplete rows: only outside the turntable
            push!(B, (X, Y, d, HR))
        end
    end
    return B
end
const TAG = @sprintf("%d_%g%s", WDIR, Δx, ROUGH ? "_r" : "")
const RTAG = TAG * "_" * get(ENV, "MU_INFLOW", "recycle")
gridfile = joinpath(out, "must_grid_$TAG.bin")
zf = BD.stretched_levels(H; dz0 = Δx / 2, z1 = 8.0, r = 1.08, dzmax = 4.0)

if MODE == "geometry"
    polys = [BD.BuildingPolygon(n, [[(loc(p...)..., o[3]) for p in o[2]]]) for (n, o) in enumerate(OBS)]
    RB = ROUGH ? roughness_blocks(envf("MU_FRAME", 16)) : NTuple{4,Float64}[]
    for (X, Y, d, w) in RB
        x, y = loc(X, Y)
        push!(polys, BD.BuildingPolygon(length(polys) + 1, [[(x - d / 2, y - w / 2, HR), (x + d / 2, y - w / 2, HR),
                                                             (x + d / 2, y + w / 2, HR), (x - d / 2, y + w / 2, HR)]]))
    end
    ROUGH && @printf("roughness: %d blocks %.1f × %.1f × %.1f m, rows X %.1f … %.1f\n", length(RB), RB[1][3], RB[1][4], HR,
                     minimum(first, RB), maximum(first, RB))
    t = @elapsed φ = BD.building_levelset(polys; origin = (0.0, 0.0), L = (Lx, Ly), z0 = 0.0)
    t += @elapsed cg = BD.cut_geometry(φ; Δx, zf, nsub = (8, 8), δsub = Δx / 8)
    nr, vr, nf = BD.remove_small_cells!(cg; vmin = 0.1, amin = 0.1, periodic = false)
    g3 = BD.fv3d_grid(cg; limiter = LIM)
    vol = sum((1 - g3.Vf[i, j, k]) * Δx^2 * g3.dzc[k] for i in 1:g3.nx, j in 1:g3.ny, k in 1:g3.nz)
    @printf("MUST %d°: %d containers, array X %.1f … %.1f, Y %.1f … %.1f; grid %d × %d × %d (Δx %g m, dz %.2f … %.1f m), %d cut cells, small cells removed %d (%.1e), solid volume %.0f m³ (exact %.0f), %.0f s\n",
            WDIR, length(OBS), xa0, xa1, ya0, ya1, g3.nx, g3.ny, g3.nz, Δx, minimum(g3.dzc), maximum(g3.dzc), count(0 .< g3.Vf .< 1),
            nr, vr, vol, 119 * 12.2 * 2.42 * 2.54 + 6.1 * 2.44 * 3.51 + sum((b[3] * b[4] * HR for b in RB); init = 0.0), t)
    serialize(gridfile, g3)
    println("grid: ", gridfile)
    exit()
end

# ------------------------------------------------------------------ run
g3 = deserialize(gridfile)
const INFLOW = Symbol(get(ENV, "MU_INFLOW", "recycle"))
INFLOW in (:recycle, :cell) || error("MU_INFLOW: recycle or cell")
const NOISE = envf("MU_NOISE", 2.0)
const RANK = PAR ? MPI.Comm_rank(MPI.COMM_WORLD) : 0
macro root(ex); :(RANK == 0 && $(esc(ex))); end
Tspin = length(ARGS) >= 1 ? parse(Float64, ARGS[1]) : 200.0
Tavg = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : 400.0
Δt = length(ARGS) >= 3 ? parse(Float64, ARGS[3]) : 0.1
Uref = envf("MU_UREF", 8.0); z0 = envf("MU_Z0", 0.0165)
ustar = K.KARMAN * Uref / log(ZREF / z0)                            # log law through Uref at zref
ulog(z) = ustar / K.KARMAN * log((max(z, 0.0) + z0) / z0)
FRAME = envf("MU_FRAME", 16)
gas = CM.Gas(); θ0 = 288.0
F3.FV3D_PRESSURE_FORM[] = :product; F3.FV3D_MASK_JFORM[] = :partial; F3.FV3D_HEVI_BETA[] = 0.5
ρn(z) = (π = 1 - gas.g * z / (gas.R * gas.γ / (gas.γ - 1) * θ0); gas.p00 * π^(1 / (gas.γ - 1)) / (gas.R * θ0))
Θn(z) = ρn(z) * θ0
m3 = F3.Model3D(g3, gas, ρn, Θn)
ρa = F3.hydrostatic_column(m3, Θn; ρbottom = ρn(g3.zc[1]))
# deterministic block noise (8 m × 8 m × 2 m blocks) of the initial state below 20 m
hn(x, y, z, s) = (v = sin(12.9898floor(x / 8) + 78.233floor(y / 8) + 37.719floor(z / 2) + 11.3s) * 43758.5453; 2(v - floor(v)) - 1)
noisy(m3g, g, ρa) = F3.project3d(m3g, (x, y, z) -> (k = F3.level(g, z); a = z < 20 ? NOISE : 0.0;
                     (ρa[k], ρa[k] * (ulog(g.zc[k]) + a * hn(x, y, z, 1)), ρa[k] * a * hn(x, y, z, 2), 0.0, ρa[k] * θ0)))
q0file = joinpath(out, "must_q0_$(TAG)_n$(NOISE).bin")
if RANK == 0 && !(isfile(q0file) && mtime(q0file) > mtime(gridfile))
    t = @elapsed q0 = project_divfree(m3, noisy(m3, g3, ρa); tol = 1e-6, maxit = 400)
    serialize(q0file, q0); @printf("divergence-free start: %.0f s\n", t); flush(stdout)
end
PAR && MPI.Barrier(MPI.COMM_WORLD)
q0 = deserialize(q0file)
backend = ONGPU ? CUDABackend() : KernelAbstractions.CPU()
if PAR
    dec = K.mpi_decomp(PX, PY); cx, cy = K.decomp_coords(dec)
    cgrid = K.CutGrid(g3; px = PX, py = PY, cx, cy, backend, lateral = :open)
else
    cgrid = K.CutGrid(g3; backend, lateral = :open)
end
kw = (gas, sponge = (0.75H, 0.05), nudge = (; frame = FRAME, αmax = 0.05, u = ulog, v = 0.0, θ = θ0, ρ = ρa),
      jform = :partial, vertical = :implicit, prec = :columns, drag = (; z0 = envf("MU_Z0W", z0)),
      smagorinsky = envf("MU_CS", 0.1) > 0 ? F3.Smagorinsky(; cs = envf("MU_CS", 0.1)) : nothing)
m = PAR ? K.CutKA(cgrid, dec; kw...) : K.CutKA(cgrid; kw...)
Q = K.ka_state(m, g3, q0)
XR = envf("MU_XR", ROUGH ? XLAST - 2.5DR - X0 : 0.6FUP)            # rough: midway between two rows
cp = INFLOW === :cell ? K.CellPerturbation(m; Ec = 0.2, nc = 8, nrow = 3, zmax = 30.0, offset = FRAME) : nothing

# probes: the wind-tunnel points (the coarse and fine UV planes, the UW profiles and planes, the approach profile) and
# the reference points X = -144 m, zref (9 points across Y)
sets = Pair{String,Tuple}[]
for (lab, f, bd) in (("coarse", "T1_test_data__WT_flow_coarse_$(WDIR)_deg.csv", false),
                     ("fine", "T1_test_data__WT_flow_fine_$(WDIR)_deg.csv", false),
                     ("profiles", "T1_test_data__WT_flow_profiles_$(WDIR)_deg.csv", false),
                     ("uwplanes", "T1_test_data__WT_mean_flow_UW_planes.csv", true))
    isfile(joinpath(DATA, f)) || continue
    vars, T = wttable(f; bydir = bd)
    isempty(T) || push!(sets, lab => (vars, T))
end
apv, apT = wttable("COST-MUST_approach_flow__WT_mean_flow_data.csv")
apT = [r for r in apT if r[1] == -144.0]                              # part 2: the measured mean profile
yref = range(ya0 + 10, ya1 - 10; length = 9)
pts = NTuple{3,Float64}[(loc(-144.0, y)..., ZREF) for y in yref]
nref = length(pts)
append!(pts, [(loc(-144.0, r[2])..., r[3]) for r in apT])
for (_, (_, T)) in sets
    append!(pts, [(loc(r[1], r[2])..., r[3]) for r in T])
end
pr = K.Probes(m, pts)
@root @printf("MUST %d°: grid %d × %d × %d, Δx %g, Δt %.2f s, Uref %.1f m/s (u* %.3f, z0 %.4f), domain X %.0f … %.0f, Y %.0f … %.0f, frame %g m, inflow %s%s, cs %.2f, %d probes (%s), %s\n",
              WDIR, g3.nx, g3.ny, g3.nz, Δx, Δt, Uref, ustar, z0, X0, X0 + Lx, Y0, Y0 + Ly, FRAME, INFLOW,
              INFLOW === :recycle ? @sprintf(" (plane x = %.0f m, X = %.0f m)", XR, XR + X0) : "", envf("MU_CS", 0.1),
              length(pts), join(["$(l) $(length(s[2]))" for (l, s) in sets], ", "), ONGPU ? "GPU" : "CPU")
tabr = TS.ros_tableau(:Ros2AMF)
wr = K.CutRos(m, tabr.s; aprec = :mgp, jgrav = :explicit)
K.ros_energy_norm!(wr)
atol = 1e-4 * 0.5 * ρa[1] * Uref^2
nspin, navg = round(Int, Tspin / Δt), round(Int, Tavg / Δt)
every = max(1, round(Int, 0.25 / Δt))                                # sample every 0.25 s
ao = OUTEVERY > 0 ? K.ka_output_open(m, joinpath(out, "must_$RTAG.bp"); mpi = get(ENV, "MU_OUTMPI", "1") == "1") : nothing
nout = OUTEVERY > 0 ? max(1, round(Int, OUTEVERY / Δt)) : 0
ao === nothing || K.ka_output!(ao, m, Q, 0.0)
t0 = time()
for n in 1:nspin+navg
    INFLOW === :recycle && K.open_inflow!(m, m, Q, XR)
    K.ka_ros_step!(m, Q, Δt, tabr, wr; tol = 1e-3, atol, ros = :amf)
    cp === nothing || K.cell_perturb!(cp, m, Q, Δt)
    n > nspin && n % every == 0 && K.probe_sample!(pr, m, Q)
    ao !== nothing && n % nout == 0 && K.ka_output!(ao, m, Q, n * Δt)
    if n % max(1, round(Int, 20 / Δt)) == 0
        Qh = Array(Q)
        any(isnan, Qh) && error("NaN at step $n")
        Wv = Qh[K.HALO+1:end-K.HALO, K.HALO+1:end-K.HALO, 2:g3.nz, K.CW] ./ max.(Qh[K.HALO+1:end-K.HALO, K.HALO+1:end-K.HALO, 2:g3.nz, K.CR], 1e-9)
        wm, iw = findmax(abs, Wv)
        ΔM = K.open_mass(m, Q) / m.ob.M0 - 1                       # collective: on every rank
        @root @printf("t = %6.1f s: max|w| %.2f m/s at X %.0f Y %.0f z %.1f, ΔM %.1e (δu %.1e), its %.1f, %.0f s\n", n * Δt,
                      wm, (iw[1] - 0.5) * Δx + cgrid.i0 * Δx + X0, (iw[2] - 0.5) * Δx + cgrid.j0 * Δx + Y0, g3.zf[iw[3]+1],
                      ΔM, m.ob.δu, sum(wr.its) / max(1, length(wr.its)), time() - t0)
        empty!(wr.its); flush(stdout)
    end
end

# ------------------------------------------------------------------ comparison
st = K.probe_stats(pr, m)
if RANK == 0
    sr = [hypot(s.u, s.v) for s in st[1:nref] if isfinite(s.u)]
    Ur = sum(sr) / length(sr)
    @printf("\nUref (LES, X = -144 m, z = %.2f m, %d points): %.2f m/s (inflow target %.2f), %d samples\n", ZREF, length(sr), Ur, Uref, pr.n)
    # hit rate (VDI 3783-9, COST 732): |P - O| ≤ W or |P - O| / |O| ≤ D, D = 0.25, W = 0.06 (U, V in Uref)
    function hit(P, O; D = 0.25, W = 0.06)
        pr = [(p, o) for (p, o) in zip(P, O) if isfinite(p) && isfinite(o)]
        isempty(pr) && return (NaN, 0)
        return (count(abs(p - o) <= W || abs(p - o) <= D * abs(o) for (p, o) in pr) / length(pr), length(pr))
    end
    io = open(joinpath(out, "must_stats_$RTAG.txt"), "w")
    println(io, "# set X Y Z  U_wt V_wt(W_wt) Urms_wt Vrms_wt(Wrms_wt) flux_wt  U_les V_les(W_les) Urms_les Vrms_les(Wrms_les) flux_les  (in Uref, Uref²)")
    # approach flow: U, Urms, Vrms, Wrms, u'w'
    o = nref
    println("\napproach flow X = -144 m (WT | LES):   z    U/Uref        Urms          Vrms          Wrms          u'w'·10³")
    for (q, r) in enumerate(apT)
        s = st[o+q]; isfinite(s.u) || continue
        @printf("%38.2f  %5.2f %5.2f   %5.3f %5.3f   %5.3f %5.3f   %5.3f %5.3f   %5.2f %5.2f\n", r[3], r[4], hypot(s.u, s.v) / Ur,
                r[7], sqrt(max(s.uu, 0)) / Ur, r[8], sqrt(max(s.vv, 0)) / Ur, r[9], sqrt(max(s.ww, 0)) / Ur, 1e3r[11], 1e3s.uw / Ur^2)
        @printf(io, "approach %.2f %.2f %.3f  %.4f %.4f %.4f %.4f %.5f  %.4f %.4f %.4f %.4f %.5f\n", r[1], r[2], r[3], r[4], r[6], r[7], r[9], r[11],
                hypot(s.u, s.v) / Ur, s.w / Ur, sqrt(max(s.uu, 0)) / Ur, sqrt(max(s.ww, 0)) / Ur, s.uw / Ur^2)
    end
    o += length(apT)
    @printf("\n%-9s %6s %6s | %-15s %-15s %-15s %-15s\n", "set", "Z", "points", "q(U) / bias", "q(V|W) / bias", "q(Urms)", "q(Vrms|Wrms)")
    for (lab, (vars, T)) in sets
        global o
        uw = startswith(vars[2], "W")                                 # UW measurements: second component W
        for Z in sort(unique(r[3] for r in T))
            I = [q for (q, r) in enumerate(T) if r[3] == Z]
            lab == "profiles" && (I = eachindex(T); Z = NaN)
            S = [st[o+q] for q in I]
            Pu = [s.u / Ur for s in S]; Pv = [(uw ? s.w : s.v) / Ur for s in S]
            Pur = [sqrt(max(s.uu, 0)) / Ur for s in S]; Pvr = [sqrt(max(uw ? s.ww : s.vv, 0)) / Ur for s in S]
            Ou = [T[q][4] for q in I]; Ov = [T[q][5] for q in I]; Our = [T[q][6] for q in I]; Ovr = [T[q][7] for q in I]
            ok = isfinite.(Pu)
            bias(P, O) = (d = [p - o for (p, o, k) in zip(P, O, ok) if k]; isempty(d) ? NaN : sum(d) / length(d))
            (qu, n), (qv, _), (qur, _), (qvr, _) = hit(Pu, Ou), hit(Pv, Ov), hit(Pur, Our), hit(Pvr, Ovr)
            @printf("%-9s %6s %6d | %4.2f  %+6.3f   %4.2f  %+6.3f   %4.2f %+6.3f    %4.2f %+6.3f\n", lab,
                    isnan(Z) ? "all" : @sprintf("%.2f", Z), n, qu, bias(Pu, Ou), qv, bias(Pv, Ov), qur, bias(Pur, Our), qvr, bias(Pvr, Ovr))
            for (j, q) in enumerate(I)
                s = S[j]; r = T[q]
                @printf(io, "%s %.3f %.3f %.3f  %.4f %.4f %.4f %.4f %.5f  %.4f %.4f %.4f %.4f %.5f\n", lab, r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8],
                        Pu[j], Pv[j], Pur[j], Pvr[j], (uw ? s.uw : s.uv) / Ur^2)
            end
            lab == "profiles" && break
        end
        o += length(T)
    end
    close(io)
    println("statistics: ", joinpath(out, "must_stats_$RTAG.txt"))
end
ao === nothing || (@root println("ADIOS2: ", joinpath(out, "must_$RTAG.bp"), " (", ao.steps, " steps)"); flush(stdout); K.ka_output_close(ao))
PAR && MPI.Finalize()
