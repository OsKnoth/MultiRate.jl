# The Bolund hill experiment (Risø DTU, Bechmann et al. 2011, BLM 141, 219 and 245): neutral flow over a 12 m high
# island with a steep escarpment, recomputed with FV3DKA.CutKA (orography as cut cells, open lateral boundaries with a
# nudging frame, turbulent inflow by the cell perturbation method, log-law wall functions with z₀ of water and land,
# Smagorinsky), compared with the mast measurements of the blind comparison: speed-up ΔS = (S - S₀)/S₀ at the height
# above ground of every sonic (S₀ the upstream mast M0 at the same height) and the turbulent kinetic energy / u*₀².
#
# Data (www.bolund.vindenergi.dtu.dk/blind_comparison) in BO_DIR (default /scratch/b/b383021/Bolund):
#     bolund_orography/Bolund.grd               terrain, 0.25 m, Surfer grid (water at 0.75 m)
#     bolund_measurements/Measurements/Dir_<D>.dat   mast statistics (x, y, z, ground, u*, u/u*, v/u*, w/u*, tke/u*², …)
#
#     julia -t 16 --project=gpuenv examples/bolund.jl geometry          (writes out/bolund_grid_<D>_<Δx>.bin)
#     BUILDINGS_GPU=1 julia --project=gpuenv examples/bolund.jl [Tspin] [Tavg] [Δt]
#
# Environment: BO_DIR = 270 (wind direction: 270, 239, 255, 90), BO_DX = 2 (m), BO_LUP = 500 (fetch upstream of the hill
# centre), BO_LX = 1000, BO_LY = 400, BO_H = 150 (lid), BO_USTAR = 0.45 (inflow u*), BO_FRAME = 16, BO_EC = 0.2,
# BO_INFLOW = cell (turbulent inflow: cell perturbation of θ; celluv: of u, v with amplitude BO_AMP = 1 m/s; recycle: the
# fluctuations of the plane x = BO_XR = 250 m of the fetch; precursor: a periodic channel without the hill, BO_LP = 400 m
# long, BO_TPRE = 600 s spin-up, its mid plane), BO_NOISE = 2 (m/s, block noise of the initial state below 40 m),
# BO_OUT = 0 (ADIOS2 output of the fields every BO_OUT seconds into out/bolund_<tag>.bp, ParaView Fides reader;
# BO_OUTMPI = 0: one file per rank),
# BO_NC = 8 (perturbation cells in columns), BO_ZP = 60 (top of the perturbed layer), BO_CS = 0.1 (Smagorinsky, 0: none; 0.2 damps the resolved turbulence of the surface layer), BO_LIM = koren (limiter of the face values: koren, none, vanleer), BO_DATA (data directory),
# DD-style MPI: BO_PX, BO_PY.

using MultiRate, Printf, LinearAlgebra, SparseArrays, Serialization, KernelAbstractions
const ONGPU = get(ENV, "BUILDINGS_GPU", "0") == "1"
ONGPU && @eval using CUDA
const OUTEVERY = parse(Float64, get(ENV, "BO_OUT", "0"))           # ADIOS2 output every BO_OUT s (0: none)
OUTEVERY > 0 && @eval using ADIOS2
const PX, PY = parse(Int, get(ENV, "BO_PX", "1")), parse(Int, get(ENV, "BO_PY", "1"))
const PAR = PX * PY > 1
PAR && @eval (using MPI; MPI.Init())
const MODE = length(ARGS) >= 1 && ARGS[1] == "geometry" ? "geometry" : "run"
const TS = MultiRate.TimeStepping; const F3 = MultiRate.FV3D; const K = MultiRate.FV3DKA
const CM = MultiRate.Common; const BD = MultiRate.Buildings
include(joinpath(@__DIR__, "..", "test", "cutka_projection.jl"))
out = joinpath(@__DIR__, "out"); mkpath(out)
const DATA = get(ENV, "BO_DATA", "/scratch/b/b383021/Bolund")
envf(k, d) = parse(Float64, get(ENV, k, string(d)))
const WDIR = envf("BO_DIR", 270); const Δx = envf("BO_DX", 2.0)
const LUP, Lx, Ly, H = envf("BO_LUP", 500), envf("BO_LX", 1000), envf("BO_LY", 400), envf("BO_H", 150)
const LIM = Symbol(get(ENV, "BO_LIM", "koren"))
const TAG = @sprintf("%d_%g%s", WDIR, Δx, LIM === :koren ? "" : "_$LIM")
const RTAG = TAG * "_" * get(ENV, "BO_INFLOW", "cell")
gridfile = joinpath(out, "bolund_grid_$TAG.bin")
# rotated frame: x along the flow (wind from WDIR), Bolund point p = (x - LUP) e + (y - Ly/2) n
const E = (-sind(WDIR), -cosd(WDIR)); const NRM = (-E[2], E[1])
bolund_xy(x, y) = ((x - LUP) * E[1] + (y - Ly / 2) * NRM[1], (x - LUP) * E[2] + (y - Ly / 2) * NRM[2])
local_xy(xb, yb) = (xb * E[1] + yb * E[2] + LUP, xb * NRM[1] + yb * NRM[2] + Ly / 2)
const ZW = 0.75                                     # water level of the orography = z = 0 of the model
zf = BD.stretched_levels(H; dz0 = Δx / 2, z1 = 30.0, r = 1.08)

if MODE == "geometry"
    T = BD.read_terrain(joinpath(DATA, "bolund_orography", "Bolund.grd"))
    zs(x, y) = max(T(bolund_xy(x, y)...) - ZW, 0.0)                 # outside the grid: the edge values (water)
    t = @elapsed φ = BD.building_levelset(BD.BuildingPolygon[]; origin = (0.0, 0.0), L = (Lx, Ly), z0 = 0.0, terrain = zs)
    t += @elapsed cg = BD.cut_geometry(φ; Δx, zf, nsub = (8, 8), δsub = Δx / 8)
    nr, vr, nf = BD.remove_small_cells!(cg; vmin = 0.1, amin = 0.1, periodic = false)
    g3 = BD.fv3d_grid(cg; limiter = LIM)
    @printf("Bolund %g°: %d × %d × %d (Δx %g m, dz %.2f … %.1f m), hill top %.1f m, %d cut cells, small cells removed %d (%.1e), %.0f s\n",
            WDIR, g3.nx, g3.ny, g3.nz, Δx, minimum(g3.dzc), maximum(g3.dzc), maximum(zs(x, y) for x in 0:1:Lx, y in 0:1:Ly),
            count(0 .< g3.Vf .< 1), nr, vr, t)
    # precursor: the same width and levels, flat water, periodic
    LP = envf("BO_LP", 400)
    φp = BD.building_levelset(BD.BuildingPolygon[]; origin = (0.0, 0.0), L = (LP, Ly), z0 = 0.0, terrain = (x, y) -> 0.0)
    cgp = BD.cut_geometry(φp; Δx, zf, nsub = (4, 4), δsub = Δx / 4)
    g3p = BD.fv3d_grid(cgp; limiter = LIM)
    serialize(gridfile, (g3, BD.sample_terrain(φ, 0.5), g3p))
    println("grid: ", gridfile)
    exit()
end

# ------------------------------------------------------------------ run
g3, ZS, g3p = deserialize(gridfile)
const INFLOW = Symbol(get(ENV, "BO_INFLOW", "cell"))
INFLOW in (:cell, :celluv, :recycle, :precursor) || error("BO_INFLOW: cell, celluv, recycle or precursor")
const NOISE = envf("BO_NOISE", 2.0)
# deterministic block noise (16 m blocks) of the initial state below 40 m
hn(x, y, z, s) = (v = sin(12.9898floor(x / 16) + 78.233floor(y / 16) + 37.719floor(z / 4) + 11.3s) * 43758.5453; 2(v - floor(v)) - 1)
noisy(m3g, g, ρa) = F3.project3d(m3g, (x, y, z) -> (k = F3.level(g, z); a = z < 40 ? NOISE : 0.0;
                     (ρa[k], ρa[k] * (ulog(g.zc[k]) + a * hn(x, y, z, 1)), ρa[k] * a * hn(x, y, z, 2), 0.0, ρa[k] * θ0)))
const RANK = PAR ? MPI.Comm_rank(MPI.COMM_WORLD) : 0
macro root(ex); :(RANK == 0 && $(esc(ex))); end
Tspin = length(ARGS) >= 1 ? parse(Float64, ARGS[1]) : 300.0
Tavg = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : 600.0
Δt = length(ARGS) >= 3 ? parse(Float64, ARGS[3]) : 0.15
ustar = envf("BO_USTAR", 0.45); z0w, z0l = 3e-4, 0.015
FRAME = envf("BO_FRAME", 16); Ec = envf("BO_EC", 0.2); nc = round(Int, envf("BO_NC", 8)); zp = envf("BO_ZP", 60)
gas = CM.Gas(); θ0 = 288.0
ulog(z) = ustar / K.KARMAN * log((max(z, 0.0) + z0w) / z0w)
F3.FV3D_PRESSURE_FORM[] = :product; F3.FV3D_MASK_JFORM[] = :partial; F3.FV3D_HEVI_BETA[] = 0.5
ρn(z) = (π = 1 - gas.g * z / (gas.R * gas.γ / (gas.γ - 1) * θ0); gas.p00 * π^(1 / (gas.γ - 1)) / (gas.R * θ0))   # neutral, θ = θ0
Θn(z) = ρn(z) * θ0
m3 = F3.Model3D(g3, gas, ρn, Θn)
ρa = F3.hydrostatic_column(m3, Θn; ρbottom = ρn(g3.zc[1]))
q0file = joinpath(out, "bolund_q0_$(TAG)_n$(NOISE).bin")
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
z0fun(x, y) = ZS(x, y) > 0.05 ? z0l : z0w                           # land where the island rises above the water
kw = (gas, sponge = (0.75H, 0.05), nudge = (; frame = FRAME, αmax = 0.05, u = ulog, v = 0.0, θ = θ0, ρ = ρa),
      jform = :partial, vertical = :implicit, prec = :columns, drag = (; z0 = z0fun), smagorinsky = envf("BO_CS", 0.1) > 0 ? F3.Smagorinsky(; cs = envf("BO_CS", 0.1)) : nothing)
m = PAR ? K.CutKA(cgrid, dec; kw...) : K.CutKA(cgrid; kw...)
Q = K.ka_state(m, g3, q0)
cp = INFLOW in (:cell, :celluv) ? K.CellPerturbation(m; Ec, nc, nrow = 3, zmax = zp, offset = FRAME,
                                                     var = INFLOW === :celluv ? :uv : :θ, amp = envf("BO_AMP", 1.0)) : nothing
XR = envf("BO_XR", 250.0)
# precursor: periodic channel, flat water, mean flow held by a weak relaxation towards the log profile (1/500 s)
if INFLOW === :precursor
    PAR && error("precursor: serial only")
    m3p = F3.Model3D(g3p, gas, ρn, Θn)
    qp0 = project_divfree(m3p, noisy(m3p, g3p, ρa); tol = 1e-6, maxit = 400)
    mp = K.CutKA(K.CutGrid(g3p; backend); gas, sponge = (0.75H, 0.05), jform = :partial, vertical = :implicit, prec = :columns,
                 drag = (; z0 = z0w), smagorinsky = kw.smagorinsky,
                 nudge = (; x0 = 0.0, x1 = g3p.nx * Δx, αmax = 0.002, u = ulog, v = 0.0, θ = θ0))
    Qp = K.ka_state(mp, g3p, qp0)
    wp = K.CutRos(mp, TS.ros_tableau(:Ros2AMF).s; aprec = :mgp, jgrav = :explicit)
    Tpre = envf("BO_TPRE", 600.0); t1 = time()
    for n in 1:round(Int, Tpre / Δt)
        K.ka_ros_step!(mp, Qp, Δt, TS.ros_tableau(:Ros2AMF), wp; tol = 1e-3)
    end
    A = Array(Qp); kk = F3.level(g3p, 5.0)
    uu = A[K.HALO+1:end-K.HALO, K.HALO+1:end-K.HALO, kk, K.CU] ./ A[K.HALO+1:end-K.HALO, K.HALO+1:end-K.HALO, kk, K.CR]
    @root @printf("precursor %d × %d × %d spun up %.0f s (%.0f s): u(5 m) %.2f, σu %.2f m/s\n", g3p.nx, g3p.ny, g3p.nz, Tpre,
                  time() - t1, sum(uu) / length(uu), sqrt(sum(abs2, uu .- sum(uu) / length(uu)) / length(uu)))
end
# probes: the sonics (S) and cups (C) of the masts
rows = [split(l) for l in eachline(joinpath(DATA, "bolund_measurements", "Measurements", "Dir_$(Int(WDIR)).dat"))][2:end]
meas = [(id = r[1], xb = parse(Float64, r[4]), yb = parse(Float64, r[5]), z = parse(Float64, r[6]), gl = parse(Float64, r[7]),
         us = parse(Float64, r[8]), S = parse(Float64, r[9]), tke = parse(Float64, r[13])) for r in rows]
pts = [(local_xy(p.xb, p.yb)..., p.z - ZW) for p in meas]
# reference of the LES: a virtual mast on the centre line at x_b = -180 m (flat water, as M0) at the heights of M0
m0 = [p for p in meas if startswith(p.id, "M0")]
append!(pts, [(local_xy(-180.0, 0.0)..., p.z - ZW) for p in m0])
# line along the flow beside the hill (y + 60 m) at 5 m and 20 m: development of the inflow turbulence
line = [(x, Ly / 2 + 60, z) for z in (5.0, 20.0) for x in 20.0:40.0:Lx-20]
append!(pts, line)
pr = K.Probes(m, pts)
@root @printf("Bolund %g°: grid %d × %d × %d, Δx %g, Δt %.2f s, inflow u* %.2f (u(5 m) %.1f m/s), frame %g m, inflow %s%s, noise %.1f m/s, cs %.2f, %d probes, %s\n",
              WDIR, g3.nx, g3.ny, g3.nz, Δx, Δt, ustar, ulog(5.0), FRAME, INFLOW,
              cp === nothing ? (INFLOW === :recycle ? @sprintf(" (plane x = %.0f m)", XR) : "") :
              @sprintf(" (Ec %.2f, θ' %.2f K, amp %.1f m/s, t_p %.1f s)", Ec, cp.θp, cp.amp, cp.tp),
              NOISE, envf("BO_CS", 0.1), length(pts), ONGPU ? "GPU" : "CPU")
tabr = TS.ros_tableau(:Ros2AMF)
wr = K.CutRos(m, tabr.s; aprec = :mgp, jgrav = :explicit)
K.ros_energy_norm!(wr)
atol = 1e-4 * 0.5 * ρa[1] * ulog(10.0)^2
nspin, navg = round(Int, Tspin / Δt), round(Int, Tavg / Δt)
every = max(1, round(Int, 0.5 / Δt))                                 # sample every 0.5 s
ao = OUTEVERY > 0 ? K.ka_output_open(m, joinpath(out, "bolund_$RTAG.bp"); mpi = get(ENV, "BO_OUTMPI", "1") == "1") : nothing
nout = OUTEVERY > 0 ? max(1, round(Int, OUTEVERY / Δt)) : 0
ao === nothing || K.ka_output!(ao, m, Q, 0.0)
t0 = time()
for n in 1:nspin+navg
    INFLOW === :recycle && K.open_inflow!(m, m, Q, XR)
    if INFLOW === :precursor
        K.ka_ros_step!(mp, Qp, Δt, tabr, wp; tol = 1e-3)
        K.open_inflow!(m, mp, Qp, g3p.nx * Δx / 2)
    end
    K.ka_ros_step!(m, Q, Δt, tabr, wr; tol = 1e-3, atol, ros = :amf)
    cp === nothing || K.cell_perturb!(cp, m, Q, Δt)
    n > nspin && n % every == 0 && K.probe_sample!(pr, m, Q)
    ao !== nothing && n % nout == 0 && K.ka_output!(ao, m, Q, n * Δt)
    if n % max(1, round(Int, 50 / Δt)) == 0
        Qh = Array(Q)
        any(isnan, Qh) && error("NaN at step $n")
        Wv = Qh[K.HALO+1:end-K.HALO, K.HALO+1:end-K.HALO, 2:g3.nz, K.CW] ./ max.(Qh[K.HALO+1:end-K.HALO, K.HALO+1:end-K.HALO, 2:g3.nz, K.CR], 1e-9)
        wm, iw = findmax(abs, Wv)
        ΔM = K.open_mass(m, Q) / m.ob.M0 - 1                       # collective: on every rank
        @root @printf("t = %6.1f s: max|w| %.2f m/s at x %.0f y %.0f z %.0f (local), ΔM %.1e (δu %.1e), its %.1f, %.0f s\n", n * Δt,
                      wm, (iw[1] - 0.5) * Δx + cgrid.i0 * Δx, (iw[2] - 0.5) * Δx + cgrid.j0 * Δx, g3.zf[iw[3]+1],
                      ΔM, m.ob.δu, sum(wr.its) / max(1, length(wr.its)), time() - t0)
        empty!(wr.its); flush(stdout)
    end
end
# ------------------------------------------------------------------ comparison
st = K.probe_stats(pr, m)
if RANK == 0
    sp(s) = hypot(s.u, s.v)
    agl(p) = p.z - p.gl
    nm = length(meas)
    hm0 = [agl(p) for p in m0]; im0 = [q for (q, p) in enumerate(meas) if startswith(p.id, "M0")]
    # nearest M0 height: measured reference meas[im0[r]], LES reference the virtual mast st[nm + r]
    ref(q) = argmin(abs.(hm0 .- agl(meas[q])))
    @printf("\n%-8s %7s %7s | %8s %8s | %8s %8s\n", "point", "z_agl", "x", "ΔS meas", "ΔS LES", "k/u*² m", "k/u*² LES")
    open(joinpath(out, "bolund_stats_$RTAG.txt"), "w") do io
        println(io, "# id x_b y_b z_agl S_meas/u* S_les/u*0 dS_meas dS_les tke_meas/u*^2 tke_les/u*0^2")
        us0 = meas[1].us
        for (q, p) in enumerate(meas)
            s = st[q]; isfinite(sp(s)) || continue
            q > nm && continue
            r = ref(q)
            Sm0 = meas[im0[r]].S; Sl0 = sp(st[nm + r]); isfinite(Sl0) || continue
            dSm = (p.S - Sm0) / Sm0; dSl = (sp(s) - Sl0) / Sl0
            kl = 0.5 * (s.uu + s.vv + s.ww) / us0^2
            println(io, join((p.id, p.xb, p.yb, round(agl(p); digits = 2), p.S, sp(s) / us0, dSm, dSl, p.tke, kl), " "))
            endswith(p.id, "S") && @printf("%-8s %7.1f %7.1f | %+8.2f %+8.2f | %8.1f %8.1f\n", p.id, agl(p), p.xb, dSm, dSl, p.tke, kl)
        end
    end
    println("statistics: ", joinpath(out, "bolund_stats_$RTAG.txt"), " (", pr.n, " samples)")
    println("\ninflow development (y = Ly/2 + 60 m):")
    for (q, p) in enumerate(line)
        s = st[length(st) - length(line) + q]
        @printf("x %6.0f z %4.0f: u %6.2f  σu %5.2f σv %5.2f σw %5.2f\n", p[1], p[3], s.u, sqrt(max(s.uu, 0)), sqrt(max(s.vv, 0)), sqrt(max(s.ww, 0)))
    end
end
ao === nothing || (@root println("ADIOS2: ", joinpath(out, "bolund_$RTAG.bp"), " (", ao.steps, " steps)"); flush(stdout); K.ka_output_close(ao))
PAR && MPI.Finalize()
