# Open lateral boundaries (CutGrid lateral = :open) on px × py MPI ranks against the serial run: sloping terrain with a
# building (edges at different heights), nudging frame with the boundary targets, Ros2AMF + acoustic multigrid
# (pressure form), with and without agglomeration of the coarse levels, and with recycling inflow from the plane
# x = 90 m (`open_inflow!`; for px ≥ 2 not on the west-edge tile).
#
#     julia --project=examples -e 'using MPI; run(`$(mpiexec()) -n 4 julia --project=examples test/cutka_open_mpi.jl 2 2`)'
using MPI; MPI.Init()
using MultiRate, Printf, LinearAlgebra, SparseArrays
const TS = MultiRate.TimeStepping; const F3 = MultiRate.FV3D; const K = MultiRate.FV3DKA; const CM = MultiRate.Common; const BD = MultiRate.Buildings
include(joinpath(@__DIR__, "cutka_projection.jl"))
px, py = parse(Int, ARGS[1]), parse(Int, ARGS[2])
rank = MPI.Comm_rank(MPI.COMM_WORLD)
gas = CM.Gas(); ρr, Θr, θr = CM.stratified_reference(gas; θ0 = 300.0, N = 0.01)
F3.FV3D_PRESSURE_FORM[] = :product; F3.FV3D_MASK_JFORM[] = :partial
zs(x, y) = 4.0 + 0.15 * x + 0.05 * y
b = BD.BuildingPolygon(1, [[(70.0, 40.0, 40.0), (86.0, 40.0, 40.0), (86.0, 56.0, 40.0), (70.0, 56.0, 40.0)]])
φ = BD.building_levelset([b]; origin = (0.0, 0.0), L = (128.0, 96.0), z0 = 0.0, terrain = zs)
zf = BD.stretched_levels(120.0; dz0 = 4.0, z1 = 48.0, r = 1.1)
cg = BD.cut_geometry(φ; Δx = 4.0, zf, nsub = (8, 8), δsub = 0.5)
BD.remove_small_cells!(cg; vmin = 0.1, amin = 0.1, periodic = false)
g3 = BD.fv3d_grid(cg; limiter = :koren)
m3 = F3.Model3D(g3, gas, ρr, Θr)
ρa = F3.hydrostatic_column(m3, Θr; ρbottom = ρr(g3.zc[1]))
q0 = F3.project3d(m3, (x, y, z) -> (k = F3.level(g3, z); (ρa[k], 5ρa[k], 2ρa[k], 0.0, Θr(g3.zc[k]))))
tab = TS.ros_tableau(:Ros2AMF)
nud = (; frame = 16.0, αmax = 0.05, u = 5.0, v = 2.0, θ = θr, ρ = ρa[1:g3.nz])
dec = K.mpi_decomp(px, py); cx, cy = K.decomp_coords(dec)
function run(dec, grid, aggcols; recycle = false)
    m = K.CutKA(grid, dec; gas, sponge = (90.0, 0.05), jform = :partial, nudge = nud, drag = (; z0 = 0.1))
    Q = K.ka_state(m, g3, q0)
    w = K.CutRos(m, tab.s; aprec = :mgp, jgrav = :explicit, aggcols)
    for _ in 1:4
        recycle && K.open_inflow!(m, m, Q, 90.0)
        K.ka_ros_step!(m, Q, 0.5, tab, w; tol = 1e-10, ros = :amf)
    end
    q = dec isa K.SerialDecomp ? K.global_state(m, g3, Q) : K.allreduce_sum(dec, K.global_state(m, g3, Q))
    return q, w.its[1:2:end], m
end
qs, its_s, ms = run(K.SerialDecomp(), K.CutGrid(g3; lateral = :open), 0)
rank == 0 && @printf("serial: δu %.3e m/s, ΔM/M %.1e\n", ms.ob.δu, F3.total3d(m3, qs, :ρ) / F3.total3d(m3, q0, :ρ) - 1)
for aggcols in (0, 4096)
    q, its, m = run(dec, K.CutGrid(g3; px, py, cx, cy, lateral = :open), aggcols)
    d = maximum(abs, q - qs) / maximum(abs, qs - q0)
    rank == 0 && @printf("open, %d × %d ranks, aggcols %4d: acoustic its %s (serial %s), δu %.3e, max diff to serial %.1e\n",
                         px, py, aggcols, string(its), string(its_s), m.ob.δu, d)
    d > 1e-8 && error("open boundaries on MPI ranks differ from serial")
end
qsr, _, _ = run(K.SerialDecomp(), K.CutGrid(g3; lateral = :open), 0; recycle = true)
q, _, _ = run(dec, K.CutGrid(g3; px, py, cx, cy, lateral = :open), 0; recycle = true)
d = maximum(abs, q - qsr) / maximum(abs, qsr - q0)
rank == 0 && @printf("recycling inflow (plane x = 90 m), %d × %d ranks: max diff to serial %.1e (effect of the inflow %.1e)\n",
                     px, py, d, maximum(abs, qsr - qs) / maximum(abs, qs - q0))
d > 1e-8 && error("recycling inflow on MPI ranks differs from serial")
MPI.Finalize()
