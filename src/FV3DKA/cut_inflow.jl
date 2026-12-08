# Turbulent inflow and point statistics for CutKA with open lateral boundaries.
#
# Cell perturbation method (Muñoz-Esparza et al. 2014, BLM 153, 409; 2015, Phys. Fluids 27, 035102; with ASAM and open
# boundaries: Jähn et al. 2016, ACP 16, 651): random potential-temperature perturbations, uniform in [-θ̃, θ̃], constant
# in horizontal blocks of nc × nc columns and one level, in `nrow` rows of blocks along the inflow edges up to the
# height zmax, renewed every t_p. Amplitude from the perturbation Eckert number Ec = U²/(c_p θ̃) (0.2 for neutral
# boundary layers), t_p from Γ = t_p U / (nc Δx) = 1 with U the mean target speed of the perturbed layer. The random
# numbers of an event are drawn for the whole domain from the seed and the event number, so every MPI rank sees the same
# field.

"""SplitMix64: the n-th uniform number in [0, 1) of the stream `seed` (no state; the same on every rank)."""
@inline function _urand(seed::UInt64, n::UInt64)
    z = seed + n * 0x9e3779b97f4a7c15
    z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
    z = z ⊻ (z >> 31)
    return (z >> 11) * 2.0^-53
end

"""
    CellPerturbation(m::CutKA; Ec = 0.2, nc = 8, nrow = 3, zmax, offset = 0.0, Γ = 1.0, sides = :auto, seed = 1,
                     var = :θ, amp = 1.0)

Cell perturbation of the inflow edges of the open model m (targets of `m.nudge`). `nc`: block size in columns,
`nrow`: rows of blocks normal to the edge, `zmax`: top of the perturbed layer, `offset`: distance of the first row
from the edge (e.g. outside a nudging frame), `sides`: `:auto` (the edges with inflow of the target wind at zmax/2)
or a tuple of `:west`, `:east`, `:south`, `:north`. `var = :uv`: perturbations of u and v (independent, amplitude
`amp` m/s) instead of θ. Apply with `cell_perturb!(cp, m, Q, Δt)` after every step.
"""
mutable struct CellPerturbation{A}
    Ec::Float64; nc::Int; nrow::Int; kmax::Int; offset::Float64; Γ::Float64
    sides::NTuple{4,Bool}
    seed::Int; event::Int
    t::Float64; tp::Float64; θp::Float64
    P::A                                           # θ' (or u') of the tile (nxl, nyl, kmax) on the device
    Ph::Array{Float64,3}
    var::Symbol                                    # :θ (Muñoz-Esparza) or :uv (horizontal velocity perturbations)
    amp::Float64                                   # :uv: amplitude [m/s]
    P2::A; P2h::Array{Float64,3}                   # :uv: v'
end
function CellPerturbation(m::CutKA; Ec::Real = 0.2, nc::Int = 8, nrow::Int = 3, zmax::Real, offset::Real = 0.0,
                          Γ::Real = 1.0, sides = :auto, seed::Int = 1, var::Symbol = :θ, amp::Real = 1.0)
    var in (:θ, :uv) || error("CellPerturbation: var = :θ or :uv")
    m.nudge === nothing && error("CellPerturbation: needs the targets of a nudging frame")
    g = m.grid
    kmax = max(1, FV3D.level(g.g3, Float64(zmax)))
    be = KA.get_backend(m)
    cp = CellPerturbation(Float64(Ec), nc, nrow, kmax, Float64(offset), Float64(Γ), (false, false, false, false), seed, 0,
                          Inf, 0.0, 0.0, KA.zeros(be, Float64, g.nxl, g.nyl, kmax), zeros(g.nxl, g.nyl, kmax),
                          var, Float64(amp), KA.zeros(be, Float64, g.nxl, g.nyl, kmax), zeros(g.nxl, g.nyl, kmax))
    _cp_scales!(cp, m, sides)
    return cp
end
"""Amplitude, period and inflow sides from the current targets (after `ka_set_nudging!`)."""
function _cp_scales!(cp::CellPerturbation, m::CutKA, sides = :auto)
    g = m.grid
    u, v = Array(m.nudge.u), Array(m.nudge.v)
    U = sum(hypot(u[k], v[k]) for k in 1:cp.kmax) / cp.kmax
    kh = max(1, cp.kmax ÷ 2)
    cp.sides = sides === :auto ? (u[kh] > 0, u[kh] < 0, v[kh] > 0, v[kh] < 0) :
               (:west in sides, :east in sides, :south in sides, :north in sides)
    cp.θp = U^2 / (m.gas.R * m.gas.γ / (m.gas.γ - 1) * cp.Ec)
    cp.tp = cp.Γ * cp.nc * g.dx / max(U, 0.1)
    return cp
end

"""Θ += ρ θ' of a new random field every t_p (call after every step with the step Δt)."""
function cell_perturb!(cp::CellPerturbation, m::CutKA, Q, Δt)
    cp.t += Δt
    cp.t < cp.tp && return Q
    cp.t = 0.0; cp.event += 1
    g = m.grid
    nbx, nby = cld(g.nx, cp.nc), cld(g.ny, cp.nc)
    sd = UInt64(cp.seed) * 0x2545f4914f6cdd1d + UInt64(cp.event)
    nb = nbx * nby * cp.kmax
    R = reshape([2 * _urand(sd, UInt64(b)) - 1 for b in 1:nb], nbx, nby, cp.kmax)
    R2 = reshape([2 * _urand(sd, UInt64(nb + b)) - 1 for b in 1:nb], nbx, nby, cp.kmax)
    a = cp.var === :θ ? cp.θp : cp.amp
    o = round(Int, cp.offset / g.dx); w = cp.nrow * cp.nc
    ow, oe, os, on = cp.sides
    fill!(cp.Ph, 0.0); fill!(cp.P2h, 0.0)
    for j in 1:g.nyl, i in 1:g.nxl
        gi, gj = g.i0 + i, g.j0 + j
        ins = (ow && o < gi <= o + w) || (oe && g.nx - o - w < gi <= g.nx - o) ||
              (os && o < gj <= o + w) || (on && g.ny - o - w < gj <= g.ny - o)
        ins || continue
        bi, bj = (gi - 1) ÷ cp.nc + 1, (gj - 1) ÷ cp.nc + 1
        for k in 1:cp.kmax
            cp.Ph[i, j, k] = a * R[bi, bj, k]; cp.P2h[i, j, k] = a * R2[bi, bj, k]
        end
    end
    copyto!(cp.P, cp.Ph)
    if cp.var === :θ
        _launch!(m, _kc_cperturb!, (g.nxl, g.nyl, cp.kmax), Q, cp.P, _geo(g))
    else
        copyto!(cp.P2, cp.P2h)
        _launch!(m, _kc_cperturb_uv!, (g.nxl, g.nyl, cp.kmax), Q, cp.P, cp.P2, _geo(g))
    end
    return Q
end
@kernel function _kc_cperturb!(Q, @Const(P), G)
    i, j, k = @index(Global, NTuple)
    I, J = i + HALO, j + HALO
    @inbounds G.Vf[I, J, k] > 0 && (Q[I, J, k, CT] += Q[I, J, k, CR] * P[i, j, k])
end
@kernel function _kc_cperturb_uv!(Q, @Const(P), @Const(P2), G)
    i, j, k = @index(Global, NTuple)
    I, J = i + HALO, j + HALO
    @inbounds begin
        G.Ax[I, J, k] > 0 && (Q[I, J, k, CU] += 0.5 * (Q[I-1, J, k, CR] + Q[I, J, k, CR]) * P[i, j, k])
        G.Ay[I, J, k] > 0 && (Q[I, J, k, CV] += 0.5 * (Q[I, J-1, k, CR] + Q[I, J, k, CR]) * P2[i, j, k])
    end
end

# ------------------------------------------------------------------ inflow from a plane (recycling, precursor)

"""Cell values u (left face), v, w, θ of the plane I of the state Q (tile indices, nyh × (nz+1)) of grid G."""
@kernel function _kc_plane!(F, @Const(Q), G, I, nz)
    J, k = @index(Global, NTuple)
    @inbounds if k <= nz && G.Vf[I, J, k] > 0 && G.Vf[I-1, J, k] > 0
        ρ = Q[I, J, k, CR]
        F[J, k, 1] = Q[I, J, k, CU] / (0.5 * (Q[I-1, J, k, CR] + ρ))
        F[J, k, 2] = Q[I, J, k, CV] / ρ
        F[J, k, 3] = k >= 2 ? Q[I, J, k, CW] / (0.5 * (Q[I, J, k-1, CR] + ρ)) : 0.0
        F[J, k, 4] = Q[I, J, k, CT] / ρ
        F[J, k, 5] = 1.0
    else
        for s in 1:5; F[J, k, s] = 0.0; end
    end
end
"""
    open_inflow!(m, src, Q, xsrc; γ = 1.0)

Turbulent inflow of the open model m at its west edge: the fluctuations (minus the mean over y of every level) of u, v,
w, θ in the plane x = xsrc of the state Q of the model `src` (the same tile in y and the same levels: `src = m` for
recycling from a plane of the domain, or a periodic precursor), times γ, added to the targets in the halo and on the
boundary faces until the next call. Any number of tiles in x: the tile containing the plane extracts it, the other
tiles of its row contribute zeros, and a sum over the row (`allreduce_row_sum`) gives the plane on every tile of the
row, in particular on the west-edge tile; the y-means are sums over all ranks (only the plane tiles contribute).
"""
function open_inflow!(m::CutKA, src::CutKA, Q, xsrc::Real; γ::Real = 1.0)
    g, gs = m.grid, src.grid
    (g.nyh == gs.nyh && g.nz == gs.nz && g.j0 == gs.j0) || error("open_inflow!: source with other y tile or levels")
    ig = floor(Int, xsrc / gs.dx) + 1                          # global column of the plane
    1 <= ig <= gs.nx || error("open_inflow!: plane x = $xsrc outside the source domain")
    i = ig - gs.i0
    own = 1 <= i <= gs.nxl
    J = HALO+1:HALO+g.nyl
    Fp = zeros(g.nyh, g.nz, 5)                                 # the plane with its halo rows (zero off the plane tile)
    if own
        be = KA.get_backend(src)
        F = KA.zeros(be, Float64, g.nyh, g.nz + 1, 5)
        _launch!(src, _kc_plane!, (g.nyh, g.nz + 1), F, Q, _geo(gs), i + HALO, g.nz)
        Fp .= Array(F)[:, 1:g.nz, :]
    end
    Fp = allreduce_row_sum(m.dec, Fp)                          # the plane on every tile of the row
    S = zeros(g.nz, 5)
    if own                                                     # F = 0 in solid cells: sums over the fluid cells
        for s in 1:5, k in 1:g.nz
            S[k, s] = sum(@view Fp[J, k, s])
        end
    end
    S = allreduce_sum(m.dec, S)                                # y-means over the plane tiles of all rows
    fl = zeros(g.nyh, g.nz + 1, 4)
    for k in 1:g.nz, Jj in 1:g.nyh
        Fp[Jj, k, 5] > 0 && S[k, 5] > 0 || continue
        for s in 1:4
            fl[Jj, k, s] = γ * (Fp[Jj, k, s] - S[k, s] / S[k, 5])
        end
    end
    copyto!(m.ob.fl, fl); m.ob.usefl = true
    return m
end

# ------------------------------------------------------------------ point statistics

"""
    Probes(m::CutKA, pts)

Time statistics at the points pts (vector of (x, y, z), local coordinates) of the tile: the cell containing the point
(cell-centred velocities: means of the two faces), sums of u, v, w, θ and of the products uu, vv, ww, uv, uw, vw per
`probe_sample!(p, m, Q)`; `probe_stats(p, m)` the means and covariances on every rank (allreduce). Points in solid
cells or outside the tile are skipped (NaN).
"""
mutable struct Probes{A,B}
    idx::B                                         # (3, np) tile cell indices (I, J, k), 0: not on this tile
    vals::A                                        # (np, 4) sampled u, v, w, θ (device)
    S::Matrix{Float64}                             # (np, 10) sums
    n::Int
    pts::Vector{NTuple{3,Float64}}
end
function Probes(m::CutKA, pts)
    g = m.grid; g3 = g.g3; be = KA.get_backend(m)
    np = length(pts)
    idx = zeros(Int, 3, np)
    for (q, (x, y, z)) in enumerate(pts)
        i, j = floor(Int, x / g.dx) + 1, floor(Int, y / g.dy) + 1
        (g.i0 < i <= g.i0 + g.nxl && g.j0 < j <= g.j0 + g.nyl && 0 <= z < g.H) || continue
        k = FV3D.level(g3, z)
        g3.Vf[i, j, k] > 0 || continue
        idx[:, q] .= (i - g.i0 + HALO, j - g.j0 + HALO, k)
    end
    di = KA.allocate(be, Int, 3, np); copyto!(di, idx)
    return Probes(di, KA.zeros(be, Float64, np, 4), zeros(np, 10), 0, [Tuple(Float64.(p)) for p in pts])
end
@kernel function _kc_probe!(vals, @Const(idx), @Const(Q), nz)
    q = @index(Global)
    @inbounds begin
        I, J, k = idx[1, q], idx[2, q], idx[3, q]
        if I > 0
            ρ = Q[I, J, k, CR]
            vals[q, 1] = 0.5 * (Q[I, J, k, CU] / (0.5 * (Q[I-1, J, k, CR] + ρ)) + Q[I+1, J, k, CU] / (0.5 * (ρ + Q[I+1, J, k, CR])))
            vals[q, 2] = 0.5 * (Q[I, J, k, CV] / (0.5 * (Q[I, J-1, k, CR] + ρ)) + Q[I, J+1, k, CV] / (0.5 * (ρ + Q[I, J+1, k, CR])))
            wb = k > 1 ? Q[I, J, k, CW] / (0.5 * (Q[I, J, k-1, CR] + ρ)) : 0.0
            wt = k < nz ? Q[I, J, k+1, CW] / (0.5 * (ρ + Q[I, J, k+1, CR])) : 0.0
            vals[q, 3] = 0.5 * (wb + wt)
            vals[q, 4] = Q[I, J, k, CT] / ρ
        else
            for s in 1:4; vals[q, s] = 0.0; end
        end
    end
end
"""Add the current values of Q to the sums (exchanges the halo of Q; collective with MPI)."""
function probe_sample!(p::Probes, m::CutKA, Q)
    np = size(p.S, 1)
    np == 0 && return p
    exchange!(m.dec, Q, m.grid)
    _launch!(m, _kc_probe!, (np,), p.vals, p.idx, Q, m.grid.nz)
    V = Array(p.vals)
    for q in 1:np
        u, v, w, θ = V[q, 1], V[q, 2], V[q, 3], V[q, 4]
        p.S[q, 1] += u; p.S[q, 2] += v; p.S[q, 3] += w; p.S[q, 4] += θ
        p.S[q, 5] += u * u; p.S[q, 6] += v * v; p.S[q, 7] += w * w
        p.S[q, 8] += u * v; p.S[q, 9] += u * w; p.S[q, 10] += v * w
    end
    p.n += 1
    return p
end
"""Means (u, v, w, θ) and covariances (uu, vv, ww, uv, uw, vw) of the samples; NaN for points of no rank."""
function probe_stats(p::Probes, m::CutKA)
    owner = Float64.(Array(p.idx)[1, :] .> 0)
    S = allreduce_sum(m.dec, p.S); own = allreduce_sum(m.dec, owner)
    n = max(p.n, 1)
    M = S ./ n
    out = [(u = M[q, 1], v = M[q, 2], w = M[q, 3], θ = M[q, 4],
            uu = M[q, 5] - M[q, 1]^2, vv = M[q, 6] - M[q, 2]^2, ww = M[q, 7] - M[q, 3]^2,
            uv = M[q, 8] - M[q, 1] * M[q, 2], uw = M[q, 9] - M[q, 1] * M[q, 3], vw = M[q, 10] - M[q, 2] * M[q, 3])
           for q in axes(S, 1)]
    return [own[q] > 0 ? out[q] : map(_ -> NaN, out[q]) for q in eachindex(out)]
end
"""Restart the statistics (e.g. after the spin-up)."""
probe_reset!(p::Probes) = (fill!(p.S, 0.0); p.n = 0; p)

# ------------------------------------------------------------------ output fields on the device (ADIOS2, extension)

"""Names of the output fields of `ka_outfields!` (cell centres, Float32, NaN in solid cells)."""
const OUTFIELDS = ("u", "v", "w", "speed", "theta", "rho", "Vf")

"""Cell-centred output fields of the tile points 1 … nxo × 1 … nyo (the interior and, towards the next tile, one halo
column/row: no gap between the blocks of point data): u, v, w (open-area weighted face means), speed, θ, ρ, Vf."""
@kernel function _kc_outfields!(O, @Const(Q), G, nz)
    i, j, k = @index(Global, NTuple)
    I, J = i + HALO, j + HALO
    @inbounds begin
        nan = NaN32
        if G.Vf[I, J, k] > 0
            ρ = Q[I, J, k, CR]
            a1, a2 = G.Ax[I, J, k], (I < size(Q, 1) ? G.Ax[I+1, J, k] : 0.0)       # halo column: its left face only
            u1 = a1 > 0 ? Q[I, J, k, CU] / (0.5 * (Q[I-1, J, k, CR] + ρ)) : 0.0
            u2 = a2 > 0 ? Q[I+1, J, k, CU] / (0.5 * (ρ + Q[I+1, J, k, CR])) : 0.0
            b1, b2 = G.Ay[I, J, k], (J < size(Q, 2) ? G.Ay[I, J+1, k] : 0.0)
            v1 = b1 > 0 ? Q[I, J, k, CV] / (0.5 * (Q[I, J-1, k, CR] + ρ)) : 0.0
            v2 = b2 > 0 ? Q[I, J+1, k, CV] / (0.5 * (ρ + Q[I, J+1, k, CR])) : 0.0
            u = a1 + a2 > 0 ? (a1 * u1 + a2 * u2) / (a1 + a2) : 0.0
            v = b1 + b2 > 0 ? (b1 * v1 + b2 * v2) / (b1 + b2) : 0.0
            wb = k > 1 ? Q[I, J, k, CW] / (0.5 * (Q[I, J, k-1, CR] + ρ)) : 0.0
            wt = k < nz ? Q[I, J, k+1, CW] / (0.5 * (ρ + Q[I, J, k+1, CR])) : 0.0
            w = 0.5 * (wb + wt)
            O[i, j, k, 1] = u; O[i, j, k, 2] = v; O[i, j, k, 3] = w
            O[i, j, k, 4] = sqrt(u * u + v * v + w * w)
            O[i, j, k, 5] = Q[I, J, k, CT] / ρ; O[i, j, k, 6] = ρ
        else
            for s in 1:6; O[i, j, k, s] = nan; end
        end
        O[i, j, k, 7] = G.Vf[I, J, k]
    end
end
"""
    ka_outfields!(O, m, Q) -> O

The output fields (`OUTFIELDS`) of the state Q on the device, array O of size (nxo, nyo, nz, 7) in Float32 with nxo =
nxl + 1 except on the last tile in x (likewise y); exchanges the halo of Q.
"""
function ka_outfields!(O, m::CutKA, Q)
    exchange!(m.dec, Q, m.grid)
    _launch!(m, _kc_outfields!, size(O)[1:3], O, Q, _geo(m.grid), m.grid.nz)
    return O
end
"""Points of the output block of the tile: (nxo, nyo) and the global offset (i0, j0)."""
_outblock(g::CutGrid) = (g.nxl + (g.i0 + g.nxl < g.nx), g.nyl + (g.j0 + g.nyl < g.ny), g.i0, g.j0)

"""
    o = ka_output_open(m, file; every = 1, mpi = true)
    ka_output!(o, m, Q, t)
    ka_output_close(o)

Output of the cell-centred fields (`OUTFIELDS`: u, v, w, speed, θ, ρ, Vf; Float32) into one ADIOS2 file (BP5) for the
whole run, one step per call, one block per rank, the Fides data model `rectilinear` (cell centres as points,
coordinates x, y, z per block, the time variable `time`): ParaView reads `file` with the Fides reader (or open the .bp
directory), every block a partition. The fields are computed on the device; only they are copied to the host. Needs
`using ADIOS2` (extension MultiRateADIOS2Ext); with MPI ranks the decomposition's communicator, or with `mpi = false`
one serial file per rank (`file_cx_cy.bp`, if the ADIOS2 library and MPI do not fit together).
"""
function ka_output_open end
function ka_output! end
function ka_output_close end
