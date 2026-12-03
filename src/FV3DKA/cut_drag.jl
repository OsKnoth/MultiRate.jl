# Surface drag of the momenta at the walls of the cut cells and at the ground, as ASAM (SRC/ADVECT/Wall_Mod.f90:
# DragCoeffWall, DragCompute; geometry of the boundary cells INIT/ReadWeights_Mod.f90; Jähn et al. 2015, GMD 8, 317,
# Sect. 3.4): neutral log-law bulk coefficient
#
#     C_d = (κ / max(ln(d_L/z₀ + 1), 0.1))²,   d_L = ½ √((n₁Δx)² + (n₂Δy)² + (n₃Δz)²),
#
# with the wall normal n and the wall area F_L of the cell from the differences of the open face areas,
# n F_L = (A_x⁺ - A_x⁻, A_y⁺ - A_y⁻, A_z⁺ - A_z⁻) (both faces of a direction closed: 2 A, Hinneburg), and the force
#
#     F = -ρ F_L C_d |v_t| (v - n (n·v)),   |v_t| the tangential speed of the cell velocity,
#
# on the tangential velocity. ASAM's momenta are cell based with a left and a right half (uCL, uCR), the force is
# applied to both with their own velocities: here the same with the shifted velocities (L/R values of u, v, w of the
# cell, `_kc_shift!`), and the cell tendencies F/V are shifted back to the faces with the volume weights of the
# advection (`shift_back`; on all open faces, also those of masked cells). The face control volume contains the
# neighbour cell, so the tendency of a small cut cell is diluted as with ASAM's flux distribution (FluxDistribute).
# Explicit (slow part S); no drag at the upper lid.

"""Von Kármán constant (ASAM Parameter_Mod Karm)."""
const KARMAN = 0.4

"""Wall geometry and drag coefficient of the fluid cells (all cells of the tile, halo included): DG[I, J, k, 1:3] the
unit wall normal n, DG[I, J, k, 4] = C_d F_L / V [1/m] (0 without a wall), DG[I, J, k, 5] = C_d, DG[I, J, k, 6] = d_L."""
@kernel function _kc_draggeo!(DG, G, dx, dy, nz, @Const(Z0), ground)
    I, J, k = @index(Global, NTuple)
    @inbounds begin
        for s in 1:6; DG[I, J, k, s] = 0.0; end
        if G.Vf[I, J, k] > 0
            dz = G.dzc[k]
            ax0, ax1 = G.Ax[I, J, k], G.Ax[I+1, J, k]
            ay0, ay1 = G.Ay[I, J, k], G.Ay[I, J+1, k]
            az0 = k == 1 ? (ground ? 0.0 : 1.0) : G.Az[I, J, k]
            az1 = k == nz ? 1.0 : G.Az[I, J, k+1]                  # the lid: free slip
            n1 = (ax1 - ax0) * dy * dz; n2 = (ay1 - ay0) * dx * dz; n3 = (az1 - az0) * dx * dy
            (ax0 == 0 && ax1 == 0) && (n1 = 2 * dy * dz)            # Hinneburg: both opposite faces closed
            (ay0 == 0 && ay1 == 0) && (n2 = 2 * dx * dz)
            (az0 == 0 && az1 == 0) && (n3 = 2 * dx * dy)
            FL = sqrt(n1 * n1 + n2 * n2 + n3 * n3)
            if FL > 1e-8 * dx * dy
                n1 /= FL; n2 /= FL; n3 /= FL
                dL = 0.5 * sqrt((n1 * dx)^2 + (n2 * dy)^2 + (n3 * dz)^2)
                Cd = (KARMAN / max(log(dL / Z0[I, J] + 1), 0.1))^2
                DG[I, J, k, 1] = n1; DG[I, J, k, 2] = n2; DG[I, J, k, 3] = n3
                DG[I, J, k, 4] = Cd * FL / (G.Vf[I, J, k] * dx * dy * dz); DG[I, J, k, 5] = Cd; DG[I, J, k, 6] = dL
            end
        end
    end
end

"""Drag tendencies of the six shifted velocities (momentum densities) of the interior cells."""
@kernel function _kc_drag!(DT, Cf, @Const(SH), @Const(Q), @Const(DG))
    i, j, k = @index(Global, NTuple)
    I, J = i + HALO, j + HALO
    @inbounds begin
        β = DG[I, J, k, 4]
        if β > 0
            n1, n2, n3 = DG[I, J, k, 1], DG[I, J, k, 2], DG[I, J, k, 3]
            uL, uR, vL, vR, wL, wR = SH[I, J, k, 1], SH[I, J, k, 2], SH[I, J, k, 3], SH[I, J, k, 4], SH[I, J, k, 5], SH[I, J, k, 6]
            u, v, w = 0.5 * (uL + uR), 0.5 * (vL + vR), 0.5 * (wL + wR)
            vn = n1 * u + n2 * v + n3 * w
            vt = sqrt(max(u * u + v * v + w * w - vn * vn, 0.0))
            c = -Q[I, J, k, CR] * β * vt
            Cf[I, J, k, KDR] = β * vt                                  # J_S: rate of the shifted momenta
            vnL = n1 * uL + n2 * vL + n3 * wL; vnR = n1 * uR + n2 * vR + n3 * wR
            DT[I, J, k, 1] = c * (uL - n1 * vnL); DT[I, J, k, 2] = c * (uR - n1 * vnR)
            DT[I, J, k, 3] = c * (vL - n2 * vnL); DT[I, J, k, 4] = c * (vR - n2 * vnR)
            DT[I, J, k, 5] = c * (wL - n3 * vnL); DT[I, J, k, 6] = c * (wR - n3 * vnR)
        else
            for s in 1:6; DT[I, J, k, s] = 0.0; end
        end
    end
end

"""S += the drag of the faces of the interior cells (shift back of the cell tendencies, all open faces)."""
@kernel function _kc_dragback!(S, @Const(DT), G, nz)
    i, j, k = @index(Global, NTuple)
    I, J = i + HALO, j + HALO
    @inbounds begin
        a = G.Ax[I, J, k]
        a > 0 && (S[I, J, k, CU] += shift_back(DT[I, J, k, 1], DT[I-1, J, k, 2], G.Vf[I-1, J, k], G.Vf[I, J, k], a,
                                               G.Ax[I-1, J, k], G.Ax[I+1, J, k]))
        a = G.Ay[I, J, k]
        a > 0 && (S[I, J, k, CV] += shift_back(DT[I, J, k, 3], DT[I, J-1, k, 4], G.Vf[I, J-1, k], G.Vf[I, J, k], a,
                                               G.Ay[I, J-1, k], G.Ay[I, J+1, k]))
        if k >= 2
            a = G.Az[I, J, k]
            a > 0 && (S[I, J, k, CW] += shift_back(DT[I, J, k, 5], DT[I, J, k-1, 6], G.Vf[I, J, k-1] * G.dzc[k-1],
                                                   G.Vf[I, J, k] * G.dzc[k], a, _azs(G, nz, I, J, k - 1), _azs(G, nz, I, J, k + 1)))
        end
    end
end

"""
    cut_drag(g::CutGrid; z0 = 0.1, ground = true)

Drag data of the tile (`CutKA(…; drag = (; z0, ground))`): wall geometry and C_d F_L/V of the cells, the work array of
the cell tendencies. `z0` roughness length [m] (ASAM zRauh, default 0.1 m): a number or a function z0(x, y) of the
local coordinates (per column, e.g. water and land); `ground = false`: free-slip ground (drag only at the building
walls and roofs).
"""
function cut_drag(g::CutGrid; z0 = 0.1, ground::Bool = true)
    be = KA.get_backend(g)
    DG = KA.zeros(be, Float64, g.nxh, g.nyh, g.nz + 1, 6)
    xc(I) = (g.i0 + I - HALO - 0.5) * g.dx; yc(J) = (g.j0 + J - HALO - 0.5) * g.dy
    Z0h = z0 isa Real ? fill(Float64(z0), g.nxh, g.nyh) : [Float64(z0(xc(I), yc(J))) for I in 1:g.nxh, J in 1:g.nyh]
    Z0 = KA.allocate(be, Float64, g.nxh, g.nyh); copyto!(Z0, Z0h)
    _launch!(g, _kc_draggeo!, (g.nxh, g.nyh, g.nz), DG, _geo(g), g.dx, g.dy, g.nz, Z0, ground)
    return (z0 = z0 isa Real ? Float64(z0) : sum(Z0h) / length(Z0h), ground, DG, DT = KA.zeros(be, Float64, g.nxh, g.nyh, g.nz + 1, 6))
end

"""S += the surface drag (after the shift back of the advection; SH the shifted velocities of Q)."""
function _ka_drag!(S, Cf, m::CutKA, Q, G)
    g, d = m.grid, m.drag
    _launch!(m, _kc_drag!, (g.nxl, g.nyl, g.nz), d.DT, Cf, m.work.SH, Q, d.DG)
    exchange!(m.dec, d.DT, g, (2, 4))
    _launch!(m, _kc_dragback!, (g.nxl, g.nyl, g.nz), S, d.DT, G, g.nz)
    return S
end

"""
    surface_stress(m::CutKA, Q)

Wall stress ρ C_d |v_t|² [Pa] of the cells with a wall (tile array (nxh, nyh, nz+1) on the host, 0 elsewhere; with the
shifted velocities of the last `ka_frozen_data!`), for diagnostics (u* = √(τ/ρ)).
"""
function surface_stress(m::CutKA, Q)
    d = m.drag
    d === nothing && error("surface_stress: model without drag")
    DG, SH, Qh = Array(d.DG), Array(m.work.SH), Array(Q)
    g = m.grid
    τ = zeros(g.nxh, g.nyh, g.nz + 1)
    for k in 1:g.nz, J in 1:g.nyh, I in 1:g.nxh
        DG[I, J, k, 4] > 0 || continue
        n = (DG[I, J, k, 1], DG[I, J, k, 2], DG[I, J, k, 3])
        v = (0.5 * (SH[I, J, k, 1] + SH[I, J, k, 2]), 0.5 * (SH[I, J, k, 3] + SH[I, J, k, 4]), 0.5 * (SH[I, J, k, 5] + SH[I, J, k, 6]))
        τ[I, J, k] = Qh[I, J, k, CR] * DG[I, J, k, 5] * max(sum(v .* v) - sum(n .* v)^2, 0.0)
    end
    return τ
end
