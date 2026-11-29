# Smagorinsky–Lilly subgrid-scale model of the cut-cell model (FV3D/smagorinsky.jl, ASAM v2.7, Jähn et al. 2015,
# Sect. 3.1) on the GPU tile, a slow tendency (S, every stage, explicit):
#
#     ∂t(ρu_a) += ∂_b(ρν (∂_b u_a + ∂_a u_b)),   ∂tΘ += ∂_b(ρν/Pr ∂_b θ),
#     ν = ℓ² max(0, |S|² - (g/θ) ∂_zθ / Pr)^½ (+ ν0, ≤ νmax),   ℓ = C_s Δ, Δ = (Δx Δy Δz_k)^⅓ (Scotti factor),
#
# in the wall cells of the drag ℓ = min(C_s Δ, κ d_L) (d_L the wall distance of the wall function). Cell velocities =
# the means of the shifted L/R velocities. Cut cells: the gradients at the cells are centred between two fluid
# neighbours connected through open faces, one-sided next to a wall, the face fluxes (compact normal derivative, mean of
# the cell gradients tangentially) only through open faces between two fluid cells, divided by the fluid volume. No SGS
# flux through the walls, the ground and the lid: the wall stress and the heat flux come from the wall functions
# (cut_drag.jl, cut_surface.jl). The momentum tendencies of the cells return to the faces with `shift_back` as the
# advection and the drag.

"""Cell fields u, v, w, θ of the interior cells (SC[…, 1:4])."""
@kernel function _kc_sgs_cells!(SC, @Const(Q), @Const(SH), G)
    i, j, k = @index(Global, NTuple)
    I, J = i + HALO, j + HALO
    @inbounds if G.Vf[I, J, k] > 0
        SC[I, J, k, 1] = 0.5 * (SH[I, J, k, 1] + SH[I, J, k, 2])
        SC[I, J, k, 2] = 0.5 * (SH[I, J, k, 3] + SH[I, J, k, 4])
        SC[I, J, k, 3] = 0.5 * (SH[I, J, k, 5] + SH[I, J, k, 6])
        SC[I, J, k, 4] = Q[I, J, k, CT] / Q[I, J, k, CR]
    else
        for s in 1:4; SC[I, J, k, s] = 0.0; end
    end
end

# connections of cell (I, J, k) to its neighbours through open faces
@inline _cxm(G, I, J, k) = G.Ax[I, J, k] > 0 && G.Vf[I-1, J, k] > 0
@inline _cxp(G, I, J, k) = G.Ax[I+1, J, k] > 0 && G.Vf[I+1, J, k] > 0
@inline _cym(G, I, J, k) = G.Ay[I, J, k] > 0 && G.Vf[I, J-1, k] > 0
@inline _cyp(G, I, J, k) = G.Ay[I, J+1, k] > 0 && G.Vf[I, J+1, k] > 0
@inline _czm(G, nz, I, J, k) = k >= 2 && G.Az[I, J, k] > 0 && G.Vf[I, J, k-1] > 0
@inline _czp(G, nz, I, J, k) = k <= nz - 1 && G.Az[I, J, k+1] > 0 && G.Vf[I, J, k+1] > 0

"""Gradient (∂x, ∂y, ∂z) of the cell field n at cell (I, J, k): centred / one-sided / 0 by the open neighbours."""
@inline function _sgs_cgrad(SC, G, dx, dy, nz, n, I, J, k)
    f = SC[I, J, k, n]
    m, p = _cxm(G, I, J, k), _cxp(G, I, J, k)
    gx = m && p ? (SC[I+1, J, k, n] - SC[I-1, J, k, n]) / (2dx) : m ? (f - SC[I-1, J, k, n]) / dx :
         p ? (SC[I+1, J, k, n] - f) / dx : 0.0
    m, p = _cym(G, I, J, k), _cyp(G, I, J, k)
    gy = m && p ? (SC[I, J+1, k, n] - SC[I, J-1, k, n]) / (2dy) : m ? (f - SC[I, J-1, k, n]) / dy :
         p ? (SC[I, J+1, k, n] - f) / dy : 0.0
    m, p = _czm(G, nz, I, J, k), _czp(G, nz, I, J, k)
    gz = m && p ? (SC[I, J, k+1, n] - SC[I, J, k-1, n]) / (G.dzf[k] + G.dzf[k+1]) : m ? (f - SC[I, J, k-1, n]) / G.dzf[k] :
         p ? (SC[I, J, k+1, n] - f) / G.dzf[k+1] : 0.0
    return gx, gy, gz
end

"""Cell gradients SG[…, 3(n-1) + b] of u, v, w, θ and ρν (SG[…, 13]) of the interior cells."""
@kernel function _kc_sgs_visc!(SG, @Const(SC), @Const(Q), G, DG, lsq, dx, dy, nz, grav, Pr, stab, ν0, νmax, wall)
    i, j, k = @index(Global, NTuple)
    I, J = i + HALO, j + HALO
    @inbounds if G.Vf[I, J, k] > 0
        for n in 1:4
            gx, gy, gz = _sgs_cgrad(SC, G, dx, dy, nz, n, I, J, k)
            SG[I, J, k, 3n-2] = gx; SG[I, J, k, 3n-1] = gy; SG[I, J, k, 3n] = gz
        end
        S2 = 0.0                                          # |S|² = Σ_ab (∂_b u_a + ∂_a u_b)²/2
        for a in 1:3, b in 1:3
            S2 += 0.5 * (SG[I, J, k, 3(a-1)+b] + SG[I, J, k, 3(b-1)+a])^2
        end
        arg = stab ? S2 - grav * SG[I, J, k, 12] / SC[I, J, k, 4] / Pr : S2
        l2 = lsq[k]
        if wall && DG[I, J, k, 4] > 0
            lw = KARMAN * DG[I, J, k, 6]
            l2 = min(l2, lw * lw)
        end
        SG[I, J, k, 13] = Q[I, J, k, CR] * min(l2 * sqrt(max(arg, 0.0)) + ν0, νmax)
    else
        for s in 1:13; SG[I, J, k, s] = 0.0; end
    end
end

"""Derivative ∂_b of field n at the face of direction d on the low side of cell (I, J, k) (compact for b = d, mean of
the two cell gradients otherwise)."""
@inline function _sgs_fgrad(SC, SG, G, dx, dy, n, b, d, I, J, k)
    if d == 1
        b == 1 && return (SC[I, J, k, n] - SC[I-1, J, k, n]) / dx
        return 0.5 * (SG[I-1, J, k, 3(n-1)+b] + SG[I, J, k, 3(n-1)+b])
    elseif d == 2
        b == 2 && return (SC[I, J, k, n] - SC[I, J-1, k, n]) / dy
        return 0.5 * (SG[I, J-1, k, 3(n-1)+b] + SG[I, J, k, 3(n-1)+b])
    else
        b == 3 && return (SC[I, J, k, n] - SC[I, J, k-1, n]) / G.dzf[k]
        return 0.5 * (SG[I, J, k-1, 3(n-1)+b] + SG[I, J, k, 3(n-1)+b])
    end
end
"""SGS flux of field n (1–3 momentum u_a, 4 θ) through the face of direction d on the low side of (I, J, k)."""
@inline function _sgs_flux(SC, SG, G, dx, dy, Pr, n, d, I, J, k)
    Il, Jl, kl = d == 1 ? (I - 1, J, k) : d == 2 ? (I, J - 1, k) : (I, J, k - 1)
    K = 0.5 * (SG[Il, Jl, kl, 13] + SG[I, J, k, 13])
    K == 0 && return 0.0
    n == 4 && return K / Pr * _sgs_fgrad(SC, SG, G, dx, dy, 4, d, d, I, J, k)
    return K * (_sgs_fgrad(SC, SG, G, dx, dy, n, d, d, I, J, k) + _sgs_fgrad(SC, SG, G, dx, dy, d, n, d, I, J, k))
end

"""Cell tendencies ST[…, 1:4] (ρu, ρv, ρw, Θ) of the interior cells: divergence of the SGS fluxes through the open faces."""
@kernel function _kc_sgs_div!(ST, Cf, @Const(SC), @Const(SG), G, dx, dy, nz, Pr, nxl, nyl)
    i, j, k = @index(Global, NTuple)
    I, J = i + HALO, j + HALO
    @inbounds if G.Vf[I, J, k] > 0
        xm, xp = _cxm(G, I, J, k), _cxp(G, I, J, k)
        ym, yp = _cym(G, I, J, k), _cyp(G, I, J, k)
        zm, zp = _czm(G, nz, I, J, k), _czp(G, nz, I, J, k)
        for n in 1:4
            t = 0.0
            xp && (t += G.Ax[I+1, J, k] * _sgs_flux(SC, SG, G, dx, dy, Pr, n, 1, I + 1, J, k) / dx)
            xm && (t -= G.Ax[I, J, k] * _sgs_flux(SC, SG, G, dx, dy, Pr, n, 1, I, J, k) / dx)
            yp && (t += G.Ay[I, J+1, k] * _sgs_flux(SC, SG, G, dx, dy, Pr, n, 2, I, J + 1, k) / dy)
            ym && (t -= G.Ay[I, J, k] * _sgs_flux(SC, SG, G, dx, dy, Pr, n, 2, I, J, k) / dy)
            zp && (t += G.Az[I, J, k+1] * _sgs_flux(SC, SG, G, dx, dy, Pr, n, 3, I, J, k + 1) / G.dzc[k])
            zm && (t -= G.Az[I, J, k] * _sgs_flux(SC, SG, G, dx, dy, Pr, n, 3, I, J, k) / G.dzc[k])
            ST[I, J, k, n] = t * G.iV[I, J, k]
        end
        # J_AD: the face coefficients ρν of the open faces of the interior cells, 1/Pr of the cell
        K(l) = 0.5 * (SG[l..., 13] + SG[I, J, k, 13])
        xm && (Cf[I, J, k, KDX] = K((I - 1, J, k))); (i == nxl && xp) && (Cf[I+1, J, k, KDX] = K((I + 1, J, k)))
        ym && (Cf[I, J, k, KDY] = K((I, J - 1, k))); (j == nyl && yp) && (Cf[I, J+1, k, KDY] = K((I, J + 1, k)))
        zm && (Cf[I, J, k, KDZ] = K((I, J, k - 1)))
        Cf[I, J, k, KIP] = 1 / Pr
    else
        for s in 1:4; ST[I, J, k, s] = 0.0; end
    end
end

"""S += the SGS tendencies: Θ of the cells, U, V, W of the open faces (shift back of the cell tendencies)."""
@kernel function _kc_sgs_back!(S, @Const(ST), G, nz)
    i, j, k = @index(Global, NTuple)
    I, J = i + HALO, j + HALO
    @inbounds begin
        G.Vf[I, J, k] > 0 && (S[I, J, k, CT] += ST[I, J, k, 4])
        a = G.Ax[I, J, k]
        a > 0 && (S[I, J, k, CU] += shift_back(ST[I, J, k, 1], ST[I-1, J, k, 1], G.Vf[I-1, J, k], G.Vf[I, J, k], a,
                                               G.Ax[I-1, J, k], G.Ax[I+1, J, k]))
        a = G.Ay[I, J, k]
        a > 0 && (S[I, J, k, CV] += shift_back(ST[I, J, k, 2], ST[I, J-1, k, 2], G.Vf[I, J-1, k], G.Vf[I, J, k], a,
                                               G.Ay[I, J-1, k], G.Ay[I, J+1, k]))
        if k >= 2
            a = G.Az[I, J, k]
            a > 0 && (S[I, J, k, CW] += shift_back(ST[I, J, k, 3], ST[I, J, k-1, 3], G.Vf[I, J, k-1] * G.dzc[k-1],
                                                   G.Vf[I, J, k] * G.dzc[k], a, _azs(G, nz, I, J, k - 1), _azs(G, nz, I, J, k + 1)))
        end
    end
end

"""SGS data of the tile: the parameters (FV3D.Smagorinsky), (C_s Δ_k)² per level, work arrays."""
function cut_sgs(g::CutGrid, sp::FV3D.Smagorinsky)
    be = KA.get_backend(g)
    lsq = zeros(g.nz + 1)
    for k in 1:g.nz
        h = (g.dx, g.dy, g.g3.dzc[k])
        Δ = cbrt(h[1] * h[2] * h[3])
        if sp.scotti
            s = sort(collect(h)); l1 = log(s[1] / s[3]); l2 = log(s[2] / s[3])
            Δ *= cosh(sqrt(4 / 27 * (l1^2 - l1 * l2 + l2^2)))
        end
        lsq[k] = (sp.cs * Δ)^2
    end
    dl = KA.allocate(be, Float64, g.nz + 1); copyto!(dl, lsq)
    z4(n) = KA.zeros(be, Float64, g.nxh, g.nyh, g.nz + 1, n)
    return (sp, lsq = dl, SC = z4(4), SG = z4(13), ST = z4(4))
end

"""S += Smagorinsky tendencies (after the shift, SH of Q in the work arrays)."""
function _ka_sgs!(S, Cf, m, Q, G)
    g, d = m.grid, m.sgs
    sp = d.sp
    nd = (g.nxl, g.nyl, g.nz)
    _launch!(m, _kc_sgs_cells!, nd, d.SC, Q, m.work.SH, G)
    exchange!(m.dec, d.SC, g, (1, 2, 3, 4))
    DG = m.drag === nothing ? d.SC : m.drag.DG
    _launch!(m, _kc_sgs_visc!, nd, d.SG, d.SC, Q, G, DG, d.lsq, g.dx, g.dy, g.nz, m.gas.g, sp.Pr, sp.stability, sp.ν0, sp.νmax,
             m.drag !== nothing)
    exchange!(m.dec, d.SG, g, Tuple(1:13))
    _launch!(m, _kc_sgs_div!, nd, d.ST, Cf, d.SC, d.SG, G, g.dx, g.dy, g.nz, sp.Pr, g.nxl, g.nyl)
    exchange!(m.dec, d.ST, g, (1, 2))
    _launch!(m, _kc_sgs_back!, nd, S, d.ST, G, g.nz)
    return S
end

"""Eddy viscosity ν [m²/s] of the tile cells of the last `ka_frozen_data!` (host array, halo included)."""
function eddy_viscosity(m, Q)
    m.sgs === nothing && error("eddy_viscosity: model without Smagorinsky")
    SG, Qh = Array(m.sgs.SG), Array(Q)
    return [Qh[I, J, k, CR] > 0 ? SG[I, J, k, 13] / Qh[I, J, k, CR] : 0.0 for I in axes(SG, 1), J in axes(SG, 2), k in 1:m.grid.nz]
end
