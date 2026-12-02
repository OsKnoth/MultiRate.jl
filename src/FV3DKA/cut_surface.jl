# Surface energy balance of the walls, roofs and the ground of the cut-cell model (stage A of the plan): skin
# temperature, sensible heat flux, wall/roof/ground conduction layers, sun, shadow and sky view factor.
#
# ASAM (SRC/ADVECT/Wall_Mod.f90 DragCoeffWallRad): the skin temperature T_s of every wall cell is the root of
#
#     Q_sw + ε (SVF L↓ + (1 - SVF) σ T_a⁴) - ε σ T_s⁴ - ρ c_p w_h (T_s/π - θ) - k₁ (T_s - T₁) = 0      (Newton)
#
# with Q_sw = (1 - α)(shad max(0, n·s) S_dir + SVF S_dif) (shadow and sky view factor by ray casting on the cut-cell
# grid, PALM-RTM / uDALES style without reflections), the exchange velocity w_h = C_h |v_t| + 10⁻⁶ m/s, the heat
# transfer coefficient of ASAM (log law with the P function of Jayatilleke, Pr = 0.7, Pr_t = 0.95, roughness z₀ of the
# drag), π = (p/p₀)^κ of the cell, k₁ = 2λ/d₁ the conductance to the first layer (temperature T₁). The surroundings
# (1 - SVF) radiate with the air temperature T_a of the cell. T_s is diagnosed at every stage (with the frozen
# layers), the flux enters the slow part S of Θ = ρθ,
#
#     ∂Θ/∂t += ρ (F_L/V) w_h (T_s/π - θ),
#
# explicitly as the drag. After every step `ka_surface_step!` advances the layers (implicit Euler, Dirichlet T_s on
# top and the indoor / deep temperature T_in at the bottom), the clock and, every `dtrad`, the sun and the shadows.

const SIGMA_SB = 5.670374e-8

"""Slots of the per-cell surface data SF: C_h, ε, k₁ = 2λ/d₁, Q_sw, SVF, T_s, class (1 ground, 2 wall, 3 roof)."""
const SF_CH, SF_EPS, SF_K1, SF_QSW, SF_SVF, SF_TS, SF_CLS = 1, 2, 3, 4, 5, 6, 7
const NSF = 7
const NLAY = 5

"""
    SurfaceMaterial(; α, ε, λ, ρc, d, Tin)

Material of a surface class: albedo α, emissivity ε, heat conductivity λ [W/(m K)], volumetric heat capacity ρc
[J/(m³ K)], the `NLAY` layer thicknesses d [m] (outside first), the temperature T_in [K] below the last layer (indoor
air of walls and roofs, deep soil of the ground).
"""
Base.@kwdef struct SurfaceMaterial
    α::Float64; ε::Float64; λ::Float64; ρc::Float64
    d::NTuple{NLAY,Float64}; Tin::Float64
end
"""Defaults (PALM-USM / ASAM-like values): sealed ground (asphalt / pavement, deep 283 K = ASAM TSClim), brick or
concrete walls and roofs (0.3 m, indoor 295 K)."""
const GROUND_ASPHALT = SurfaceMaterial(α = 0.12, ε = 0.95, λ = 0.75, ρc = 1.94e6, d = (0.02, 0.05, 0.13, 0.30, 0.60), Tin = 283.0)
const WALL_BRICK = SurfaceMaterial(α = 0.25, ε = 0.90, λ = 0.90, ρc = 1.60e6, d = (0.01, 0.02, 0.05, 0.10, 0.12), Tin = 295.0)
const ROOF_TILE = SurfaceMaterial(α = 0.15, ε = 0.92, λ = 0.60, ρc = 1.50e6, d = (0.01, 0.02, 0.05, 0.10, 0.12), Tin = 295.0)

"""
    SolarForcing(; lat = 51.34, lon = 12.38, doy = 172, t0 = 12 * 3600, Ldown = 330.0, rad = nothing, dtrad = 60.0)

Sun and radiation: latitude, longitude [deg] (Leipzig), day of the year, UTC time [s] at model time 0, the downward
long-wave radiation L↓ [W/m²] (constant, ASAM lw_rad), `rad(t_utc, cosz) -> (S_dir, S_dif)` the direct normal and the
diffuse horizontal short-wave radiation (default: a clear-sky estimate, Kasten–Young air mass and Meinel's direct
beam, S_dif = 0.12 S_dir cos z), the update interval of the sun and the shadows `dtrad` [s].
"""
Base.@kwdef struct SolarForcing{F}
    lat::Float64 = 51.34; lon::Float64 = 12.38; doy::Float64 = 172.0; t0::Float64 = 12 * 3600.0
    Ldown::Float64 = 330.0; rad::F = nothing; dtrad::Float64 = 60.0
end

"""Unit vector towards the sun (x east, y north, z up) at UTC t [s] (ASAM SunAngleCompute, hour angle from UTC and
the longitude)."""
function sun_vector(f::SolarForcing, t_utc::Real)
    δ = deg2rad(23.45) * cos(2π * (f.doy + floor(t_utc / 86400) - 173) / 365.25)
    H = π * (mod(t_utc, 86400) / 3600 - 12) / 12 + deg2rad(f.lon)
    φ = deg2rad(f.lat)
    return (-cos(δ) * sin(H), -(cos(δ) * cos(H) * sin(φ) - sin(δ) * cos(φ)), cos(δ) * cos(H) * cos(φ) + sin(δ) * sin(φ))
end
"""Clear-sky direct normal and diffuse horizontal radiation [W/m²] for cos z."""
function clear_sky(cosz::Real)
    cosz <= 0 && return (0.0, 0.0)
    zd = rad2deg(acos(min(cosz, 1.0)))
    am = 1 / (cosz + 0.50572 * (96.07995 - zd)^-1.6364)
    Sd = 1361.0 * 0.7^(am^0.678)
    return (Sd, 0.12 * Sd * cosz)
end
_radiation(f::SolarForcing, t, cosz) = f.rad === nothing ? clear_sky(cosz) : f.rad(t, cosz)

# ------------------------------------------------------------------ ray casting on the cut-cell grid (host)

"""Solid test of the global grid g3 at (x, y, z) (periodic in x, y): solid cells, the solid side of the plane of a cut
cell (normal from the face fractions, offset (½ - Vf) h, h = |n₁|Δx + |n₂|Δy + |n₃|Δz), below the ground."""
struct RayGrid
    g3::FV3D.Grid3D
    N::Array{Float64,4}                     # (3, nx, ny, nz) plane normals of the cut cells
    ztop::Float64                           # top of the highest cell with solid parts
    ground::Bool
    open::Bool                              # open lateral boundaries: beyond the edges the edge columns continue
end
function RayGrid(g3::FV3D.Grid3D, ground::Bool, open::Bool = false)
    nx, ny, nz = g3.nx, g3.ny, g3.nz
    N = zeros(3, nx, ny, nz)
    ktop = 0
    for k in 1:nz, j in 1:ny, i in 1:nx
        v = g3.Vf[i, j, k]
        v < 1 && (ktop = max(ktop, k))
        (0 < v < 1) || continue
        n = _face_normal(g3, i, j, k, ground, open)
        N[:, i, j, k] .= n
    end
    return RayGrid(g3, N, g3.zf[ktop+1], ground, open)
end
function _face_normal(g3, i, j, k, ground, open = false)
    nx, ny, nz = g3.nx, g3.ny, g3.nz
    ip, jp = open ? (min(i + 1, nx), min(j + 1, ny)) : (mod1(i + 1, nx), mod1(j + 1, ny))
    dz = g3.dzc[k]
    az0 = k == 1 ? (ground ? 0.0 : 1.0) : g3.Az[i, j, k]
    az1 = k == nz ? 1.0 : g3.Az[i, j, k+1]
    n = ((g3.Ax[ip, j, k] - g3.Ax[i, j, k]) * g3.dy * dz, (g3.Ay[i, jp, k] - g3.Ay[i, j, k]) * g3.dx * dz, (az1 - az0) * g3.dx * g3.dy)
    s = sqrt(sum(abs2, n))
    return s > 0 ? n ./ s : (0.0, 0.0, 1.0)
end
_hn(g3, n, k) = abs(n[1]) * g3.dx + abs(n[2]) * g3.dy + abs(n[3]) * g3.dzc[k]
function _solid(R::RayGrid, x, y, z)
    g3 = R.g3
    z < 0 && return R.ground
    z >= R.ztop && return false
    i, j = floor(Int, x / g3.dx) + 1, floor(Int, y / g3.dy) + 1
    i, j = R.open ? (clamp(i, 1, g3.nx), clamp(j, 1, g3.ny)) : (mod1(i, g3.nx), mod1(j, g3.ny))
    k = clamp(searchsortedlast(g3.zf, z), 1, g3.nz)
    v = g3.Vf[i, j, k]
    v == 0 && return true
    v == 1 && return false
    n = (R.N[1, i, j, k], R.N[2, i, j, k], R.N[3, i, j, k])
    xc, yc, zc = (floor(x / g3.dx) + 0.5) * g3.dx, (floor(y / g3.dy) + 0.5) * g3.dy, g3.zc[k]
    return n[1] * (x - xc) + n[2] * (y - yc) + n[3] * (z - zc) < (0.5 - v) * _hn(g3, n, k)
end
"""Whether the ray from p in the direction d leaves the building layer (z ≥ ztop) or travels `Lmax` without
hitting a solid."""
function _free(R::RayGrid, p, d, h, Lmax)
    x, y, z = p
    for _ in 1:ceil(Int, Lmax / h)
        x += h * d[1]; y += h * d[2]; z += h * d[3]
        z >= R.ztop && return true
        _solid(R, x, y, z) && return false
    end
    return true
end
"""Cosine-weighted directions of the hemisphere around n (Fibonacci spiral, nr rays)."""
function _hemisphere(n, nr)
    t1 = abs(n[3]) < 0.9 ? (0.0, 0.0, 1.0) : (1.0, 0.0, 0.0)
    e1 = (n[2] * t1[3] - n[3] * t1[2], n[3] * t1[1] - n[1] * t1[3], n[1] * t1[2] - n[2] * t1[1])
    s = sqrt(sum(abs2, e1)); e1 = e1 ./ s
    e2 = (n[2] * e1[3] - n[3] * e1[2], n[3] * e1[1] - n[1] * e1[3], n[1] * e1[2] - n[2] * e1[1])
    ga = π * (3 - sqrt(5.0))
    return [(u = (q - 0.5) / nr; r = sqrt(u); ϕ = q * ga; c = sqrt(1 - u);
             (r * cos(ϕ) .* e1 .+ r * sin(ϕ) .* e2 .+ c .* n)) for q in 1:nr]
end

# ------------------------------------------------------------------ data

"""
    cut_surface(g::CutGrid, drag; ground = GROUND_ASPHALT, wall = WALL_BRICK, roof = ROOF_TILE, forcing = SolarForcing(),
                nrays = 64, Lmax = 1000.0, zs = nothing)

Surface data of the tile (`CutKA(…; drag, surface = (; ground, wall, roof, forcing, nrays))`; needs the drag geometry): facets = the wall cells of the drag (`cut_drag`), class by the
normal (n₃ > 0.7: ground below 1 m, else roof; otherwise wall; with the terrain height `zs(x, y)` (local
coordinates, `Buildings.ground_at`): ground where the facet lies on the terrain (distance < max(1 m, Δz/2); n₃ > 0.7
(also the mixed cells at the base of the walls) or, on steep slopes, the normal within 26° of the terrain normal), else roof (n₃ > 0.7) or wall), C_h of ASAM, k₁, the sky view factors (nrays
cosine-weighted rays, ray length ≤ Lmax). The layers are set by `ka_surface_init!`.
"""
function cut_surface(g::CutGrid, d; ground = GROUND_ASPHALT, wall = WALL_BRICK, roof = ROOF_TILE, forcing = SolarForcing(),
                     nrays::Int = 64, Lmax::Real = 1000.0, zs = nothing)
    g3 = g.g3
    be = KA.get_backend(g)
    DG = Array(d.DG)
    mats = (ground, wall, roof)
    R = RayGrid(g3, d.ground, g.open)
    Pr, Prt = 0.7, 0.95
    P = 9.24 * ((Pr / Prt)^0.75 - 1) * (1 + 0.28 * exp(-0.007 * Pr / Prt))
    SF = zeros(g.nxh, g.nyh, g.nz + 1, NSF)
    fac = Tuple{Int,Int,Int}[]
    for k in 1:g.nz, J in 1+HALO:g.nyl+HALO, I in 1+HALO:g.nxl+HALO
        DG[I, J, k, 4] > 0 || continue
        n = (DG[I, J, k, 1], DG[I, J, k, 2], DG[I, J, k, 3])
        Cd = DG[I, J, k, 5]
        s = 1 / sqrt(Cd)                                          # ln(d_L/z₀ + 1)/κ (logmin of the drag included)
        Ch = 1 / (s^2 * Prt * (1 + P / s))
        i, j = mod1(g.i0 + I - HALO, g.nx), mod1(g.j0 + J - HALO, g.ny)
        v = g3.Vf[i, j, k]
        c = if zs === nothing
            zfac = g3.zc[k] + (0.5 - v) * _hn(g3, n, k) * n[3]
            n[3] > 0.7 ? (zfac < 1.0 ? 1 : 3) : 2
        else                                                      # terrain: ground where the facet lies on it
            p, _ = _facet_point(g, R, DG, I, J, k, 0.0)
            δ = 0.5
            gx = (zs(p[1] + δ, p[2]) - zs(p[1] - δ, p[2])) / 2δ; gy = (zs(p[1], p[2] + δ) - zs(p[1], p[2] - δ)) / 2δ
            nt = (-gx, -gy, 1.0) ./ sqrt(1 + gx^2 + gy^2)
            on = abs(p[3] - zs(p[1], p[2])) < max(1.0, 0.5 * g3.dzc[k]) && (n[3] > 0.7 || n[1] * nt[1] + n[2] * nt[2] + n[3] * nt[3] > 0.9)
            on ? 1 : n[3] > 0.7 ? 3 : 2
        end
        M = mats[c]
        SF[I, J, k, SF_CH] = Ch; SF[I, J, k, SF_EPS] = M.ε; SF[I, J, k, SF_K1] = 2 * M.λ / M.d[1]
        SF[I, J, k, SF_CLS] = c
        push!(fac, (I, J, k))
    end
    # sky view factors (once)
    h = 0.25 * min(g3.dx, minimum(g3.dzc))
    svf = zeros(length(fac))
    Threads.@threads for q in eachindex(fac)
        I, J, k = fac[q]
        p, n = _facet_point(g, R, DG, I, J, k, h)
        dirs = _hemisphere(n, nrays)
        svf[q] = count(dd -> _free(R, p, dd, h, Lmax), dirs) / nrays
    end
    for (q, (I, J, k)) in enumerate(fac); SF[I, J, k, SF_SVF] = svf[q]; end
    dev(A) = (b = KA.allocate(be, Float64, size(A)...); copyto!(b, A); b)
    z4(n) = KA.zeros(be, Float64, g.nxh, g.nyh, g.nz + 1, n)
    return (SF = dev(SF), TL = z4(NLAY), CW = z4(NLAY), DW = z4(NLAY), mats, forcing, R, fac, h, Lmax,
            alb = Float64[mats[Int(SF[I, J, k, SF_CLS])].α for (I, J, k) in fac], DGh = DG,
            t = Ref(0.0), trad = Ref(-Inf), Ldown = Ref(forcing.Ldown), init = Ref(false))
end
"""Start point (on the cut plane, slightly into the fluid) and normal of the facet of tile cell (I, J, k)."""
function _facet_point(g, R, DG, I, J, k, h)
    g3 = g.g3
    n = (DG[I, J, k, 1], DG[I, J, k, 2], DG[I, J, k, 3])
    i, j = mod1(g.i0 + I - HALO, g.nx), mod1(g.j0 + J - HALO, g.ny)
    o = (0.5 - g3.Vf[i, j, k]) * _hn(g3, n, k) + h
    p = ((i - 0.5) * g3.dx + o * n[1], (j - 0.5) * g3.dy + o * n[2], g3.zc[k] + o * n[3])
    return p, n
end

"""Sun position, radiation and shadows at model time t (host): Q_sw of the facets."""
function ka_radiation!(m, t::Real = m.surf.t[])
    sf, g = m.surf, m.grid
    f = sf.forcing
    tu = f.t0 + t
    s = sun_vector(f, tu)
    Sd, Sdif = _radiation(f, tu, s[3])
    SF = Array(sf.SF)
    q = zeros(length(sf.fac)); lt = falses(length(sf.fac))
    Threads.@threads for r in eachindex(sf.fac)
        I, J, k = sf.fac[r]
        p, n = _facet_point(g, sf.R, sf.DGh, I, J, k, sf.h)
        c = n[1] * s[1] + n[2] * s[2] + n[3] * s[3]
        lit = c > 0 && s[3] > 0 && _free(sf.R, p, s, sf.h, sf.Lmax)
        lt[r] = lit
        q[r] = (1 - sf.alb[r]) * ((lit ? c * Sd : 0.0) + SF[I, J, k, SF_SVF] * Sdif)
    end
    for (r, (I, J, k)) in enumerate(sf.fac); SF[I, J, k, SF_QSW] = q[r]; end
    copyto!(sf.SF, SF)
    sf.trad[] = t
    return (sun = s, Sdir = Sd, Sdif, lit = count(lt))
end

"""
    ka_surface_init!(m, Q; t = 0.0)

Layers at the start: linear between the air temperature of the cell (top) and T_in (bottom); T_s = air temperature;
clock t; radiation.
"""
function ka_surface_init!(m, Q; t::Real = 0.0)
    sf, g, gas = m.surf, m.grid, m.gas
    Qh = Array(Q); SF = Array(sf.SF); TL = zeros(size(sf.TL))
    κ = (gas.γ - 1) / gas.γ
    for (I, J, k) in sf.fac
        Θ, ρ = Qh[I, J, k, CT], Qh[I, J, k, CR]
        Ta = Θ / ρ * (pressure(gas, Θ) / gas.p00)^κ
        M = sf.mats[Int(SF[I, J, k, SF_CLS])]
        D = sum(M.d); z = 0.0                                     # depth of the layer centres
        for l in 1:NLAY
            zc = z + M.d[l] / 2; z += M.d[l]
            TL[I, J, k, l] = Ta + (M.Tin - Ta) * zc / D
        end
        SF[I, J, k, SF_TS] = Ta
    end
    copyto!(sf.TL, TL); copyto!(sf.SF, SF)
    sf.t[] = t; sf.init[] = true
    ka_radiation!(m, t)
    return m
end

# ------------------------------------------------------------------ device kernels

"""Skin temperature (Newton) and the sensible heat flux into Θ of the interior wall cells."""
@kernel function _kc_heat!(S, Cf, SF, @Const(TL), @Const(SH), @Const(Q), @Const(DG), Ld, p00, Rg, γ, cp)
    i, j, k = @index(Global, NTuple)
    I, J = i + HALO, j + HALO
    @inbounds if DG[I, J, k, 4] > 0
        n1, n2, n3 = DG[I, J, k, 1], DG[I, J, k, 2], DG[I, J, k, 3]
        u = 0.5 * (SH[I, J, k, 1] + SH[I, J, k, 2]); v = 0.5 * (SH[I, J, k, 3] + SH[I, J, k, 4])
        w = 0.5 * (SH[I, J, k, 5] + SH[I, J, k, 6])
        vn = n1 * u + n2 * v + n3 * w
        vt = sqrt(max(u * u + v * v + w * w - vn * vn, 0.0))
        ρ, Θ = Q[I, J, k, CR], Q[I, J, k, CT]
        θ = Θ / ρ
        π_ = (p00 * (Rg * Θ / p00)^γ / p00)^((γ - 1) / γ)
        Ta = θ * π_
        wh = SF[I, J, k, SF_CH] * vt + 1e-6
        ε, k1, svf = SF[I, J, k, SF_EPS], SF[I, J, k, SF_K1], SF[I, J, k, SF_SVF]
        Qin = SF[I, J, k, SF_QSW] + ε * (svf * Ld + (1 - svf) * SIGMA_SB * Ta^4)
        T1 = TL[I, J, k, 1]
        T = SF[I, J, k, SF_TS]
        for _ in 1:6
            F = Qin - ε * SIGMA_SB * T^4 - ρ * cp * wh * (T / π_ - θ) - k1 * (T - T1)
            dF = -4 * ε * SIGMA_SB * T^3 - ρ * cp * wh / π_ - k1
            T -= F / dF
        end
        SF[I, J, k, SF_TS] = T
        FLV = DG[I, J, k, 4] / DG[I, J, k, 5]
        S[I, J, k, CT] += ρ * FLV * wh * (T / π_ - θ)
        # J_S: ∂S_Θ/∂Θ (frozen ρ) with the response of the skin temperature, dT_s/dθ = -(∂F/∂θ)/(∂F/∂T_s)
        dF = -4 * ε * SIGMA_SB * T^3 - ρ * cp * wh / π_ - k1
        dTs = (ρ * cp * wh + 4 * ε * (1 - svf) * SIGMA_SB * Ta^3 * π_) / -dF
        Cf[I, J, k, KHT] = FLV * wh * (dTs / π_ - 1)
    end
end

"""Implicit Euler of the conduction layers (Thomas), Dirichlet T_s on top and T_in below."""
@kernel function _kc_layers!(TL, CW, DW, @Const(SF), @Const(DG), Δt, dl, λs, ρcs, Tin)
    i, j, k = @index(Global, NTuple)
    I, J = i + HALO, j + HALO
    @inbounds if DG[I, J, k, 4] > 0
        c = Int(SF[I, J, k, SF_CLS])
        λ, ρc, d = λs[c], ρcs[c], dl[c]
        Ts = SF[I, J, k, SF_TS]
        # conductances: K₀ = 2λ/d₁ (skin), K_l = λ/((d_l + d_{l+1})/2), K_N = 2λ/d_N (bottom)
        cprev = 0.0; dprev = 0.0
        for l in 1:NLAY
            C = ρc * d[l] / Δt
            Kl = l == 1 ? 2λ / d[1] : λ / (0.5 * (d[l-1] + d[l]))
            Kr = l == NLAY ? 2λ / d[NLAY] : λ / (0.5 * (d[l] + d[l+1]))
            a = -Kl; b = C + Kl + Kr; cc = -Kr
            r = C * TL[I, J, k, l]
            l == 1 && (r += Kl * Ts; a = 0.0)
            l == NLAY && (r += Kr * Tin[c]; cc = 0.0)
            den = b - a * cprev
            cprev = cc / den; dprev = (r - a * dprev) / den
            CW[I, J, k, l] = cprev; DW[I, J, k, l] = dprev
        end
        x = DW[I, J, k, NLAY]; TL[I, J, k, NLAY] = x
        for l in NLAY-1:-1:1
            x = DW[I, J, k, l] - CW[I, J, k, l] * x
            TL[I, J, k, l] = x
        end
    end
end

"""S += the sensible heat flux of the surfaces (after the drag; the shifted velocities of Q in work.SH)."""
function _ka_heat!(S, Cf, m, Q)
    g, sf, gas = m.grid, m.surf, m.gas
    sf.init[] || error("surface: call ka_surface_init!(m, Q) first")
    cp = gas.γ * gas.R / (gas.γ - 1)
    _launch!(m, _kc_heat!, (g.nxl, g.nyl, g.nz), S, Cf, sf.SF, sf.TL, m.work.SH, Q, m.drag.DG, sf.Ldown[], gas.p00, gas.R, gas.γ, cp)
    return S
end

"""
    ka_surface_step!(m, Δt)

After a step of length Δt: the layers (with the skin temperatures of the last stage), the clock, every `dtrad` the
sun and the shadows.
"""
function ka_surface_step!(m, Δt::Real)
    sf, g = m.surf, m.grid
    M = sf.mats
    _launch!(m, _kc_layers!, (g.nxl, g.nyl, g.nz), sf.TL, sf.CW, sf.DW, sf.SF, m.drag.DG, Float64(Δt),
             ntuple(c -> M[c].d, 3), ntuple(c -> M[c].λ, 3), ntuple(c -> M[c].ρc, 3), ntuple(c -> M[c].Tin, 3))
    sf.t[] += Δt
    sf.t[] - sf.trad[] >= sf.forcing.dtrad - 1e-9 && ka_radiation!(m, sf.t[])
    return m
end

"""Skin temperature, Q_sw and SVF by class (host arrays of the tile's facets): named tuple of vectors."""
function surface_fields(m)
    sf = m.surf
    SF = Array(sf.SF)
    pick(s) = [SF[I, J, k, s] for (I, J, k) in sf.fac]
    return (I = [f[1] for f in sf.fac], J = [f[2] for f in sf.fac], k = [f[3] for f in sf.fac], cls = Int.(pick(SF_CLS)),
            Ts = pick(SF_TS), Qsw = pick(SF_QSW), svf = pick(SF_SVF))
end
