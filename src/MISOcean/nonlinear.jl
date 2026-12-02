module Nonlinear
# Nonlinear N-layer isopycnal ocean with topography, MIS with a flux-form z* split against an RK4 reference (from
# MISOcean/julia/mis_nonlinear.jl).
using LinearAlgebra, Printf
using ..MISOcean: MISTableau, TABS, slow_only_R

# =============================================================================
#  Nonlinear N-layer isopycnal ocean (x-slice, periodic) with topography,
#  integrated with MIS methods using a barotropic–baroclinic (z*-type) split.
#  Reference: small-step RK4 of the full system.
#
#  State: h (N×nx) layer thickness at centres, u (N×nx) velocity at faces i+½.
#     ∂t h_k = -∂x(h̄_k u_k)                     h̄ = face average (flux form)
#     ∂t u_k = -∂x(K_k + M_k) + ν ∂xx u_k          K = ½ avg(u²), Sadourny energy-conserving
#     M_k = g η + Σ_{m<k} g′_m e_m,  e_m interface elevation, e_0 = η = Σh + z_b
#
#  Split (fast part g):
#     u_k : -g ∂x η                               (same increment in every layer)
#     h_k : -∂x(h̄_k ū),  ū = Σ h̄_k u_k / Σ h̄_k   (layer share of the total transport)
#     slow f = full − fast. Both parts are in flux form → layer volume is conserved exactly.
#  Option split = :zstar_adv also puts -∂x K(ū) into the fast part (unstable with
#  centred advection + forward–backward; kept for experiments).
#
#  Fast-loop options in `mis_step`: window filter (w, filt_last) and divergence damping βd
#  (extrapolated η in the forward–backward momentum update, MPAS/WRF style).
#  Note: Δt must divide one day (86400 s) for the daily comparison with the reference.
# =============================================================================


Base.@kwdef struct NLModel
    N::Int = 10
    Htot::Float64 = 4000.0
    L::Float64 = 1000e3
    nx::Int = 200
    U::Float64 = 0.1
    ν::Float64 = 50.0
    N0::Float64 = 5e-3
    dN::Float64 = 1000.0
    hill::Float64 = 100.0
    hill_w::Float64 = 50e3
    g::Float64 = 9.81
    eta_amp::Float64 = 0.5
    bc_amp::Float64 = 20.0
end

struct NLGrid
    m::NLModel
    dx::Float64
    x::Vector{Float64}
    Hl::Vector{Float64}
    erest::Vector{Float64}   # rest interface elevations e_1..e_{N-1}
    gp::Vector{Float64}
    zb::Vector{Float64}
end

function NLGrid(m::NLModel)
    dx = m.L / m.nx
    x = collect(((0:m.nx-1) .+ 0.5) .* dx)
    Hl = fill(m.Htot / m.N, m.N)
    erest = -cumsum(Hl)[1:end-1]
    gp = (m.N0^2 .* exp.(erest ./ m.dN) .+ 1e-7) .* (m.Htot / m.N)
    zb = -m.Htot .+ m.hill .* exp.(-((x .- m.L / 2) ./ m.hill_w) .^ 2)
    NLGrid(m, dx, x, Hl, erest, gp, zb)
end

# ---- periodic grid operators along dim 2 (also work on vectors) ----
sh(f::AbstractMatrix, s) = circshift(f, (0, s))
sh(f::AbstractVector, s) = circshift(f, s)
avf(f) = 0.5 .* (f .+ sh(f, -1))                 # centres → faces
avc(F) = 0.5 .* (F .+ sh(F, 1))                  # faces → centres
grad(G::NLGrid, f) = (sh(f, -1) .- f) ./ G.dx    # centres → faces
divg(G::NLGrid, F) = (F .- sh(F, 1)) ./ G.dx     # faces → centres
lap(G::NLGrid, u) = (sh(u, -1) .- 2u .+ sh(u, 1)) ./ G.dx^2

"""e[1,:] = η, e[k,:] = top of layer k (k = 2..N) = interface below layer k-1."""
function interfaces(G::NLGrid, h)
    N = G.m.N
    e = similar(h); acc = copy(G.zb)
    for k in N:-1:1
        acc = acc .+ h[k, :]
        e[k, :] .= acc
    end
    e
end

function montgomery(G::NLGrid, e)
    M = similar(e); M[1, :] .= G.m.g .* e[1, :]
    for k in 2:G.m.N
        M[k, :] .= M[k-1, :] .+ G.gp[k-1] .* e[k, :]
    end
    M
end

function full_rhs(G::NLGrid, h, u)
    hf = avf(h)
    dh = -divg(G, hf .* u)
    K = 0.5 .* avc(u .* u)
    du = -grad(G, K .+ montgomery(G, interfaces(G, h))) .+ G.m.ν .* lap(G, u)
    return dh, du
end

function ubar(h, u)
    hf = avf(h)
    return vec(sum(hf .* u, dims = 1) ./ sum(hf, dims = 1)), hf
end

"""Fast momentum tendency (a vector: same for all layers)."""
function fast_u(G::NLGrid, h, u, split)
    η = vec(sum(h, dims = 1)) .+ G.zb
    du = -G.m.g .* grad(G, η)
    if split === :zstar_adv
        ub, _ = ubar(h, u)
        du .-= grad(G, 0.5 .* avc(ub .* ub))
    end
    du
end

function fast_h(G::NLGrid, h, u)
    ub, hf = ubar(h, u)
    return -divg(G, hf .* ub')
end

function slow_rhs(G::NLGrid, h, u, split)
    dh, du = full_rhs(G, h, u)
    return dh .- fast_h(G, h, u), du .- fast_u(G, h, u, split)'
end

# ---- diagnostics ----
function energy(G::NLGrid, h, u)
    e = interfaces(G, h)
    KE = sum(0.5 .* h .* avc(u .* u))
    PE = 0.5G.m.g * sum(e[1, :] .^ 2) + 0.5sum(G.gp .* (e[2:end, :] .- G.erest) .^ 2)
    (KE + PE) * G.dx
end

function wave_speeds(G::NLGrid)
    N = G.m.N; P = zeros(N, N); P[:, 1] .= G.m.g
    for k in 2:N, m in 1:k-1
        P[k, m+1] = G.gp[m]
    end
    Tm = [j >= m ? G.Hl[j] : 0.0 for m in 1:N, j in 1:N]
    sqrt.(sort(real.(eigvals(P * Tm)), rev = true))
end

function layers_from_interfaces(G::NLGrid, e)
    N = G.m.N; h = similar(e)
    for k in 1:N-1
        h[k, :] .= e[k, :] .- e[k+1, :]
    end
    h[N, :] .= e[N, :] .- G.zb
    h
end

function initial(G::NLGrid)
    m = G.m; x = G.x
    η = m.eta_amp .* exp.(-((x .- m.L / 4) ./ 50e3) .^ 2)
    disp = m.bc_amp .* sin.(π .* (-G.erest) ./ m.Htot) .* exp.(-((x' .- 3m.L / 4) ./ 50e3) .^ 2)
    e = vcat(η', G.erest .+ disp)
    return layers_from_interfaces(G, e), fill(m.U, m.N, m.nx)
end

"""Energy of the unperturbed state (uniform U, flat interfaces): baseline for perturbation energy."""
function base_energy(G::NLGrid)
    e = vcat(zeros(1, G.m.nx), repeat(G.erest, 1, G.m.nx))
    energy(G, layers_from_interfaces(G, e), fill(G.m.U, G.m.N, G.m.nx))
end

# ---- time stepping ----
"""
Discrete 4th-order symmetric window on substep indices k = 0..⌊M(1+w)⌋, centred at k = M
(the stage end time) with half-width wM. Weights sum to 1 and have zero 1st and 2nd moments.
"""
function window_weights(M::Int, w)
    K = floor(Int, M * (1 + w)); k = collect(0:K); s = (k .- M) ./ (w * M)
    H(L) = (a = [abs(x) < L ? cos(π * x / (2L))^2 : 0.0 for x in s]; a ./ sum(a))
    H1 = H(1.0); Hh = H(0.5)
    m1 = sum(H1 .* s .^ 2); mh = sum(Hh .* s .^ 2)
    mh <= 0 && return k, H1
    return k, (m1 .* Hh .- mh .* H1) ./ (m1 - mh)
end

"""
One forward–backward substep. With `βd > 0` the momentum update uses the extrapolated
thicknesses h* = h + βd (h − hprev), i.e. η* = ηᵐ + βd (ηᵐ − ηᵐ⁻¹) (MPAS/WRF divergence
damping, ν_d = βd g H δτ). Returns (h, u, hprev_new).
"""
function fb_substep(G::NLGrid, h, u, hprev, gh, gu, δ, split, βd)
    he = βd == 0 ? h : h .+ βd .* (h .- hprev)
    u = u .+ δ .* (fast_u(G, he, u, split)' .+ gu)
    hn = h .+ δ .* (fast_h(G, h, u) .+ gh)
    return hn, u, h
end

"""Forward–backward to (1+w)T and return the window average centred at T = M δ."""
function fast_filtered(G::NLGrid, h, u, gh, gu, δ, M, split, w; βd = 0.0)
    k, a = window_weights(M, w)
    ah = zero(h); au = zero(u); hprev = h
    for n in 0:k[end]
        if n > 0
            h, u, hprev = fb_substep(G, h, u, hprev, gh, gu, δ, split, βd)
        end
        if a[n+1] != 0
            ah .+= a[n+1] .* h; au .+= a[n+1] .* u
        end
    end
    return ah, au
end

"""
One MIS step. `w > 0` replaces stage values by a 4th-order window average of the fast
trajectory (half-width w·d_iΔt, centred at the stage end); `filt_last = false` leaves the
final stage unfiltered (keeps the order of MIS4a). `βd > 0` adds divergence damping
(extrapolated η) to the forward–backward fast loop.
"""
function mis_step(G::NLGrid, h, u, Δt, tab::MISTableau, split, ns; w = 0.0, filt_last = true, βd = 0.0)
    α, β, γ = tab.α, tab.β, tab.γ
    d = vec(sum(β, dims = 2)); s = length(d)
    Yh = [h]; Yu = [u]; Fh = typeof(h)[]; Fu = typeof(u)[]
    for r in 1:s
        fh, fu = slow_rhs(G, Yh[r], Yu[r], split); push!(Fh, fh); push!(Fu, fu)
        Zh = copy(h); Zu = copy(u); gh = zero(h); gu = zero(u)
        for j in 1:r-1
            Zh .+= α[r, j] .* (Yh[j+1] .- h); Zu .+= α[r, j] .* (Yu[j+1] .- u)
            gh .+= (γ[r, j] / Δt) .* (Yh[j+1] .- h); gu .+= (γ[r, j] / Δt) .* (Yu[j+1] .- u)
        end
        for j in 1:r
            gh .+= β[r, j] .* Fh[j]; gu .+= β[r, j] .* Fu[j]
        end
        gh ./= d[r]; gu ./= d[r]
        M = max(1, ceil(Int, ns * abs(d[r]))); δ = d[r] * Δt / M
        if w > 0 && (filt_last || r < s) && M >= 4
            Zh, Zu = fast_filtered(G, Zh, Zu, gh, gu, δ, M, split, w; βd = βd)
        else
            hprev = Zh                                       # η⁻¹ = η⁰ at the start of the stage
            for _ in 1:M                                     # forward–backward
                Zh, Zu, hprev = fb_substep(G, Zh, Zu, hprev, gh, gu, δ, split, βd)
            end
        end
        push!(Yh, Zh); push!(Yu, Zu)
    end
    return Yh[end], Yu[end]
end

function rk4_step(G::NLGrid, h, u, Δt)
    k1 = full_rhs(G, h, u)
    k2 = full_rhs(G, h .+ Δt / 2 .* k1[1], u .+ Δt / 2 .* k1[2])
    k3 = full_rhs(G, h .+ Δt / 2 .* k2[1], u .+ Δt / 2 .* k2[2])
    k4 = full_rhs(G, h .+ Δt .* k3[1], u .+ Δt .* k3[2])
    return h .+ Δt / 6 .* (k1[1] .+ 2k2[1] .+ 2k3[1] .+ k4[1]),
           u .+ Δt / 6 .* (k1[2] .+ 2k2[2] .+ 2k3[2] .+ k4[2])
end

# ---- experiment ----
function reference(G::NLGrid, days; Δt = 15.0)
    h, u = initial(G); per = round(Int, 86400 / Δt)
    Hs = [copy(h)]; Us = [copy(u)]
    for n in 1:days*per
        h, u = rk4_step(G, h, u, Δt)
        if n % per == 0
            push!(Hs, copy(h)); push!(Us, copy(u))
        end
    end
    Hs, Us
end

"""Scheme variants: (label, tableau, window half-width w, filter final stage, divergence damping βd)."""
default_variants() = [
    ("RK3-WS",      TABS[1], 0.0, true,  0.0),
    ("MIS2",        TABS[2], 0.0, true,  0.0),
    ("MIS4a",       TABS[3], 0.0, true,  0.0),
    ("RK3-WS-F",    TABS[1], 0.5, true,  0.0),
    ("MIS4a-F",     TABS[3], 0.5, false, 0.0),
    ("RK3-WS-DD05", TABS[1], 0.0, true,  0.05),
    ("RK3-WS-DD10", TABS[1], 0.0, true,  0.10),
]

function run_nonlinear(; days = 30, Δts = (300.0, 600.0, 900.0, 1200.0, 1440.0), splits = (:zstar,), Cfast = 0.5,
                       model = NLModel(), variants = default_variants())
    G = NLGrid(model); c = wave_speeds(G)
    @printf("c0 = %.1f m/s, c1 = %.2f m/s\n", c[1], c[2])
    for tab in TABS
        @printf("  %-7s slow-only |R(i·0.5)|-1 = %+.1e, |R(i·1.0)|-1 = %+.1e\n", tab.name,
                abs(slow_only_R(tab, 0.5im)) - 1, abs(slow_only_R(tab, 1.0im)) - 1)
    end
    println("computing RK4 reference ..."); flush(stdout)
    Rh, Ru = reference(G, days)
    h0, u0 = initial(G)
    Ep0 = energy(G, h0, u0) - base_energy(G)
    Eref = [energy(G, a, b) for (a, b) in zip(Rh, Ru)]
    vol0 = vec(sum(h0, dims = 2))
    results = []
    for split in splits, Δt in Δts, (label, tab, w, fl, βd) in variants
        ns = ceil(Int, c[1] * Δt / (Cfast * G.dx))
        h, u = copy(h0), copy(u0); per = round(Int, 86400 / Δt)
        dE = [0.0]; einterf = [0.0]; blew = false; t0 = time()
        for n in 1:days*per
            h, u = mis_step(G, h, u, Δt, tab, split, ns; w = w, filt_last = fl, βd = βd)
            if n % per == 0
                j = n ÷ per + 1
                ee = interfaces(G, h); er = interfaces(G, Rh[j])
                push!(dE, (energy(G, h, u) - Eref[j]) / Ep0)
                push!(einterf, norm(ee[2:end, :] .- er[2:end, :]) / norm(er[2:end, :] .- G.erest))
                if !all(isfinite, h) || minimum(h) <= 0
                    blew = true; break
                end
            end
        end
        voldrift = maximum(abs.(vec(sum(h, dims = 2)) .- vol0)) / minimum(vol0)
        @printf("%-9s Δt=%4.0f %-7s (E-Eref)/Epert0=%+9.3g  err_interf=%8.3g  voldrift=%.1e  day=%2d%s  [%.0fs]\n",
                split, Δt, label, dE[end], einterf[end], voldrift, length(dE) - 1,
                blew ? "  BLOWUP" : "", time() - t0)
        push!(results, (; split, Δt, name = label, dE, einterf, blew))
    end
    results
end

end # module Nonlinear
