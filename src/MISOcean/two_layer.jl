module TwoLayer
# Fourier stability analysis of MIS for the barotropic–baroclinic splitting of a linear 2-layer ocean (from
# MISOcean/julia/mis_ocean_stability.jl).
using LinearAlgebra, Printf
using ..MISOcean: MISTableau, WS_RK3, MIS2, MIS3C, MIS4a, dvec, nstages

# =============================================================================
#  Linear stability of MIS (multirate infinitesimal step) methods applied to the
#  barotropic–baroclinic splitting of a linearized 2-layer ocean (x–z slice).
#
#  Model (Boussinesq, hydrostatic, flat bottom, background flow U, no rotation):
#     ∂t u1 = -U ∂x u1 - g ∂x η
#     ∂t u2 = -U ∂x u2 - g ∂x η - g′ ∂x ζ
#     ∂t η  = -U ∂x η  - ∂x (H1 u1 + H2 u2)          (= -H ∂x ū)
#     ∂t ζ  = -U ∂x ζ  - H2 ∂x u2                      (interface displacement)
#  State y = [u1, u2, η, ζ].  Fourier ansatz e^{ikx}, Δx = grid spacing.
#
#  Splitting y' = f(y) + g(y):
#    :depthavg  – what ocean models do: fast = depth-averaged momentum + η
#                 (g ∂x η in both layers, -H ∂x ū in η); everything else slow.
#    :zstar     – like :depthavg, but the barotropic part of the interface motion
#                 (ζ_t ∋ −(H2/H) ∂x(Hū), i.e. interfaces stretched with η as in
#                 z*/layer models) is also moved into the fast system.
#    :eigen     – reference: fast = projection onto the exact external mode.
#
#  MIS stage i (Wensch, Knoth & Galant 2009; Knoth & Wensch 2014):
#     Z_i(0)  = yⁿ + Σ_j α_ij (Y_j − yⁿ)
#     Z_i'(τ) = (1/d_i) Σ_j [ γ_ij/Δt (Y_j − yⁿ) + β_ij f(Y_j) ]  + g(Z_i),
#               τ ∈ [0, d_i Δt],  slow forcing frozen
#     Y_i     = Z_i(d_i Δt)
# =============================================================================


# -----------------------------------------------------------------------------
# Physical / numerical parameters
# -----------------------------------------------------------------------------
Base.@kwdef struct Params
    g::Float64   = 9.81
    gp::Float64  = 0.01      # reduced gravity g′ = gΔρ/ρ₀
    H1::Float64  = 500.0
    H2::Float64  = 3500.0
    U::Float64   = 0.5       # background flow [m/s]
    Δx::Float64  = 10e3
    adv::Symbol  = :upwind3  # :centered2 or :upwind3 (WS-type advection)
end

# Spatial symbols (θ = kΔx). Gravity terms on a staggered C-grid.
dgrav(θ, Δx) = 2im * sin(θ / 2) / Δx
function dadv(θ, Δx, adv)
    adv === :centered2 && return 1im * sin(θ) / Δx
    # 3rd-order upwind (U > 0): (2u_{i+1} + 3u_i − 6u_{i−1} + u_{i−2}) / 6Δx
    adv === :upwind3 && return (2cis(θ) + 3 - 6cis(-θ) + cis(-2θ)) / (6Δx)
    error("unknown advection scheme $adv")
end

# Wave matrix W (U = 0) and advection matrix A, both acting on [u1,u2,η,ζ]
function operators(p::Params, θ)
    Dg = dgrav(θ, p.Δx); Da = dadv(θ, p.Δx, p.adv)
    W = ComplexF64[
        0          0          -p.g*Dg   0
        0          0          -p.g*Dg   -p.gp*Dg
        -p.H1*Dg   -p.H2*Dg   0         0
        0          -p.H2*Dg   0         0 ]
    A = -p.U * Da * Matrix{ComplexF64}(I, 4, 4)
    return W, A
end

"""Return (S, G): slow and fast 4×4 matrices for a given splitting."""
function split_ops(p::Params, θ, split::Symbol)
    W, A = operators(p, θ)
    if split === :depthavg || split === :zstar
        Dg = dgrav(θ, p.Δx)
        G = zeros(ComplexF64, 4, 4)
        G[1, 3] = -p.g * Dg
        G[2, 3] = -p.g * Dg
        G[3, 1] = -p.H1 * Dg
        G[3, 2] = -p.H2 * Dg
        if split === :zstar
            H = p.H1 + p.H2
            G[4, 1] = -(p.H2 / H) * p.H1 * Dg
            G[4, 2] = -(p.H2 / H) * p.H2 * Dg
        end
    elseif split === :eigen
        λ, V = eigen(W)
        mask = abs.(λ) .> 0.5 * maximum(abs.(λ))     # the two external-mode eigenvalues
        G = V * Diagonal(λ .* mask) / V
    else
        error("unknown split $split")
    end
    return W + A - G, G
end

# -----------------------------------------------------------------------------
# Fast propagators over τ ∈ [0,T] with frozen forcing F:  Z(T) = P Z0 + Q F
# -----------------------------------------------------------------------------
"""Exact integration: P = e^{TG}, Q = T φ₁(TG) via an augmented exponential."""
function fast_exact(G, T; kwargs...)
    n = size(G, 1)
    M = zeros(ComplexF64, 2n, 2n)
    M[1:n, 1:n] = T * G
    M[1:n, n+1:2n] = T * I(n)
    E = exp(M)
    return E[1:n, 1:n], E[1:n, n+1:2n]
end

"""
Forward–backward substepping (as in split-explicit ocean codes), M substeps:
   momentum rows (1,2) with old η, then η and ζ rows with the new u.
Valid for split = :depthavg and :zstar.

`βd > 0`: divergence damping as in MPAS/WRF – the pressure gradient uses the extrapolated
η* = ηᵐ + βd (ηᵐ − ηᵐ⁻¹) (η⁻¹ = η⁰ at the start of every stage); equivalent to
ν_d ∂x(∂x ū) with ν_d = βd g H δτ.
"""
function fast_fb(G, T; M::Int, βd = 0.0)
    n = size(G, 1)
    δ = T / M
    Gu = copy(G); Gu[3:4, :] .= 0         # momentum rows only
    Gη = G - Gu                           # η (and ζ) rows
    Du = Diagonal(ComplexF64[1, 1, 0, 0])
    Dη = Diagonal(ComplexF64[0, 0, 1, 1])
    # Z(τ) = P Z0 + Q F ; Ep, Eq: the same maps for η at the previous substep
    P = Matrix{ComplexF64}(I, n, n); Q = zeros(ComplexF64, n, n)
    Ep = P[3, :]; Eq = Q[3, :]
    for _ in 1:M
        Xp = copy(P); Xq = copy(Q)                       # state with extrapolated η
        Xp[3, :] .= P[3, :] .+ βd .* (P[3, :] .- Ep)
        Xq[3, :] .= Q[3, :] .+ βd .* (Q[3, :] .- Eq)
        Ep = P[3, :]; Eq = Q[3, :]
        P = P + δ * (Gu * Xp);  Q = Q + δ * (Gu * Xq + Du)   # forward: momentum
        P = P + δ * (Gη * P);   Q = Q + δ * (Gη * Q + Dη)    # backward: η, ζ with new u
    end
    return P, Q
end

# -----------------------------------------------------------------------------
# MIS amplification matrix
# -----------------------------------------------------------------------------
"""
    amplification(tab, S, G, Δt; fast=:exact, ns=1)

`ns` = number of fast substeps per full Δt (stage i uses ceil(ns·d_i) substeps).
"""
function amplification(tab::MISTableau, S, G, Δt; fast::Symbol = :exact, ns::Int = 1, βd = 0.0)
    n = size(S, 1); s = nstages(tab); d = dvec(tab)
    Id = Matrix{ComplexF64}(I, n, n)
    Y = Vector{Matrix{ComplexF64}}(undef, s + 1)
    Y[1] = Id
    for r in 1:s
        Z0 = copy(Id)
        F = zeros(ComplexF64, n, n)
        for m in 1:r-1
            ΔY = Y[m+1] - Id
            Z0 .+= tab.α[r, m] .* ΔY
            F .+= (tab.γ[r, m] / Δt) .* ΔY
        end
        for m in 1:r
            F .+= tab.β[r, m] .* (S * Y[m])
        end
        F ./= d[r]
        T = d[r] * Δt
        P, Q = fast === :exact ? fast_exact(G, T) :
               fast_fb(G, T; M = max(1, ceil(Int, ns * abs(d[r]))), βd = βd)
        Y[r+1] = P * Z0 + Q * F
    end
    return Y[end]
end

"""Maximum spectral radius over wavenumbers θ = kΔx ∈ (0, π]."""
function max_growth(p::Params, tab::MISTableau, Δt; split = :depthavg,
                    fast = :exact, ns = 1, nθ = 200, βd = 0.0)
    ρmax = 0.0
    for θ in range(π / nθ, π, length = nθ)
        S, G = split_ops(p, θ, split)
        R = amplification(tab, S, G, Δt; fast = fast, ns = ns, βd = βd)
        ρmax = max(ρmax, maximum(abs, eigvals(R)))
    end
    return ρmax
end

"""External and internal gravity-wave speeds (from the U = 0 wave operator)."""
function wave_speeds(p::Params)
    W, _ = operators(p, 1e-6)
    c = sort(abs.(eigvals(W)) ./ abs(dgrav(1e-6, p.Δx)), rev = true)
    return c[1], c[3]
end

# -----------------------------------------------------------------------------
# Example run
# -----------------------------------------------------------------------------
"""Tables of the maximal amplification over the wavenumbers (splits, fast solvers, tableaux, Δt)."""
function run_stability()
    p = Params()
    c0, c1 = wave_speeds(p)
    @printf("c0 (external) = %.1f m/s,  c1 (internal) = %.3f m/s\n\n", c0, c1)

    Cfast = 0.5                                  # c0 δτ / Δx for FB substeps
    tabs = (WS_RK3, MIS2, MIS3C, MIS4a)
    Δts  = [600.0, 1200.0, 2400.0, 3600.0, 4800.0, 6000.0]

    for (split, fast) in ((:eigen, :exact), (:depthavg, :exact), (:depthavg, :fb),
                          (:zstar, :exact), (:zstar, :fb))
        println("split = $split, fast integrator = $fast   (max |λ| over θ)")
        @printf("%-26s", "Δt [s] →")
        foreach(Δt -> @printf("%9.0f", Δt), Δts); println()
        @printf("%-26s", "c1Δt/Δx")
        foreach(Δt -> @printf("%9.3f", c1 * Δt / p.Δx), Δts); println()
        for tab in tabs
            @printf("%-26s", tab.name)
            for Δt in Δts
                ns = ceil(Int, c0 * Δt / (Cfast * p.Δx))
                ρ = max_growth(p, tab, Δt; split = split, fast = fast, ns = ns)
                @printf("%9.4f", ρ)
            end
            println()
        end
        println()
    end

    # divergence damping (extrapolated η) in the forward–backward fast loop
    for split in (:depthavg, :zstar), βd in (0.0, 0.05, 0.1, 0.2)
        @printf("split = %s, fast = fb, βd = %.2f\n", split, βd)
        @printf("%-26s", WS_RK3.name)
        for Δt in Δts
            ns = ceil(Int, c0 * Δt / (Cfast * p.Δx))
            @printf("%9.4f", max_growth(p, WS_RK3, Δt; split = split, fast = :fb, ns = ns, βd = βd))
        end
        println()
    end
end

"""
2-D stability map over (advective Courant U Δt/Δx, internal-wave Courant c1 Δt/Δx).
Returns (Cu, Cg, ρ). Plot e.g. with
    using Plots; Cu, Cg, ρ = stability_map(MIS2); contour(Cu, Cg, ρ', levels=[1.0, 1.01, 1.1])
"""
function stability_map(tab::MISTableau; split = :depthavg, fast = :exact,
                       Cfast = 0.5, Δt = 1800.0, n = 40, base = Params(), βd = 0.0)
    c0, c1 = wave_speeds(base)
    Cu = range(0.0, 1.5, length = n)                   # U Δt / Δx
    Cg = range(0.05, 2.0, length = n)                  # c1 Δt / Δx
    ρ = zeros(n, n)
    ns = ceil(Int, c0 * Δt / (Cfast * base.Δx))
    for (i, cu) in enumerate(Cu), (j, cg) in enumerate(Cg)
        Δx = c1 * Δt / cg
        p = Params(base; U = cu * Δx / Δt, Δx = Δx)
        nsij = ceil(Int, c0 * Δt / (Cfast * Δx))
        ρ[i, j] = max_growth(p, tab, Δt; split = split, fast = fast, ns = nsij, nθ = 60, βd = βd)
    end
    return Cu, Cg, ρ
end

# keyword-copy constructor for Params
function Params(p::Params; kw...)
    old = NamedTuple{fieldnames(Params)}(Tuple(getfield(p, f) for f in fieldnames(Params)))
    return Params(; merge(old, values(kw))...)
end

end # module TwoLayer
