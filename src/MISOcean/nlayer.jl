module NLayer
# N-layer linear ocean with MIS against the exact semi-discrete solution (from MISOcean/julia/mis_nlayer.jl).
using LinearAlgebra, Printf
using ..MISOcean: MISTableau, TABS, φ1, fast_only_R, rfft, irfft

# =============================================================================
#  N-layer linear ocean (x–z slice, periodic in x) integrated with MIS methods
#  (Wensch, Knoth & Galant 2009; Knoth & Wensch 2014) using a barotropic–baroclinic
#  split with frozen slow tendencies. The reference is the exact solution of the
#  semi-discrete system (eigendecomposition per Fourier mode).
#
#  Model: layers k = 1..N (top→bottom), thickness H_k, C-grid
#     u_k at faces i+½, interface displacements z[1,:] = η (surface),
#     z[m+1,:] = ζ_m (interface below layer m), m = 1..N-1, at centres.
#     ∂t u_k = -U ∂x u_k - ∂x p_k,     p_k = g η + Σ_{m<k} g′_m ζ_m
#     ∂t ζ_m = -U ∂x ζ_m - ∂x Σ_{j>m} H_j u_j          (ζ_0 = η: sum over all j)
#  Advection: 3rd-order upwind (U > 0).
#
#  Splittings (fast part g):
#     :depthavg  – ∂t ū = -g∂xη,  ∂t η = -H∂x ū                       (naive)
#     :zstar     – + interfaces follow the barotropic motion: ∂t ζ_m ∋ (D_m/H)∂tη
#     :zstar_adv – + advection of ū and η is also in the fast system   (recommended)
#  Fast integrators: :fb (forward–backward substeps) or :exact (spectral, closed form).
#
#  rfft/irfft: MISOcean dft.jl (no FFTW). Plots is optional (see plot_results).
# =============================================================================


# ----------------------------------------------------------------------------- setup
Base.@kwdef struct Model
    g::Float64 = 9.81
    N::Int = 20
    Htot::Float64 = 4000.0
    L::Float64 = 1000e3
    nx::Int = 200
    U::Float64 = 0.2
    N0::Float64 = 5e-3          # surface buoyancy frequency [1/s]
    dN::Float64 = 1000.0        # e-folding depth of N² [m]
end

struct Grid
    m::Model
    H::Vector{Float64}          # layer thicknesses
    gp::Vector{Float64}         # reduced gravities g′_m, m = 1..N-1
    D::Vector{Float64}          # depth below interface: D[1] = Htot (surface), D[m+1] below ζ_m
    zint::Vector{Float64}       # interface depths (negative)
    dx::Float64
    x::Vector{Float64}
    θ::Vector{Float64}          # kΔx for rfft modes
    sg::Vector{ComplexF64}      # symbol of grad (centres → faces)
    sd::Vector{ComplexF64}      # symbol of div  (faces → centres)
    sa::Vector{ComplexF64}      # symbol of advection operator -U∂x (upwind3)
end

function Grid(m::Model)
    H = fill(m.Htot / m.N, m.N)
    zint = -cumsum(H)[1:end-1]
    gp = (m.N0^2 .* exp.(zint ./ m.dN) .+ 1e-7) .* (m.Htot / m.N)
    D = [m.Htot; [sum(H[k+1:end]) for k in 1:m.N-1]]
    dx = m.L / m.nx
    x = ((0:m.nx-1) .+ 0.5) .* dx
    θ = 2π .* (0:m.nx÷2) ./ m.nx
    sg = (cis.(θ) .- 1) ./ dx
    sd = (1 .- cis.(-θ)) ./ dx
    sa = -m.U .* (2cis.(θ) .+ 3 .- 6cis.(-θ) .+ cis.(-2θ)) ./ (6dx)
    Grid(m, H, gp, D, zint, dx, collect(x), collect(θ), sg, sd, sa)
end

# ----------------------------------------------------------------------------- operators
# Arrays are (layer, x). sh(f, s) = f shifted so that sh(f,-1)[i] = f[i+1] (periodic).
sh(f::AbstractMatrix, s) = circshift(f, (0, s))
sh(f::AbstractVector, s) = circshift(f, s)

advect(G::Grid, f) = -G.m.U .* (2sh(f, -1) .+ 3f .- 6sh(f, 1) .+ sh(f, 2)) ./ (6G.dx)
grad(G::Grid, p) = (sh(p, -1) .- p) ./ G.dx
divg(G::Grid, F) = (F .- sh(F, 1)) ./ G.dx

function pressure(G::Grid, z)
    p = similar(z)
    p[1, :] .= G.m.g .* z[1, :]
    for k in 2:G.m.N
        p[k, :] .= p[k-1, :] .+ G.gp[k-1] .* z[k, :]
    end
    p
end

ubar(G::Grid, u) = vec(sum(G.H .* u, dims = 1)) ./ G.m.Htot

function full_rhs(G::Grid, u, z)
    T = reverse(cumsum(reverse(G.H .* u, dims = 1), dims = 1), dims = 1)  # T_m = Σ_{j≥m} H_j u_j
    return advect(G, u) .- grad(G, pressure(G, z)), advect(G, z) .- divg(G, T)
end

"""Fast tendency: (du, dz) with du a vector (same increment for all layers)."""
function fast_parts(G::Grid, u, z, split::Symbol)
    ub = ubar(G, u); η = z[1, :]
    du = -G.m.g .* grad(G, η)
    dη = -G.m.Htot .* divg(G, ub)
    if split === :zstar_adv
        du .+= advect(G, ub); dη .+= advect(G, η)
    end
    dz = zero(z); dz[1, :] .= dη
    if split === :zstar || split === :zstar_adv
        dz[2:end, :] .= (G.D[2:end] ./ G.m.Htot) .* dη'
    end
    return du, dz
end

function slow_rhs(G::Grid, u, z, split)
    fu, fz = full_rhs(G, u, z); du, dz = fast_parts(G, u, z, split)
    return fu .- du', fz .- dz
end

# ----------------------------------------------------------------------------- fast solvers
"""
Exact solution of  d/dτ (u,z) = g(u,z) + F  (F frozen) over [0,τ], per Fourier mode.
The barotropic 2×2 system  A = s I + [0 A12; A21 0]  has eigenvalues s ± w.
"""
function fast_exact(G::Grid, u, z, Fu, Fz, τ, split)
    m = G.m
    ub = ubar(G, u); Fub = ubar(G, Fu)
    a = rfft(ub); e = rfft(z[1, :]); fa = rfft(Fub); fe = rfft(Fz[1, :])
    a1 = similar(a); e1 = similar(e)
    for j in eachindex(a)
        A12 = -m.g * G.sg[j]; A21 = -m.Htot * G.sd[j]
        s = split === :zstar_adv ? G.sa[j] : 0.0im
        w = sqrt(complex(A12 * A21))
        if abs(w * τ) < 1e-8                          # k = 0 mode
            C = exp(s * τ); S = τ * exp(s * τ); C1 = τ * φ1(s * τ); S1 = τ^2 / 2
        else
            Ep, Em = exp((s + w) * τ), exp((s - w) * τ)
            Ip, Im = τ * φ1((s + w) * τ), τ * φ1((s - w) * τ)
            C = (Ep + Em) / 2; S = (Ep - Em) / (2w)        # e^{τA}   = C I + S A0
            C1 = (Ip + Im) / 2; S1 = (Ip - Im) / (2w)      # ∫e^{σA}  = C1 I + S1 A0
        end
        a1[j] = C * a[j] + S * A12 * e[j] + C1 * fa[j] + S1 * A12 * fe[j]
        e1[j] = C * e[j] + S * A21 * a[j] + C1 * fe[j] + S1 * A21 * fa[j]
    end
    ubn = irfft(a1, m.nx); ηn = irfft(e1, m.nx)
    un = u .+ τ .* Fu .+ (ubn .- ub .- τ .* Fub)'
    zn = z .+ τ .* Fz
    zn[1, :] .= ηn
    if split === :zstar || split === :zstar_adv
        zn[2:end, :] .+= (G.D[2:end] ./ m.Htot) .* (ηn .- z[1, :] .- τ .* Fz[1, :])'
    end
    return un, zn
end

"""
Forward–backward substeps: momentum with old η, then η/ζ with new u.
`βd > 0`: divergence damping (MPAS/WRF style) – the momentum update uses the extrapolated
η* = ηᵐ + βd (ηᵐ − ηᵐ⁻¹), η⁻¹ = η⁰ at the start of every stage (ν_d = βd g H δτ).
"""
function fast_fb(G::Grid, u, z, Fu, Fz, τ, split; M::Int, βd = 0.0)
    δ = τ / M
    ηprev = z[1, :]
    for _ in 1:M
        ze = z
        if βd != 0
            ze = copy(z); ze[1, :] .= z[1, :] .+ βd .* (z[1, :] .- ηprev)
        end
        ηprev = z[1, :]
        du, _ = fast_parts(G, u, ze, split); u = u .+ δ .* (du' .+ Fu)
        _, dz = fast_parts(G, u, z, split);  z = z .+ δ .* (dz .+ Fz)
    end
    return u, z
end

# ----------------------------------------------------------------------------- MIS
function mis_step(G::Grid, u, z, Δt, tab::MISTableau, split; fast = :fb, ns = 1, βd = 0.0)
    α, β, γ = tab.α, tab.β, tab.γ
    d = vec(sum(β, dims = 2)); s = length(d)
    Yu = [u]; Yz = [z]; Fu = typeof(u)[]; Fz = typeof(z)[]
    for r in 1:s
        fu, fz = slow_rhs(G, Yu[r], Yz[r], split); push!(Fu, fu); push!(Fz, fz)
        Zu = copy(u); Zz = copy(z); gu = zero(u); gz = zero(z)
        for m in 1:r-1
            Zu .+= α[r, m] .* (Yu[m+1] .- u); Zz .+= α[r, m] .* (Yz[m+1] .- z)
            gu .+= (γ[r, m] / Δt) .* (Yu[m+1] .- u); gz .+= (γ[r, m] / Δt) .* (Yz[m+1] .- z)
        end
        for m in 1:r
            gu .+= β[r, m] .* Fu[m]; gz .+= β[r, m] .* Fz[m]
        end
        gu ./= d[r]; gz ./= d[r]
        τ = d[r] * Δt
        if fast === :exact
            Zu, Zz = fast_exact(G, Zu, Zz, gu, gz, τ, split)
        else
            Zu, Zz = fast_fb(G, Zu, Zz, gu, gz, τ, split; M = max(1, ceil(Int, ns * abs(d[r]))), βd = βd)
        end
        push!(Yu, Zu); push!(Yz, Zz)
    end
    return Yu[end], Yz[end]
end

# ----------------------------------------------------------------------------- reference & diagnostics
function coupling_matrices(G::Grid)
    N = G.m.N
    P = zeros(N, N); P[:, 1] .= G.m.g
    for k in 2:N, m in 1:k-1
        P[k, m+1] = G.gp[m]
    end
    Tm = [j >= m ? G.H[j] : 0.0 for m in 1:N, j in 1:N]
    return P, Tm
end

"""Exact solution of the semi-discrete system at the times in `ts` (eigendecomposition per mode)."""
function exact_solution(G::Grid, u0, z0, ts)
    N = G.m.N; P, Tm = coupling_matrices(G)
    U0 = rfft(u0, 2); Z0 = rfft(z0, 2)
    Uo = [similar(U0) for _ in ts]; Zo = [similar(Z0) for _ in ts]
    for j in eachindex(G.θ)
        A = zeros(ComplexF64, 2N, 2N)
        A[1:N, 1:N] = G.sa[j] * I(N); A[N+1:end, N+1:end] = G.sa[j] * I(N)
        A[1:N, N+1:end] = -G.sg[j] .* P
        A[N+1:end, 1:N] = -G.sd[j] .* Tm
        λ, V = eigen(A); c = V \ [U0[:, j]; Z0[:, j]]
        for (it, t) in enumerate(ts)
            v = V * (exp.(t .* λ) .* c)
            Uo[it][:, j] = v[1:N]; Zo[it][:, j] = v[N+1:end]
        end
    end
    return [irfft(U, G.m.nx, 2) for U in Uo], [irfft(Z, G.m.nx, 2) for Z in Zo]
end

energy(G::Grid, u, z) = (0.5sum(G.H .* u .^ 2) + 0.5G.m.g * sum(z[1, :] .^ 2) +
                         0.5sum(G.gp .* z[2:end, :] .^ 2)) * G.dx

"""Baroclinic part of interface displacement (remove barotropic stretching)."""
baroclinic(G::Grid, z) = z[2:end, :] .- (G.D[2:end] ./ G.m.Htot) .* z[1, :]'

function wave_speeds(G::Grid)
    P, Tm = coupling_matrices(G)
    sqrt.(sort(real.(eigvals(P * Tm)), rev = true))
end

function initial(G::Grid)
    m = G.m
    u0 = zeros(m.N, m.nx); z0 = zeros(m.N, m.nx)
    z0[1, :] .= 0.5 .* exp.(-((G.x .- m.L / 4) ./ 50e3) .^ 2)                       # barotropic bump
    z0[2:end, :] .= 20 .* sin.(π .* (-G.zint) ./ m.Htot) .*
                    exp.(-((G.x' .- m.L / 2) ./ 50e3) .^ 2)                           # baroclinic bump
    return u0, z0
end

# ----------------------------------------------------------------------------- experiment
function run_experiments(; days = 60, Δts = (300.0, 450.0, 900.0), splits = (:depthavg, :zstar_adv),
             fasts = (:exact, :fb), Cfast = 0.5, model = Model(), βds = (0.0,), tabs = TABS)
    # βds: divergence-damping coefficients for the forward–backward fast loop (ignored for :exact)
    # note: Δt must divide one day (86400 s), otherwise the daily comparison with the exact solution is misaligned
    G = Grid(model)
    c = wave_speeds(G)
    @printf("c0 = %.1f m/s, c1 = %.3f m/s, c2 = %.3f m/s\n", c[1], c[2], c[3])
    for tab in TABS
        ρ = maximum(abs(fast_only_R(tab, w)) for w in range(0.01, 80, length = 8000))
        @printf("  %-7s max|R(iωΔt)| for f=0, ωΔt ≤ 80: %.3f\n", tab.name, ρ)
    end
    u0, z0 = initial(G)
    ts = (0:days) .* 86400.0
    _, zex = exact_solution(G, u0, z0, ts)
    @printf("exact E(%d d)/E0 = %.4f\n\n", days, energy(G, exact_solution(G, u0, z0, [ts[end]])[1][1], zex[end]) / energy(G, u0, z0))
    results = []
    for split in splits, fast in fasts, Δt in Δts, βd in βds, tab in tabs
        (fast === :exact && βd != 0) && continue
        ns = ceil(Int, c[1] * Δt / (Cfast * G.dx))
        nsteps = round(Int, days * 86400 / Δt); per = round(Int, 86400 / Δt)
        u, z = copy(u0), copy(z0)
        E = [energy(G, u, z)]; ebc = [0.0]; blew = false
        t0 = time()
        for n in 1:nsteps
            u, z = mis_step(G, u, z, Δt, tab, split; fast = fast, ns = ns, βd = βd)
            if n % per == 0
                j = n ÷ per + 1
                push!(E, energy(G, u, z))
                bce = baroclinic(G, zex[j])
                push!(ebc, norm(baroclinic(G, z) .- bce) / norm(bce))
                if !isfinite(E[end]) || E[end] > 1e3E[1]
                    blew = true; break
                end
            end
        end
        @printf("%-9s %-5s Δt=%5.0f %-7s βd=%.2f c1Δt/Δx=%.2f  E/E0=%9.4g  err_bc=%9.3g  day=%2d%s  [%.0fs]\n",
                split, fast, Δt, tab.name, βd, c[2] * Δt / G.dx, E[end] / E[1], ebc[end],
                length(E) - 1, blew ? "  BLOWUP" : "", time() - t0)
        push!(results, (; split, fast, Δt, βd, name = tab.name, E, ebc, blew))
    end
    return results
end

"""Optional: `using Plots; plot_results(run_experiments())`."""
function plot_results(results)
    p1 = Main.plot(title = "energy E/E0", xlabel = "day", legend = :outerright)
    p2 = Main.plot(title = "baroclinic rel. error", xlabel = "day", yscale = :log10, legend = false)
    for r in results
        r.blew && continue
        lbl = "$(r.name) $(r.split) $(r.fast) Δt=$(Int(r.Δt))"
        Main.plot!(p1, 0:length(r.E)-1, r.E ./ r.E[1], label = lbl)
        Main.plot!(p2, 1:length(r.ebc)-1, r.ebc[2:end] .+ 1e-12)
    end
    Main.plot(p1, p2, layout = (2, 1), size = (1000, 800))
end

end # module NLayer
