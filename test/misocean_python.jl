# MultiRate.MISOcean against the verified NumPy port (MISOcean/python): two-layer amplification factors, N-layer
# linear MIS steps (all splits, exact and forward–backward fast solvers, divergence damping) and the exact solution,
# nonlinear isopycnal model (RK4, MIS, window-filtered stages, divergence damping, chained tableau).
#
#     python3 test/misocean_python_ref.py <MISOcean/python> <REF>        (NumPy, SciPy)
#     julia --project=. test/misocean_python.jl <REF>
using MultiRate, Printf, Test
const O = MultiRate.MISOcean
const TL, NL, NM = O.TwoLayer, O.NLayer, O.Nonlinear
ref = ARGS[1]
shapes = Dict(begin
    w = split(l); w[1] => Tuple(parse.(Int, w[2:end]))
end for l in eachline(joinpath(ref, "index.txt")))
"""Array `name` of the reference (C order of NumPy → Julia order)."""
function R(name)
    sz = shapes[name]
    a = Vector{Float64}(undef, prod(sz)); read!(joinpath(ref, name * ".bin"), a)
    length(sz) <= 1 ? a : permutedims(reshape(a, reverse(sz)), length(sz):-1:1)
end
rel(a, b) = maximum(abs, a .- b) / max(maximum(abs, b), 1e-300)
worst = Dict{String,Float64}()
check(group, name, a, b) = (d = rel(a, b); worst[group] = max(get(worst, group, 0.0), d); d)

@testset "MISOcean against the NumPy port" begin
    # ---------------------------------------------------------------- two-layer Fourier stability
    p = TL.Params()
    tabs = Dict("WS" => O.WS_RK3, "MIS2" => O.MIS2)
    for (spn, sp) in (("eigen", :eigen), ("depthavg", :depthavg), ("zstar", :zstar)), (fa, fast) in (("e", :exact), ("f", :fb))
        (sp === :eigen && fast === :fb) && continue
        for name in ("WS", "MIS2")
            ρ = [TL.max_growth(p, tabs[name], Δt; split = sp, fast, ns = ceil(Int, 198Δt / (0.5 * p.Δx)), nθ = 100)
                 for Δt in (600.0, 1200.0, 2400.0, 3600.0, 4800.0, 6000.0)]
            @test check("two-layer max|λ|", name, ρ, R("two_$(spn)_$(fa)_$name")) < 1e-9
        end
    end
    # ---------------------------------------------------------------- N-layer linear model
    G = NL.Grid(NL.Model())
    u0, z0 = NL.initial(G)
    @test check("N-layer speeds, energy, exact", "speeds", NL.wave_speeds(G), R("nl_speeds")) < 1e-10
    @test check("N-layer speeds, energy, exact", "energy", [NL.energy(G, u0, z0)], R("nl_energy0")) < 1e-12
    ue, ze = NL.exact_solution(G, u0, z0, [86400.0])
    @test check("N-layer speeds, energy, exact", "exact u", ue[1], R("nl_exact_u")) < 1e-8
    @test check("N-layer speeds, energy, exact", "exact z", ze[1], R("nl_exact_z")) < 1e-8
    Δt = 900.0; ns = ceil(Int, NL.wave_speeds(G)[1] * Δt / (0.5 * G.dx))
    for split in (:depthavg, :zstar, :zstar_adv), fast in (:exact, :fb), tab in O.TABS
        u, z = copy(u0), copy(z0)
        for _ in 1:4; u, z = NL.mis_step(G, u, z, Δt, tab, split; fast, ns); end
        @test check("N-layer MIS steps", "$split $fast $(tab.name)", u, R("nl_$(split)_$(fast)_$(tab.name)_u")) < 1e-9
        @test check("N-layer MIS steps", "$split $fast $(tab.name)", z, R("nl_$(split)_$(fast)_$(tab.name)_z")) < 1e-9
    end
    u, z = copy(u0), copy(z0)
    for _ in 1:4; u, z = NL.mis_step(G, u, z, Δt, O.WS_RK3, :zstar_adv; fast = :fb, ns, βd = 0.1); end
    @test check("N-layer MIS steps", "divergence damping", u, R("nl_dd_u")) < 1e-9
    @test check("N-layer MIS steps", "divergence damping", z, R("nl_dd_z")) < 1e-9
    # ---------------------------------------------------------------- nonlinear isopycnal model
    M = NM.NLGrid(NM.NLModel())
    h0, v0 = NM.initial(M)
    @test check("nonlinear speeds, energy, RK4", "speeds", NM.wave_speeds(M), R("nm_speeds")) < 1e-10
    @test check("nonlinear speeds, energy, RK4", "energy", [NM.energy(M, h0, v0)], R("nm_energy0")) < 1e-12
    h, v = copy(h0), copy(v0)
    for _ in 1:40; h, v = NM.rk4_step(M, h, v, 15.0); end
    @test check("nonlinear speeds, energy, RK4", "rk4 h", h, R("nm_rk4_h")) < 1e-12
    @test check("nonlinear speeds, energy, RK4", "rk4 u", v, R("nm_rk4_u")) < 1e-12
    Δt = 600.0; ns = ceil(Int, NM.wave_speeds(M)[1] * Δt / (0.5 * M.dx))
    runs = [("RK3-WS", O.WS_RK3, (;)), ("MIS2", O.MIS2, (;)), ("MIS4a", O.MIS4a, (;)), ("RK3-WS-F", O.WS_RK3, (; w = 0.5)),
            ("MIS4a-F", O.MIS4a, (; w = 0.5, filt_last = false)), ("RK3-WS-DD10", O.WS_RK3, (; βd = 0.1)),
            ("MIS2-chain", O.chained(O.MIS2), (;))]
    for (name, tab, kw) in runs
        h, v = copy(h0), copy(v0)
        for _ in 1:3; h, v = NM.mis_step(M, h, v, Δt, tab, :zstar, ns; kw...); end
        @test check("nonlinear MIS steps", name, h, R("nm_$(name)_h")) < 1e-11
        @test check("nonlinear MIS steps", name, v, R("nm_$(name)_u")) < 1e-11
    end
    h, v = copy(h0), copy(v0)
    for _ in 1:3; h, v = NM.mis_step(M, h, v, Δt, O.WS_RK3, :zstar_adv, ns); end
    @test check("nonlinear MIS steps", "zstar_adv", h, R("nm_zstar_adv_h")) < 1e-11
    @test check("nonlinear MIS steps", "zstar_adv", v, R("nm_zstar_adv_u")) < 1e-11
end
for (g, d) in sort(collect(worst))
    @printf("%-32s max relative difference to NumPy %.1e\n", g, d)
end
