# MIS tableaux (Knoth & Wensch 2014, coefficients as in ClimaTimeSteppers.jl). Convention: row r ↔ paper stage r + 1,
#   β[r, m] multiplies f(Y_m), m = 1 … r (Y_1 = yⁿ);  α[r, m], γ[r, m] multiply (Y_{m+1} − yⁿ), m = 1 … r − 1.
# MIS stage i (Wensch, Knoth & Galant 2009):
#   Z_i(0) = yⁿ + Σ_j α_ij (Y_j − yⁿ),
#   Z_i'(τ) = (1/d_i) Σ_j [γ_ij/Δt (Y_j − yⁿ) + β_ij f(Y_j)] + g(Z_i),  τ ∈ [0, d_i Δt],  Y_i = Z_i(d_i Δt).

struct MISTableau
    name::String
    α::Matrix{Float64}
    β::Matrix{Float64}
    γ::Matrix{Float64}
end
dvec(t::MISTableau) = vec(sum(t.β, dims = 2))
nstages(t::MISTableau) = size(t.β, 1)

const WS_RK3 = MISTableau("RK3-WS", zeros(3, 3), diagm([1/3, 1/2, 1.0]), zeros(3, 3))

const MIS2 = MISTableau("MIS2",
    [0 0 0; 0.536946566710 0 0; 0.480892968551 0.500561163566 0],
    [0.126848494553 0 0; -0.784838278826 1.37442675268 0;
     -0.0456727081749 -0.00875082271190 0.524775788629],
    [0 0 0; 0.652465126004 0 0; -0.0732769849457 0.144902430420 0])

const MIS3C = MISTableau("MIS3C",
    [0 0 0; 0.589557277145 0 0; 0.544036601551 0.565511042564 0],
    [0.397525189225 0 0; -0.227036463644 0.624528794618 0;
     -0.00295238076840 -0.270971764284 0.671323159437],
    [0 0 0; 0.142798786398 0 0; -0.0428918957402 0.0202720980282 0])

const MIS4a = MISTableau("MIS4a",
    [0 0 0 0; 0.52349249922385610 0 0 0;
     1.1683374366893629 -0.75762080241712637 0 0;
     -0.036477233846797109 0.56936148730740477 0.47746263002599681 0],
    [0.38758444641450318 0 0 0; -0.025318448354142823 0.38668943087310403 0 0;
     0.20899983523553325 -0.45856648476371231 0.43423187573425748 0;
     -0.10048822195663100 -0.46186171956333327 0.83045062122462809 0.27014914900250392],
    [0 0 0 0; 0.13145089796226542 0 0 0;
     -0.36855857648747881 0.33159232636600550 0 0;
     -0.065767130537473045 0.040591093109036858 0.064902111640806712 0])

"""The tableaux of the layered-model runs."""
const TABS = [WS_RK3, MIS2, MIS4a]

"""
    chained(tab)

Chained (Knoth–Wolke) form of an MIS tableau: every fast integration starts at yⁿ (α = γ = 0), β the effective
Butcher matrix of the slow scheme (g = 0). Identical to the MIS scheme for g = 0, exact fast integration for f = 0.
"""
function chained(tab::MISTableau)
    s = size(tab.β, 1); A = zeros(s + 1, s + 1)
    for r in 1:s
        row = zeros(s + 1)
        for j in 1:r-1
            row .+= (tab.α[r, j] + tab.γ[r, j]) .* A[j+1, :]
        end
        row[1:r] .+= tab.β[r, 1:r]
        A[r+1, :] .= row
    end
    MISTableau(tab.name * "-chain", zeros(s, s), A[2:end, 1:end-1], zeros(s, s))
end

"""φ₁(z) = (eᶻ − 1)/z."""
φ1(z) = abs(z) < 1e-8 ? one(z) + z / 2 : expm1(z) / z

"""Single-step amplification of MIS for a purely fast oscillation y' = iω y (f = 0), ωΔt given."""
function fast_only_R(tab::MISTableau, ωΔt)
    d = dvec(tab); Y = ComplexF64[1]; λ = im * ωΔt
    for r in eachindex(d)
        z0 = 1 + sum((tab.α[r, m] * (Y[m+1] - 1) for m in 1:r-1); init = 0.0im)
        F = sum((tab.γ[r, m] * (Y[m+1] - 1) for m in 1:r-1); init = 0.0im) / d[r]
        push!(Y, exp(λ * d[r]) * z0 + d[r] * φ1(λ * d[r]) * F)
    end
    Y[end]
end

"""Amplification of the slow scheme alone (g = 0) for y' = z y/Δt."""
function slow_only_R(tab::MISTableau, z)
    d = dvec(tab); Y = ComplexF64[1]
    for r in eachindex(d)
        z0 = 1 + sum((tab.α[r, j] * (Y[j+1] - 1) for j in 1:r-1); init = 0.0im)
        F = (sum((tab.γ[r, j] * (Y[j+1] - 1) for j in 1:r-1); init = 0.0im) +
             sum(tab.β[r, j] * z * Y[j] for j in 1:r)) / d[r]
        push!(Y, z0 + d[r] * F)
    end
    Y[end]
end
