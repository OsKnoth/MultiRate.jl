"""
    MISOcean

MIS methods for the barotropic–baroclinic splitting of layered ocean models (paper: docs/mis_ocean/mis_ocean_split.tex).

Submodules:
  TwoLayer    Fourier stability analysis of MIS (RK3-WS, MIS2, MIS3C, MIS4a) for a linear 2-layer model; splits
              `:eigen`, `:depthavg`, `:zstar`; fast solver exact or forward–backward, divergence damping
              (`TwoLayer.run_stability()`, `TwoLayer.stability_map`)
  NLayer      20-layer linear model, periodic in x, MIS runs against the exact semi-discrete solution; splits
              `:depthavg`, `:zstar`, `:zstar_adv` (`NLayer.run_experiments()`)
  Nonlinear   nonlinear 10-layer isopycnal model with topography, flux-form z* split (exact layer volume
              conservation), MIS against an RK4 reference; window-filtered stages, divergence damping, chained
              (Knoth–Wolke) tableaux (`Nonlinear.run_nonlinear()`)

The tableaux (row r ↔ paper stage r + 1: β[r, m] multiplies f(Y_m), m = 1 … r, Y_1 = yⁿ; α[r, m], γ[r, m] multiply
Y_{m+1} − yⁿ) are shared. Checked against the NumPy reference port (test/misocean_python.jl).
"""
module MISOcean

using LinearAlgebra, Printf

include("tableaux.jl")
include("dft.jl")
include("two_layer.jl")
include("nlayer.jl")
include("nonlinear.jl")

export MISTableau, WS_RK3, MIS2, MIS3C, MIS4a, TABS, chained, TwoLayer, NLayer, Nonlinear

end # module
