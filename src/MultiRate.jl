"""
    MultiRate

Split-explicit time integration of the compressible Euler equations with gravity in
potential-temperature form, with two spatial discretizations sharing the time steppers.

Submodules (load with e.g. `using MultiRate.Euler2D`):
  Common              gas, pressure, reference atmospheres
  TimeStepping        MIS / WS-RK3 split-explicit stepper, fast integrators (:imex, :hevi,
                      :verlet, :fb, :wrf), RK4 reference; interface for the discretizations
  LinearAnalysis      amplification matrices of MIS steps for linear test problems (Fourier modes)
  DGSEM:
    Euler2D           2D x–z DGSEM with terrain, matrix-free fast operator, HEVI column solver,
                      DGPressureModel (pressure as additional variable, column solve by LU or static condensation)
  FV:
    FV2D              WRF-style finite volumes on an Arakawa C-grid (flat)
    FV3D              3D C-grid finite volumes, flat or cut cells, frozen split (src/FV3D)
  Buildings           cut-cell geometry of buildings from CityGML LoD1/LoD2 via an intermediate level set (src/Buildings)
  MIS                 construction of MIS methods with polynomial coupling: order conditions
                      (bicoloured B-series), 1D acoustic-advection test for FV and DG (src/MIS)
  MISOcean            MIS for the barotropic–baroclinic splitting of layered ocean models: 2-layer Fourier
                      stability, N-layer linear runs, nonlinear isopycnal model (src/MISOcean, docs/mis_ocean)
"""
module MultiRate

include("Common/Common.jl")
include("TimeStepping/TimeStepping.jl")
include("LinearAnalysis/LinearAnalysis.jl")
include("DGSEM/Euler2D/Euler2D.jl")
include("FV/FV2D.jl")
include("FV3D/FV3D.jl")
include("FV3DKA/FV3DKA.jl")
include("Buildings/Buildings.jl")
include("MIS/MIS.jl")
include("MISOcean/MISOcean.jl")

export Common, TimeStepping, LinearAnalysis, Euler2D, FV2D, FV3D, FV3DKA, Buildings, MIS, MISOcean

end # module
