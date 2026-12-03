"""
VTK output of FV3D states for ParaView (WriteVTK.jl): `FV3D.write_vtk` (rectilinear grid with cell data) and
`FV3D.vtk_collection` (time series .pvd).
"""
module MultiRateWriteVTKExt

using WriteVTK
using MultiRate.FV3D: Grid3D, cell_fields
import MultiRate.FV3D: write_vtk, vtk_collection

vtk_collection(name::AbstractString) = paraview_collection(name)

function write_vtk(file::AbstractString, g::Grid3D, q; open::Bool = false, zs = nothing, time = nothing, collection = nothing)
    F = cell_fields(g, q; open)
    x = collect(range(0.0, g.nx * g.dx; length = g.nx + 1)); y = collect(range(0.0, g.ny * g.dy; length = g.ny + 1))
    z = collect(g.zf)
    out = vtk_grid(file, x, y, z; compress = true) do vtk
        vtk["u", VTKCellData()] = F.u; vtk["v", VTKCellData()] = F.v; vtk["w", VTKCellData()] = F.w
        vtk["speed", VTKCellData()] = F.speed; vtk["theta", VTKCellData()] = F.θ; vtk["rho", VTKCellData()] = F.ρ
        vtk["Vf", VTKCellData()] = F.Vf
        vtk["velocity", VTKCellData()] = (F.u, F.v, F.w)
        if zs !== nothing
            vtk["zagl", VTKCellData()] = [g.zc[k] - zs((i - 0.5) * g.dx, (j - 0.5) * g.dy) for i in 1:g.nx, j in 1:g.ny, k in 1:g.nz]
        end
        if collection !== nothing
            collection[time === nothing ? length(collection.timeSteps) : time] = vtk
        end
    end
    return out
end

end # module
