# Output of the 3D state for visualization: cell-centred fields (NaN in solid cells), the ground height of the columns,
# horizontal slices at a height above the ground, the VTK export (`write_vtk`, extension MultiRateWriteVTKExt with
# WriteVTK.jl, for ParaView).

"""
    cell_fields(g::Grid3D, q; open = false)

Cell-centred fields of the state q (arrays nx × ny × nz, NaN in solid cells): u, v, w (open-area weighted means of the
two faces), speed, θ, ρ and the fluid fraction Vf. `open = true`: lateral boundaries not periodic (the faces x = Lx,
y = Ly are not in the state: the last column uses its inner face only).
"""
function cell_fields(g::Grid3D, q; open::Bool = false)
    nx, ny, nz = g.nx, g.ny, g.nz
    T = Float64
    u = fill(T(NaN), nx, ny, nz); v = similar(u); w = similar(u); θ = similar(u); ρc = similar(u)
    fill!(v, NaN); fill!(w, NaN); fill!(θ, NaN); fill!(ρc, NaN)
    ρ(i, j, k) = q[iρ(g, i, j, k)]
    Threads.@threads for k in 1:nz
        for j in 1:ny, i in 1:nx
            g.Vf[i, j, k] > 0 || continue
            r = ρ(i, j, k)
            ρc[i, j, k] = r; θ[i, j, k] = q[iΘ(g, i, j, k)] / r
            # face velocities (momentum / face density), weighted with the open areas
            fu(ii) = (a = g.Ax[ip(g, ii), j, k]; a > 0 ? (a, q[iU(g, ii, j, k)] / (0.5 * (ρ(ii - 1, j, k) + ρ(ii, j, k)))) : (0.0, 0.0))
            fv(jj) = (a = g.Ay[i, jp(g, jj), k]; a > 0 ? (a, q[iV(g, i, jj, k)] / (0.5 * (ρ(i, jj - 1, k) + ρ(i, jj, k)))) : (0.0, 0.0))
            a1, u1 = fu(i); a2, u2 = (open && i == nx) ? (0.0, 0.0) : fu(i + 1)
            b1, v1 = fv(j); b2, v2 = (open && j == ny) ? (0.0, 0.0) : fv(j + 1)
            u[i, j, k] = a1 + a2 > 0 ? (a1 * u1 + a2 * u2) / (a1 + a2) : 0.0
            v[i, j, k] = b1 + b2 > 0 ? (b1 * v1 + b2 * v2) / (b1 + b2) : 0.0
            wb = k > 1 ? Wface(g, q, i, j, k) / (0.5 * (ρ(i, j, k - 1) + r)) : 0.0
            wt = k < nz ? Wface(g, q, i, j, k + 1) / (0.5 * (r + ρ(i, j, k + 1))) : 0.0
            w[i, j, k] = 0.5 * (wb + wt)
        end
    end
    speed = sqrt.(u .^ 2 .+ v .^ 2 .+ w .^ 2)
    return (; u, v, w, speed, θ, ρ = ρc, Vf = Array(g.Vf))
end

"""
    ground_height(g::Grid3D) -> nx × ny

Height of the solid at the bottom of every column (the solid volume below the lowest fully fluid cell; terrain and
buildings standing on it). For slices above the terrain only, give the terrain height to `level_slice` instead.
"""
function ground_height(g::Grid3D)
    h = zeros(g.nx, g.ny)
    for j in 1:g.ny, i in 1:g.nx
        s = 0.0
        for k in 1:g.nz
            g.Vf[i, j, k] >= 1 && break
            s += (1 - g.Vf[i, j, k]) * g.dzc[k]
        end
        h[i, j] = s
    end
    return h
end

"""
    level_slice(g::Grid3D, F, h; zs = ground_height(g))

The 3D cell field F at the height h above the ground zs (a matrix nx × ny or a function zs(x, y)): per column the cell
containing zs + h (NaN where it is solid, e.g. inside buildings).
"""
function level_slice(g::Grid3D, F::AbstractArray{<:Real,3}, h::Real; zs = ground_height(g))
    S = fill(NaN, g.nx, g.ny)
    for j in 1:g.ny, i in 1:g.nx
        z0 = zs isa AbstractMatrix ? zs[i, j] : zs((i - 0.5) * g.dx, (j - 0.5) * g.dy)
        z = z0 + h
        z < g.zf[end] || continue
        k = level(g, z)
        g.Vf[i, j, k] > 0 && (S[i, j] = F[i, j, k])
    end
    return S
end

"""
    write_vtk(file, g::Grid3D, q; open = false, zs = nothing, time = nothing, collection = nothing) -> path

The cell fields of q (`cell_fields`) as a VTK rectilinear grid (`file.vtr`, cell data u, v, w, speed, θ, ρ, Vf, and the
height above ground `zagl` if the terrain zs(x, y) is given; NaN in solid cells) for ParaView: buildings and terrain
as the contour Vf = 0.5 after Cell Data to Point Data, or Threshold on Vf > 0. With `collection` (`vtk_collection`)
and `time` the file is added to a time series (.pvd). Needs `using WriteVTK` (extension MultiRateWriteVTKExt).
"""
function write_vtk end
"""
    vtk_collection(name) -> collection

A ParaView time series (`name.pvd`) for `write_vtk(…; collection, time)`; close it with `close(collection)`. Needs
`using WriteVTK`.
"""
function vtk_collection end
