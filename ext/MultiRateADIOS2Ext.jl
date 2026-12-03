"""
ADIOS2 output of CutKA (FV3DKA): the cell-centred fields computed on the device, one BP5 file for the run, one step
per output, one block per MPI rank, Fides data model `rectilinear` (ParaView: Fides reader). As CGDycore's
adiosSphere (VTX schema there), here the Fides attributes because the levels are stretched (no uniform image data).
"""
module MultiRateADIOS2Ext

using ADIOS2
import KernelAbstractions as KA
using MultiRate.FV3DKA: CutKA, ka_outfields!, _outblock, OUTFIELDS, decomp_coords, decomp_size
import MultiRate.FV3DKA: ka_output_open, ka_output!, ka_output_close

mutable struct KAOutput{A}
    adios::Adios
    engine::Engine
    vars::Dict{String,Variable}
    O::A                                   # device fields (nxo, nyo, nz, 7)
    H::Array{Float32,4}                    # host copy
    x::Vector{Float64}; y::Vector{Float64}; z::Vector{Float64}
    every::Int; calls::Int; steps::Int
    open::Bool
end

function ka_output_open(m::CutKA, file::AbstractString; every::Int = 1, mpi::Bool = true)
    g = m.grid
    nxo, nyo, i0, j0 = _outblock(g)
    comm = hasproperty(m.dec, :comm) ? getproperty(m.dec, :comm) : nothing
    perrank = comm !== nothing && !mpi                          # one serial file per rank (no MPI inside ADIOS2)
    if perrank
        cx, cy = decomp_coords(m.dec)
        b, ext = splitext(file); file = b * "_$(cx)_$(cy)" * ext
    end
    adios = (comm === nothing || perrank) ? adios_init_serial() : adios_init_mpi(comm)
    io = declare_io(adios, "CutKA")
    set_engine(io, "BP5")
    define_attribute(io, "Fides_Data_Model", "rectilinear")
    define_attribute(io, "Fides_X_Variable", "x"); define_attribute(io, "Fides_Y_Variable", "y")
    define_attribute(io, "Fides_Z_Variable", "z")
    define_attribute(io, "Fides_Dimension_Variable", "speed")
    define_attribute(io, "Fides_Time_Variable", "time")
    define_attribute_array(io, "Fides_Variable_List", collect(OUTFIELDS))
    define_attribute_array(io, "Fides_Variable_Associations", fill("points", length(OUTFIELDS)))
    nz = g.nz
    sx, sy = perrank ? (nxo, nyo) : (g.nx, g.ny)               # per rank: the block is the whole array
    ox, oy = perrank ? (0, 0) : (i0, j0)
    vars = Dict{String,Variable}(
        "x" => define_variable(io, "x", Float64, (sx,), (ox,), (nxo,)),
        "y" => define_variable(io, "y", Float64, (sy,), (oy,), (nyo,)),
        "z" => define_variable(io, "z", Float64, (nz,), (0,), (nz,)),
        "time" => define_variable(io, "time", Float64))
    for f in OUTFIELDS
        vars[f] = define_variable(io, f, Float32, (sx, sy, nz), (ox, oy, 0), (nxo, nyo, nz))
    end
    engine = open(io, file, mode_write)
    O = KA.zeros(KA.get_backend(m), Float32, nxo, nyo, nz, length(OUTFIELDS))
    x = [(i0 + i - 0.5) * g.dx for i in 1:nxo]; y = [(j0 + j - 0.5) * g.dy for j in 1:nyo]
    z = [0.5 * (g.zf[k] + g.zf[k+1]) for k in 1:nz]
    return KAOutput(adios, engine, vars, O, zeros(Float32, nxo, nyo, nz, length(OUTFIELDS)), x, y, z, every, 0, 0, true)
end

"""One output step at the model time t (every `every`-th call); collective over the ranks."""
function ka_output!(o::KAOutput, m::CutKA, Q, t::Real)
    o.calls += 1
    (o.calls - 1) % o.every == 0 || return o
    ka_outfields!(o.O, m, Q)
    copyto!(o.H, o.O)
    e = o.engine
    begin_step(e)
    put!(e, o.vars["time"], Float64(t))
    put!(e, o.vars["x"], o.x); put!(e, o.vars["y"], o.y); put!(e, o.vars["z"], o.z)
    for (s, f) in enumerate(OUTFIELDS)
        put!(e, o.vars[f], o.H[:, :, :, s], mode_sync)                # copied now (the slice is a temporary)
    end
    end_step(e)
    o.steps += 1
    return o
end

function ka_output_close(o::KAOutput)
    o.open || return nothing
    close(o.engine); adios_finalize(o.adios)
    o.open = false
    return nothing
end

end # module
