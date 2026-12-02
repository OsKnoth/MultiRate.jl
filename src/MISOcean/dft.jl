# Real discrete Fourier transform without FFTW (the grids have a few hundred points): rfft / irfft with the conventions
# of FFTW (unnormalised forward transform, the modes 0 … n÷2; the inverse ignores the imaginary parts of the mean and
# of the Nyquist mode), as dense matrices cached per length.

const _DFT = Dict{Int,Tuple{Matrix{ComplexF64},Matrix{ComplexF64}}}()
function _dft(n::Int)
    get!(_DFT, n) do
        nh = n ÷ 2 + 1
        F = [cis(-2π * k * m / n) for k in 0:nh-1, m in 0:n-1]
        c(k) = (k == 0 || (iseven(n) && k == n ÷ 2)) ? 1.0 : 2.0
        B = [c(k) * cis(2π * k * m / n) / n for m in 0:n-1, k in 0:nh-1]
        (F, B)
    end
end
"""Modes 0 … n÷2 of the real vector v."""
rfft(v::AbstractVector{<:Real}) = _dft(length(v))[1] * v
"""rfft of every row of A (along dimension 2)."""
rfft(A::AbstractMatrix{<:Real}, dim::Int) = (dim == 2 || error("rfft: dim = 2"); A * transpose(_dft(size(A, 2))[1]))
"""Real vector of length n with the modes a (0 … n÷2)."""
irfft(a::AbstractVector, n::Int) = real(_dft(n)[2] * a)
"""irfft of every row of A."""
irfft(A::AbstractMatrix, n::Int, dim::Int) = (dim == 2 || error("irfft: dim = 2"); real(A * transpose(_dft(n)[2])))
