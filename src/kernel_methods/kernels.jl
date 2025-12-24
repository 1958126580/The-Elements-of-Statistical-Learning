# ==============================================================================
# Kernel Functions for Smoothing (ESL Section 6.1)
# ==============================================================================
#
# Kernel functions define the weight given to observations based on their
# distance from a target point. These are fundamental to local regression,
# kernel density estimation, and kernel smoothing methods.
#
# Reference: ESL Section 6.1 - One-Dimensional Kernel Smoothers
# ==============================================================================

"""
    AbstractKernel

Abstract base type for kernel functions.

From ESL Section 6.1: A kernel K_λ(x₀, xᵢ) assigns weights to observations
based on their distance from x₀. Common choices include Gaussian, Epanechnikov,
and tricube kernels.
"""
abstract type AbstractKernel end

"""
    GaussianKernel <: AbstractKernel

Gaussian (normal) kernel: K(u) = (1/√2π)exp(-u²/2)

The Gaussian kernel provides smooth, infinitely differentiable weights with
exponential decay. It has unbounded support, assigning some weight to all points.

# Properties
- Smooth and infinitely differentiable
- Unbounded support (all points receive non-zero weight)
- Standard kernel for many applications
- Equivalent variance: ∫u²K(u)du = 1
"""
struct GaussianKernel <: AbstractKernel
    bandwidth::Float64

    GaussianKernel(bandwidth::Float64=1.0) = new(bandwidth)
end

function (k::GaussianKernel)(u::Real)
    return exp(-u^2 / 2) / sqrt(2π)
end

function weights(k::GaussianKernel, x::AbstractVector, x0::Real)
    u = (x .- x0) ./ k.bandwidth
    w = [k(ui) for ui in u]
    return w ./ (k.bandwidth * sum(w))
end

"""
    EpanechnikovKernel <: AbstractKernel

Epanechnikov kernel: K(u) = ¾(1-u²) for |u| ≤ 1

From ESL: The Epanechnikov kernel is optimal in terms of minimizing
asymptotic mean integrated squared error among all kernels with
compact support.

# Properties
- Optimal for MSE minimization (asymptotically)
- Compact support (|u| ≤ 1)
- Continuous but not differentiable at boundaries
- Efficient (only considers nearby points)
"""
struct EpanechnikovKernel <: AbstractKernel
    bandwidth::Float64

    EpanechnikovKernel(bandwidth::Float64=1.0) = new(bandwidth)
end

function (k::EpanechnikovKernel)(u::Real)
    abs(u) > 1 && return 0.0
    return 0.75 * (1 - u^2)
end

function weights(k::EpanechnikovKernel, x::AbstractVector, x0::Real)
    u = (x .- x0) ./ k.bandwidth
    w = [k(ui) for ui in u]
    s = sum(w)
    return s > 0 ? w ./ (k.bandwidth * s) : zeros(length(x))
end

"""
    TriweightKernel <: AbstractKernel

Triweight (tricube) kernel: K(u) = (35/32)(1-u²)³ for |u| ≤ 1

The triweight kernel provides smoother weights than Epanechnikov with
compact support. Often used in LOESS/LOWESS.

# Properties
- Compact support (|u| ≤ 1)
- Smoother than Epanechnikov (continuous second derivative)
- Popular in local polynomial regression
"""
struct TriweightKernel <: AbstractKernel
    bandwidth::Float64

    TriweightKernel(bandwidth::Float64=1.0) = new(bandwidth)
end

function (k::TriweightKernel)(u::Real)
    abs(u) > 1 && return 0.0
    return (35/32) * (1 - u^2)^3
end

function weights(k::TriweightKernel, x::AbstractVector, x0::Real)
    u = (x .- x0) ./ k.bandwidth
    w = [k(ui) for ui in u]
    s = sum(w)
    return s > 0 ? w ./ (k.bandwidth * s) : zeros(length(x))
end

"""
    TricubeKernel <: AbstractKernel

Tricube kernel: K(u) = (70/81)(1-|u|³)³ for |u| ≤ 1

The tricube kernel is the default in Cleveland's LOESS. It provides
very smooth weights near the center with rapid decay.
"""
struct TricubeKernel <: AbstractKernel
    bandwidth::Float64

    TricubeKernel(bandwidth::Float64=1.0) = new(bandwidth)
end

function (k::TricubeKernel)(u::Real)
    abs(u) > 1 && return 0.0
    return (70/81) * (1 - abs(u)^3)^3
end

function weights(k::TricubeKernel, x::AbstractVector, x0::Real)
    u = (x .- x0) ./ k.bandwidth
    w = [k(ui) for ui in u]
    s = sum(w)
    return s > 0 ? w ./ (k.bandwidth * s) : zeros(length(x))
end

"""
    BiweightKernel <: AbstractKernel

Biweight (bisquare) kernel: K(u) = (15/16)(1-u²)² for |u| ≤ 1

Similar to triweight but with lower polynomial power.
"""
struct BiweightKernel <: AbstractKernel
    bandwidth::Float64

    BiweightKernel(bandwidth::Float64=1.0) = new(bandwidth)
end

function (k::BiweightKernel)(u::Real)
    abs(u) > 1 && return 0.0
    return (15/16) * (1 - u^2)^2
end

function weights(k::BiweightKernel, x::AbstractVector, x0::Real)
    u = (x .- x0) ./ k.bandwidth
    w = [k(ui) for ui in u]
    s = sum(w)
    return s > 0 ? w ./ (k.bandwidth * s) : zeros(length(x))
end

"""
    UniformKernel <: AbstractKernel

Uniform (rectangular) kernel: K(u) = ½ for |u| ≤ 1

The simplest kernel, giving equal weight to all points within the bandwidth.
Equivalent to a running mean.
"""
struct UniformKernel <: AbstractKernel
    bandwidth::Float64

    UniformKernel(bandwidth::Float64=1.0) = new(bandwidth)
end

function (k::UniformKernel)(u::Real)
    abs(u) > 1 && return 0.0
    return 0.5
end

function weights(k::UniformKernel, x::AbstractVector, x0::Real)
    u = (x .- x0) ./ k.bandwidth
    w = [k(ui) for ui in u]
    s = sum(w)
    return s > 0 ? w ./ (k.bandwidth * s) : zeros(length(x))
end

"""
    TriangularKernel <: AbstractKernel

Triangular kernel: K(u) = 1 - |u| for |u| ≤ 1
"""
struct TriangularKernel <: AbstractKernel
    bandwidth::Float64

    TriangularKernel(bandwidth::Float64=1.0) = new(bandwidth)
end

function (k::TriangularKernel)(u::Real)
    abs(u) > 1 && return 0.0
    return 1 - abs(u)
end

function weights(k::TriangularKernel, x::AbstractVector, x0::Real)
    u = (x .- x0) ./ k.bandwidth
    w = [k(ui) for ui in u]
    s = sum(w)
    return s > 0 ? w ./ (k.bandwidth * s) : zeros(length(x))
end

"""
    CosineKernel <: AbstractKernel

Cosine kernel: K(u) = (π/4)cos(πu/2) for |u| ≤ 1
"""
struct CosineKernel <: AbstractKernel
    bandwidth::Float64

    CosineKernel(bandwidth::Float64=1.0) = new(bandwidth)
end

function (k::CosineKernel)(u::Real)
    abs(u) > 1 && return 0.0
    return (π/4) * cos(π * u / 2)
end

function weights(k::CosineKernel, x::AbstractVector, x0::Real)
    u = (x .- x0) ./ k.bandwidth
    w = [k(ui) for ui in u]
    s = sum(w)
    return s > 0 ? w ./ (k.bandwidth * s) : zeros(length(x))
end

# ==============================================================================
# Bandwidth Selection Methods
# ==============================================================================

"""
    silverman_bandwidth(x::AbstractVector)

Silverman's rule of thumb for bandwidth selection.

From ESL: A simple rule for Gaussian kernels is:
    h = 0.9 × min(σ, IQR/1.34) × n^(-1/5)

This provides reasonable bandwidth for smooth, unimodal densities.
"""
function silverman_bandwidth(x::AbstractVector)
    n = length(x)
    σ = std(x)
    iqr = quantile(x, 0.75) - quantile(x, 0.25)
    return 0.9 * min(σ, iqr / 1.34) * n^(-0.2)
end

"""
    scott_bandwidth(x::AbstractVector)

Scott's rule for bandwidth selection: h = 1.06σn^(-1/5)

Assumes the underlying density is normal and minimizes MISE.
"""
function scott_bandwidth(x::AbstractVector)
    n = length(x)
    σ = std(x)
    return 1.06 * σ * n^(-0.2)
end

"""
    cv_bandwidth(x::AbstractVector, y::AbstractVector;
                bandwidths=nothing, kernel_type=GaussianKernel, k=10)

Select bandwidth via cross-validation.

From ESL Section 6.1.3: Leave-one-out cross-validation is a common method
for bandwidth selection, minimizing:
    CV(h) = (1/n)∑(yᵢ - f̂₋ᵢ(xᵢ))²

where f̂₋ᵢ is the fit with observation i left out.
"""
function cv_bandwidth(x::AbstractVector, y::AbstractVector;
                     bandwidths::Union{Nothing, AbstractVector}=nothing,
                     kernel_type::Type{<:AbstractKernel}=GaussianKernel,
                     k::Int=10)
    n = length(x)

    # Default bandwidth range
    if bandwidths === nothing
        h_silverman = silverman_bandwidth(x)
        bandwidths = h_silverman .* 10.0 .^ range(-1, 1, length=30)
    end

    cv_errors = zeros(length(bandwidths))

    for (i, h) in enumerate(bandwidths)
        # Leave-one-out CV
        loo_errors = zeros(n)

        for j in 1:n
            # Leave out point j
            x_train = vcat(x[1:j-1], x[j+1:end])
            y_train = vcat(y[1:j-1], y[j+1:end])

            kernel = kernel_type(h)
            w = weights(kernel, x_train, x[j])

            # Weighted mean prediction
            if sum(w) > 0
                ŷ = dot(w, y_train) / sum(w)
            else
                ŷ = mean(y_train)
            end

            loo_errors[j] = (y[j] - ŷ)^2
        end

        cv_errors[i] = mean(loo_errors)
    end

    opt_idx = argmin(cv_errors)
    return (bandwidth=bandwidths[opt_idx], cv_errors=cv_errors, bandwidths=bandwidths)
end

"""
    nearest_neighbor_bandwidth(x::AbstractVector, x0::Real, k::Int)

Compute bandwidth as distance to k-th nearest neighbor.

From ESL: Using k nearest neighbors provides a variable bandwidth that
adapts to the local density of points, giving more resolution where
data is dense.
"""
function nearest_neighbor_bandwidth(x::AbstractVector, x0::Real, k::Int)
    distances = abs.(x .- x0)
    sorted_dist = sort(distances)
    return sorted_dist[min(k, length(x))]
end

# ==============================================================================
# Multivariate Kernels
# ==============================================================================

"""
    MultivariateGaussianKernel

Multivariate Gaussian kernel with bandwidth matrix H.

K_H(x) = |H|^(-1/2) × K(H^(-1/2)x)

where K is the standard multivariate Gaussian kernel.
"""
struct MultivariateGaussianKernel
    H::Matrix{Float64}      # Bandwidth matrix
    H_inv_sqrt::Matrix{Float64}
    det_H::Float64

    function MultivariateGaussianKernel(H::AbstractMatrix)
        H_sym = Symmetric(H)
        H_chol = cholesky(H_sym)
        H_inv_sqrt = inv(H_chol.L)
        det_H = det(H_sym)
        new(Matrix(H_sym), H_inv_sqrt, det_H)
    end

    function MultivariateGaussianKernel(h::Float64, p::Int)
        H = h^2 * I(p)
        new(Matrix(H), (1/h) * I(p), h^(2p))
    end
end

function (k::MultivariateGaussianKernel)(u::AbstractVector)
    d = length(u)
    z = k.H_inv_sqrt * u
    return exp(-0.5 * dot(z, z)) / ((2π)^(d/2) * sqrt(k.det_H))
end

function weights(k::MultivariateGaussianKernel, X::AbstractMatrix, x0::AbstractVector)
    n = size(X, 1)
    w = zeros(n)
    for i in 1:n
        w[i] = k(X[i, :] .- x0)
    end
    s = sum(w)
    return s > 0 ? w ./ s : fill(1/n, n)
end

"""
    ProductKernel

Product kernel for multivariate data: K(u) = ∏ⱼK(uⱼ)

Using a product of univariate kernels with potentially different
bandwidths in each dimension.
"""
struct ProductKernel{K<:AbstractKernel}
    kernels::Vector{K}

    function ProductKernel(kernel_type::Type{K}, bandwidths::AbstractVector) where K<:AbstractKernel
        kernels = [kernel_type(h) for h in bandwidths]
        new{K}(kernels)
    end
end

function (k::ProductKernel)(u::AbstractVector)
    prod(k.kernels[j](u[j]) for j in eachindex(u))
end

function weights(k::ProductKernel, X::AbstractMatrix, x0::AbstractVector)
    n = size(X, 1)
    w = zeros(n)
    for i in 1:n
        w[i] = k(X[i, :] .- x0)
    end
    s = sum(w)
    return s > 0 ? w ./ s : fill(1/n, n)
end

export AbstractKernel, GaussianKernel, EpanechnikovKernel, TriweightKernel
export TricubeKernel, BiweightKernel, UniformKernel, TriangularKernel, CosineKernel
export MultivariateGaussianKernel, ProductKernel
export weights, silverman_bandwidth, scott_bandwidth, cv_bandwidth
export nearest_neighbor_bandwidth
