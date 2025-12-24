# ==============================================================================
# SVM Kernels (ESL Section 12.3)
# ==============================================================================
#
# Kernel functions for Support Vector Machines.
#
# Reference: ESL Section 12.3 - Support Vector Machines and Kernels
# ==============================================================================

"""
    AbstractSVMKernel

Abstract type for SVM kernel functions.

From ESL Section 12.3.1: A kernel K(x, x') computes inner products in
a (potentially infinite-dimensional) feature space without explicitly
computing the feature mapping φ:

    K(x, x') = ⟨φ(x), φ(x')⟩
"""
abstract type AbstractSVMKernel end

"""
    LinearKernel <: AbstractSVMKernel

Linear kernel: K(x, x') = x'x'

No feature transformation - equivalent to linear SVM.
"""
struct LinearKernel <: AbstractSVMKernel end

function (::LinearKernel)(x::AbstractVector, x′::AbstractVector)
    return dot(x, x′)
end

"""
    PolynomialKernel <: AbstractSVMKernel

Polynomial kernel: K(x, x') = (γ⟨x, x'⟩ + r)^d

# Fields
- `degree`: Polynomial degree d
- `γ`: Scale parameter (default: 1/n_features)
- `r`: Constant term (default: 0)
"""
struct PolynomialKernel <: AbstractSVMKernel
    degree::Int
    γ::Float64
    r::Float64

    function PolynomialKernel(; degree::Int=3, γ::Float64=1.0, r::Float64=0.0)
        degree >= 1 || throw(ArgumentError("degree must be >= 1"))
        new(degree, γ, r)
    end
end

function (k::PolynomialKernel)(x::AbstractVector, x′::AbstractVector)
    return (k.γ * dot(x, x′) + k.r)^k.degree
end

"""
    RBFKernel <: AbstractSVMKernel

Radial Basis Function (Gaussian) kernel:
    K(x, x') = exp(-γ||x - x'||²)

This is the most commonly used kernel. The parameter γ controls
the "width" of the Gaussian - smaller γ means wider influence.

From ESL: The RBF kernel corresponds to an infinite-dimensional feature space.
"""
struct RBFKernel <: AbstractSVMKernel
    γ::Float64

    function RBFKernel(; γ::Float64=1.0)
        γ > 0 || throw(ArgumentError("γ must be positive"))
        new(γ)
    end
end

function (k::RBFKernel)(x::AbstractVector, x′::AbstractVector)
    return exp(-k.γ * sum((x .- x′).^2))
end

"""
    SigmoidKernel <: AbstractSVMKernel

Sigmoid (tanh) kernel: K(x, x') = tanh(γ⟨x, x'⟩ + r)

Note: This kernel may not be positive semi-definite for all γ, r.
"""
struct SigmoidKernel <: AbstractSVMKernel
    γ::Float64
    r::Float64

    SigmoidKernel(; γ::Float64=1.0, r::Float64=0.0) = new(γ, r)
end

function (k::SigmoidKernel)(x::AbstractVector, x′::AbstractVector)
    return tanh(k.γ * dot(x, x′) + k.r)
end

"""
    LaplacianKernel <: AbstractSVMKernel

Laplacian kernel: K(x, x') = exp(-γ||x - x'||₁)

Uses L1 distance instead of L2. More robust to outliers.
"""
struct LaplacianKernel <: AbstractSVMKernel
    γ::Float64

    LaplacianKernel(; γ::Float64=1.0) = new(γ)
end

function (k::LaplacianKernel)(x::AbstractVector, x′::AbstractVector)
    return exp(-k.γ * sum(abs.(x .- x′)))
end

"""
    ChiSquaredKernel <: AbstractSVMKernel

Chi-squared kernel: K(x, x') = exp(-γ ∑ᵢ (xᵢ-x'ᵢ)²/(xᵢ+x'ᵢ))

Useful for histogram features (e.g., bag of words).
"""
struct ChiSquaredKernel <: AbstractSVMKernel
    γ::Float64

    ChiSquaredKernel(; γ::Float64=1.0) = new(γ)
end

function (k::ChiSquaredKernel)(x::AbstractVector, x′::AbstractVector)
    chi_sq = 0.0
    for i in eachindex(x)
        denom = x[i] + x′[i]
        if denom > 0
            chi_sq += (x[i] - x′[i])^2 / denom
        end
    end
    return exp(-k.γ * chi_sq)
end

"""
    CombinedKernel <: AbstractSVMKernel

Combination of multiple kernels.

K(x, x') = ∑ᵢ wᵢ Kᵢ(x, x')  or  ∏ᵢ Kᵢ(x, x')
"""
struct CombinedKernel <: AbstractSVMKernel
    kernels::Vector{AbstractSVMKernel}
    weights::Vector{Float64}
    combine::Symbol  # :sum or :product

    function CombinedKernel(kernels::Vector{<:AbstractSVMKernel};
                           weights::Vector{Float64}=Float64[],
                           combine::Symbol=:sum)
        if isempty(weights)
            weights = ones(length(kernels)) / length(kernels)
        end
        length(weights) == length(kernels) ||
            throw(DimensionMismatch("weights must match kernels"))
        combine ∈ [:sum, :product] ||
            throw(ArgumentError("combine must be :sum or :product"))
        new(kernels, weights, combine)
    end
end

function (k::CombinedKernel)(x::AbstractVector, x′::AbstractVector)
    if k.combine == :sum
        return sum(w * kernel(x, x′) for (w, kernel) in zip(k.weights, k.kernels))
    else
        return prod(kernel(x, x′) for kernel in k.kernels)
    end
end

"""
    compute_kernel_matrix(kernel::AbstractSVMKernel, X::AbstractMatrix)

Compute the n×n kernel (Gram) matrix.
"""
function compute_kernel_matrix(kernel::AbstractSVMKernel, X::AbstractMatrix)
    n = size(X, 1)
    K = zeros(n, n)
    for i in 1:n
        for j in i:n
            K[i, j] = kernel(X[i, :], X[j, :])
            K[j, i] = K[i, j]
        end
    end
    return K
end

"""
    compute_kernel_matrix(kernel::AbstractSVMKernel, X1::AbstractMatrix, X2::AbstractMatrix)

Compute kernel matrix between two sets of points.
"""
function compute_kernel_matrix(kernel::AbstractSVMKernel,
                              X1::AbstractMatrix, X2::AbstractMatrix)
    n1 = size(X1, 1)
    n2 = size(X2, 1)
    K = zeros(n1, n2)
    for i in 1:n1
        for j in 1:n2
            K[i, j] = kernel(X1[i, :], X2[j, :])
        end
    end
    return K
end

"""
    center_kernel_matrix(K::Matrix{Float64})

Center kernel matrix in feature space.

K̃ᵢⱼ = Kᵢⱼ - (1/n)∑ₖKₖⱼ - (1/n)∑ₖKᵢₖ + (1/n²)∑ₖₗKₖₗ
"""
function center_kernel_matrix(K::Matrix{Float64})
    n = size(K, 1)
    one_n = ones(n, n) / n
    return K - one_n * K - K * one_n + one_n * K * one_n
end

"""
    normalize_kernel_matrix(K::Matrix{Float64})

Normalize kernel matrix: K̃ᵢⱼ = Kᵢⱼ / √(Kᵢᵢ Kⱼⱼ)
"""
function normalize_kernel_matrix(K::Matrix{Float64})
    n = size(K, 1)
    K_norm = copy(K)
    diag_sqrt = sqrt.(diag(K))

    for i in 1:n
        for j in 1:n
            if diag_sqrt[i] > 0 && diag_sqrt[j] > 0
                K_norm[i, j] = K[i, j] / (diag_sqrt[i] * diag_sqrt[j])
            end
        end
    end

    return K_norm
end

"""
    kernel_alignment(K1::Matrix{Float64}, K2::Matrix{Float64})

Compute kernel alignment (similarity) between two kernel matrices.

A(K₁, K₂) = ⟨K₁, K₂⟩_F / (||K₁||_F ||K₂||_F)

Useful for kernel selection and multiple kernel learning.
"""
function kernel_alignment(K1::Matrix{Float64}, K2::Matrix{Float64})
    return sum(K1 .* K2) / (norm(K1) * norm(K2))
end

"""
    automatic_gamma(X::AbstractMatrix)

Compute automatic γ parameter for RBF kernel.

Common heuristic: γ = 1 / (n_features × variance)
"""
function automatic_gamma(X::AbstractMatrix)
    p = size(X, 2)
    variance = mean(var(X, dims=1))
    return 1.0 / (p * max(variance, 1e-10))
end

"""
    String kernels for text classification
"""

"""
    SpectrumKernel <: AbstractSVMKernel

Spectrum kernel for string classification.

Counts common k-mers (substrings of length k) between strings.
"""
struct SpectrumKernel <: AbstractSVMKernel
    k::Int

    SpectrumKernel(k::Int=3) = new(k)
end

function (kernel::SpectrumKernel)(s1::String, s2::String)
    # Extract k-mers
    kmers1 = _extract_kmers(s1, kernel.k)
    kmers2 = _extract_kmers(s2, kernel.k)

    # Count common k-mers
    common = 0
    for (kmer, count1) in kmers1
        if haskey(kmers2, kmer)
            common += count1 * kmers2[kmer]
        end
    end

    return Float64(common)
end

function _extract_kmers(s::String, k::Int)
    kmers = Dict{String, Int}()
    for i in 1:length(s)-k+1
        kmer = s[i:i+k-1]
        kmers[kmer] = get(kmers, kmer, 0) + 1
    end
    return kmers
end

export AbstractSVMKernel
export LinearKernel, PolynomialKernel, RBFKernel
export SigmoidKernel, LaplacianKernel, ChiSquaredKernel
export CombinedKernel, SpectrumKernel
export compute_kernel_matrix, center_kernel_matrix, normalize_kernel_matrix
export kernel_alignment, automatic_gamma
