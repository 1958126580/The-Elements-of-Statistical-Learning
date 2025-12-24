# ==============================================================================
# Reproducing Kernel Hilbert Spaces (ESL Section 5.8)
# ==============================================================================
#
# RKHS provides a unified framework for regularization and kernel methods,
# connecting smoothing splines, SVMs, and Gaussian process regression.
#
# Reference: ESL Section 5.8 - Regularization and Reproducing Kernel Hilbert Spaces
# ==============================================================================

"""
    AbstractRKHSKernel

Abstract type for reproducing kernel functions.

From ESL Section 5.8: A reproducing kernel K(x, y) defines an inner product
in function space. The representer theorem guarantees that solutions to
regularization problems lie in the span of kernel evaluations at training points.
"""
abstract type AbstractRKHSKernel end

"""
    GaussianRBFKernel <: AbstractRKHSKernel

Gaussian radial basis function kernel: K(x, y) = exp(-||x-y||²/(2σ²))

Also known as the squared exponential kernel. Corresponds to an RKHS of
infinitely differentiable functions.

# Properties
- Universal approximator
- Infinitely smooth functions
- Parameter σ controls length scale
"""
struct GaussianRBFKernel <: AbstractRKHSKernel
    σ::Float64

    GaussianRBFKernel(σ::Float64=1.0) = new(σ)
end

function (k::GaussianRBFKernel)(x::AbstractVector, y::AbstractVector)
    return exp(-sum((x .- y).^2) / (2 * k.σ^2))
end

function (k::GaussianRBFKernel)(x::Real, y::Real)
    return exp(-(x - y)^2 / (2 * k.σ^2))
end

"""
    PolynomialRKHSKernel <: AbstractRKHSKernel

Polynomial kernel: K(x, y) = (c + x'y)^d

# Properties
- Finite-dimensional feature space
- Degree d controls complexity
- c controls influence of lower-order terms
"""
struct PolynomialRKHSKernel <: AbstractRKHSKernel
    degree::Int
    c::Float64

    PolynomialRKHSKernel(; degree::Int=3, c::Float64=1.0) = new(degree, c)
end

function (k::PolynomialRKHSKernel)(x::AbstractVector, y::AbstractVector)
    return (k.c + dot(x, y))^k.degree
end

function (k::PolynomialRKHSKernel)(x::Real, y::Real)
    return (k.c + x * y)^k.degree
end

"""
    MaternKernel <: AbstractRKHSKernel

Matérn kernel with smoothness parameter ν.

K(x, y) = (2^(1-ν)/Γ(ν)) × (√(2ν)r/l)^ν × K_ν(√(2ν)r/l)

where r = ||x-y||, l is length scale, and K_ν is modified Bessel function.

# Properties
- ν = 1/2: Exponential kernel (Ornstein-Uhlenbeck process)
- ν = 3/2: Once differentiable functions
- ν = 5/2: Twice differentiable functions
- ν → ∞: Gaussian RBF
"""
struct MaternKernel <: AbstractRKHSKernel
    ν::Float64
    l::Float64

    function MaternKernel(; ν::Float64=2.5, l::Float64=1.0)
        ν > 0 || throw(ArgumentError("ν must be positive"))
        l > 0 || throw(ArgumentError("l must be positive"))
        new(ν, l)
    end
end

function (k::MaternKernel)(x::AbstractVector, y::AbstractVector)
    r = sqrt(sum((x .- y).^2))
    return _matern_value(r, k.ν, k.l)
end

function (k::MaternKernel)(x::Real, y::Real)
    r = abs(x - y)
    return _matern_value(r, k.ν, k.l)
end

function _matern_value(r::Real, ν::Float64, l::Float64)
    if r < 1e-10
        return 1.0
    end

    # Use closed-form for common ν values
    if ν ≈ 0.5
        return exp(-r / l)
    elseif ν ≈ 1.5
        z = sqrt(3) * r / l
        return (1 + z) * exp(-z)
    elseif ν ≈ 2.5
        z = sqrt(5) * r / l
        return (1 + z + z^2 / 3) * exp(-z)
    else
        # General formula (requires Bessel function)
        z = sqrt(2 * ν) * r / l
        return exp((1 - ν) * log(2) - loggamma(ν) + ν * log(z)) *
               besselk(ν, z)
    end
end

"""
    LinearRKHSKernel <: AbstractRKHSKernel

Linear kernel: K(x, y) = x'y + c

Corresponds to linear functions plus a constant.
"""
struct LinearRKHSKernel <: AbstractRKHSKernel
    c::Float64

    LinearRKHSKernel(c::Float64=0.0) = new(c)
end

function (k::LinearRKHSKernel)(x::AbstractVector, y::AbstractVector)
    return dot(x, y) + k.c
end

function (k::LinearRKHSKernel)(x::Real, y::Real)
    return x * y + k.c
end

"""
    PeriodicKernel <: AbstractRKHSKernel

Periodic kernel: K(x, y) = exp(-2sin²(π|x-y|/p)/l²)

For modeling periodic functions with period p.
"""
struct PeriodicKernel <: AbstractRKHSKernel
    period::Float64
    l::Float64

    PeriodicKernel(; period::Float64=1.0, l::Float64=1.0) = new(period, l)
end

function (k::PeriodicKernel)(x::Real, y::Real)
    return exp(-2 * sin(π * abs(x - y) / k.period)^2 / k.l^2)
end

# ==============================================================================
# Kernel Regression (RKHS Framework)
# ==============================================================================

"""
    kernel_matrix(kernel::AbstractRKHSKernel, X::AbstractMatrix)

Compute the kernel (Gram) matrix K where Kᵢⱼ = K(xᵢ, xⱼ).
"""
function kernel_matrix(kernel::AbstractRKHSKernel, X::AbstractMatrix)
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

function kernel_matrix(kernel::AbstractRKHSKernel, x::AbstractVector{<:Real})
    n = length(x)
    K = zeros(n, n)
    for i in 1:n
        for j in i:n
            K[i, j] = kernel(x[i], x[j])
            K[j, i] = K[i, j]
        end
    end
    return K
end

"""
    kernel_vector(kernel::AbstractRKHSKernel, X::AbstractMatrix, x_new::AbstractVector)

Compute kernel evaluations between training points and a new point.
"""
function kernel_vector(kernel::AbstractRKHSKernel, X::AbstractMatrix,
                      x_new::AbstractVector)
    n = size(X, 1)
    k = zeros(n)
    for i in 1:n
        k[i] = kernel(X[i, :], x_new)
    end
    return k
end

"""
    KernelRidgeRegression <: RegressionModel{Float64}

Kernel ridge regression (RKHS regularization).

From ESL Section 5.8: The solution to the regularized problem:
    minimize (1/n)∑(yᵢ - f(xᵢ))² + λ||f||²_H

has the form f(x) = ∑ᵢ αᵢK(x, xᵢ) where α = (K + λnI)⁻¹y.

# Properties
- Equivalent to ridge regression in feature space
- Representer theorem guarantees finite solution
- λ controls smoothness vs. fit
"""
mutable struct KernelRidgeRegression <: RegressionModel{Float64}
    kernel::AbstractRKHSKernel
    λ::Float64
    X::Matrix{Float64}
    α::Vector{Float64}
    fitted::Bool

    function KernelRidgeRegression(kernel::AbstractRKHSKernel=GaussianRBFKernel();
                                  λ::Float64=1.0)
        new(kernel, λ, Matrix{Float64}(undef, 0, 0), Float64[], false)
    end
end

function fit!(model::KernelRidgeRegression, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Real})
    n = size(X, 1)
    length(y) == n || throw(DimensionMismatch("X and y must have same samples"))

    model.X = Float64.(X)
    K = kernel_matrix(model.kernel, model.X)

    # Solve (K + λnI)α = y
    model.α = (K + model.λ * n * I(n)) \ Float64.(y)
    model.fitted = true
    return model
end

function fit!(model::KernelRidgeRegression, x::AbstractVector{<:Real},
             y::AbstractVector{<:Real})
    return fit!(model, reshape(x, :, 1), y)
end

function predict(model::KernelRidgeRegression, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    n_train = size(model.X, 1)
    m = size(X_new, 1)
    ŷ = zeros(m)

    for i in 1:m
        k = kernel_vector(model.kernel, model.X, X_new[i, :])
        ŷ[i] = dot(k, model.α)
    end

    return ŷ
end

function predict(model::KernelRidgeRegression, x_new::AbstractVector{<:Real})
    return predict(model, reshape(x_new, :, 1))
end

"""
    effective_df(model::KernelRidgeRegression)

Compute effective degrees of freedom.

For kernel ridge regression: df = trace(K(K + λnI)⁻¹)
"""
function effective_df(model::KernelRidgeRegression)
    model.fitted || throw(ErrorException("Model must be fitted first"))

    n = size(model.X, 1)
    K = kernel_matrix(model.kernel, model.X)
    S = K * inv(K + model.λ * n * I(n))
    return tr(S)
end

"""
    cv_kernel_ridge(X::AbstractMatrix, y::AbstractVector;
                   lambdas=10.0 .^ range(-4, 2, length=20), k=10)

Cross-validate to select regularization parameter λ.
"""
function cv_kernel_ridge(X::AbstractMatrix, y::AbstractVector;
                        kernel::AbstractRKHSKernel=GaussianRBFKernel(),
                        lambdas=10.0 .^ range(-4, 2, length=20),
                        k::Int=10, rng::AbstractRNG=Random.GLOBAL_RNG)
    n = size(X, 1)
    folds = partition_indices(n, k; rng=rng)

    cv_errors = zeros(length(lambdas))

    for (i, λ) in enumerate(lambdas)
        fold_errors = Float64[]

        for (fold, test_idx) in enumerate(folds)
            train_idx = vcat([folds[j] for j in 1:k if j != fold]...)

            model = KernelRidgeRegression(kernel, λ=λ)
            fit!(model, X[train_idx, :], y[train_idx])
            ŷ = predict(model, X[test_idx, :])
            push!(fold_errors, mean((y[test_idx] .- ŷ).^2))
        end

        cv_errors[i] = mean(fold_errors)
    end

    opt_idx = argmin(cv_errors)
    return (λ=lambdas[opt_idx], cv_errors=cv_errors, lambdas=lambdas)
end

# ==============================================================================
# Gaussian Process Regression
# ==============================================================================

"""
    GaussianProcessRegression <: RegressionModel{Float64}

Gaussian process regression (Bayesian kernel regression).

From ESL: GP regression provides:
- Point predictions equivalent to kernel ridge regression
- Uncertainty quantification via posterior variance
- Principled hyperparameter selection via marginal likelihood

The posterior predictive distribution at x* is:
    f(x*)|X, y ~ N(μ*, σ²*)

where:
    μ* = k*'(K + σ²I)⁻¹y
    σ²* = k(x*, x*) - k*'(K + σ²I)⁻¹k*
"""
mutable struct GaussianProcessRegression <: RegressionModel{Float64}
    kernel::AbstractRKHSKernel
    noise_variance::Float64
    X::Matrix{Float64}
    y::Vector{Float64}
    K_inv_y::Vector{Float64}
    L::LowerTriangular{Float64, Matrix{Float64}}
    fitted::Bool

    function GaussianProcessRegression(kernel::AbstractRKHSKernel=GaussianRBFKernel();
                                      noise_variance::Float64=0.1)
        new(kernel, noise_variance, Matrix{Float64}(undef, 0, 0),
            Float64[], Float64[],
            LowerTriangular(zeros(0, 0)), false)
    end
end

function fit!(model::GaussianProcessRegression, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Real})
    n = size(X, 1)
    length(y) == n || throw(DimensionMismatch("X and y must have same samples"))

    model.X = Float64.(X)
    model.y = Float64.(y)

    K = kernel_matrix(model.kernel, model.X)
    K_noisy = K + model.noise_variance * I(n)

    # Cholesky decomposition for efficient solving
    model.L = cholesky(Hermitian(K_noisy)).L
    model.K_inv_y = model.L' \ (model.L \ model.y)

    model.fitted = true
    return model
end

function predict(model::GaussianProcessRegression, X_new::AbstractMatrix{<:Real})
    μ, _ = predict_with_uncertainty(model, X_new)
    return μ
end

"""
    predict_with_uncertainty(model::GaussianProcessRegression, X_new::AbstractMatrix)

Predict with posterior mean and variance.

Returns (μ, σ²) where μ is the posterior mean and σ² is the posterior variance.
"""
function predict_with_uncertainty(model::GaussianProcessRegression,
                                 X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    m = size(X_new, 1)
    μ = zeros(m)
    σ² = zeros(m)

    for i in 1:m
        k_star = kernel_vector(model.kernel, model.X, X_new[i, :])

        # Posterior mean
        μ[i] = dot(k_star, model.K_inv_y)

        # Posterior variance
        v = model.L \ k_star
        k_star_star = model.kernel(X_new[i, :], X_new[i, :])
        σ²[i] = k_star_star - dot(v, v)
    end

    return μ, σ²
end

"""
    log_marginal_likelihood(model::GaussianProcessRegression)

Compute log marginal likelihood for hyperparameter optimization.

log p(y|X) = -½y'K⁻¹y - ½log|K| - (n/2)log(2π)

This can be used to optimize kernel hyperparameters.
"""
function log_marginal_likelihood(model::GaussianProcessRegression)
    model.fitted || throw(ErrorException("Model must be fitted first"))

    n = length(model.y)

    # -½y'K⁻¹y
    data_fit = -0.5 * dot(model.y, model.K_inv_y)

    # -½log|K| = -∑log(Lᵢᵢ)
    log_det = -sum(log.(diag(model.L)))

    # Constant
    const_term = -0.5 * n * log(2π)

    return data_fit + log_det + const_term
end

# Accessor functions
is_fitted(model::KernelRidgeRegression) = model.fitted
is_fitted(model::GaussianProcessRegression) = model.fitted

function Base.show(io::IO, model::KernelRidgeRegression)
    kernel_name = typeof(model.kernel).name.name
    if model.fitted
        n = size(model.X, 1)
        print(io, "KernelRidgeRegression($kernel_name, λ=$(model.λ), n=$n)")
    else
        print(io, "KernelRidgeRegression($kernel_name, λ=$(model.λ), not fitted)")
    end
end

function Base.show(io::IO, model::GaussianProcessRegression)
    kernel_name = typeof(model.kernel).name.name
    if model.fitted
        n = size(model.X, 1)
        print(io, "GaussianProcessRegression($kernel_name, σ²=$(model.noise_variance), n=$n)")
    else
        print(io, "GaussianProcessRegression($kernel_name, not fitted)")
    end
end

export AbstractRKHSKernel, GaussianRBFKernel, PolynomialRKHSKernel
export MaternKernel, LinearRKHSKernel, PeriodicKernel
export kernel_matrix, kernel_vector
export KernelRidgeRegression, GaussianProcessRegression
export effective_df, cv_kernel_ridge
export predict_with_uncertainty, log_marginal_likelihood
