# ==============================================================================
# Structured Local Regression Methods (ESL Section 6.3)
# ==============================================================================
#
# Extensions of local regression to structured problems including
# structured kernels for regression and local likelihood.
#
# Reference: ESL Section 6.3 - Local Regression in R^p
# ==============================================================================

"""
    MultivariateLocalLinear <: RegressionModel{Float64}

Multivariate local linear regression.

From ESL Section 6.3: In p dimensions, local linear regression fits:
    f̂(x₀) = α̂(x₀) + β̂(x₀)'(x₀ - x₀)

using the weighted criterion:
    minimize ∑ᵢ K_H(x₀, xᵢ)[yᵢ - α - β'(xᵢ - x₀)]²

where K_H is a multivariate kernel with bandwidth matrix H.

# Curse of Dimensionality
From ESL: In higher dimensions, local methods suffer because:
1. The fraction of points within a fixed radius shrinks exponentially
2. Points are increasingly near the boundary
3. To maintain the same number of points, the "local" region must expand

# Fields
- `kernel::MultivariateGaussianKernel`: Multivariate kernel
- `X::Matrix{Float64}`: Training features
- `y::Vector{Float64}`: Training responses
"""
mutable struct MultivariateLocalLinear <: RegressionModel{Float64}
    bandwidth::Float64
    X::Matrix{Float64}
    y::Vector{Float64}
    fitted::Bool
    n_features::Int

    MultivariateLocalLinear(bandwidth::Float64=1.0) =
        new(bandwidth, Matrix{Float64}(undef, 0, 0), Float64[], false, 0)
end

function fit!(model::MultivariateLocalLinear, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Real})
    n, p = size(X)
    length(y) == n || throw(DimensionMismatch("X and y must have same samples"))

    model.X = Float64.(X)
    model.y = Float64.(y)
    model.n_features = p
    model.fitted = true
    return model
end

function predict(model::MultivariateLocalLinear, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    size(X_new, 2) == model.n_features || throw(DimensionMismatch(
        "Expected $(model.n_features) features"))

    n = size(model.X, 1)
    m = size(X_new, 1)
    p = model.n_features
    ŷ = zeros(m)

    kernel = MultivariateGaussianKernel(model.bandwidth, p)

    for i in 1:m
        x0 = X_new[i, :]
        w = weights(kernel, model.X, x0)

        # Build local design matrix: [1, (x - x0)]
        X_local = hcat(ones(n), model.X .- x0')

        # Weighted least squares
        W = Diagonal(w)
        XtWX = X_local' * W * X_local + 1e-10 * I(p + 1)
        XtWy = X_local' * W * model.y

        try
            β = XtWX \ XtWy
            ŷ[i] = β[1]  # Intercept at x0
        catch
            s = sum(w)
            ŷ[i] = s > 0 ? dot(w, model.y) / s : mean(model.y)
        end
    end

    return ŷ
end

"""
    StructuredLocalRegression <: RegressionModel{Float64}

Local regression with structured local models.

From ESL Section 6.6.3: Structured regression procedures allow imposing
structure on the local model beyond simple polynomial terms, for example:
- Varying coefficient models: y = α(z) + β(z)'x
- Local principal components
- Local basis expansions

This implementation supports varying coefficient models where the
coefficients depend on a subset of the predictors.
"""
mutable struct StructuredLocalRegression <: RegressionModel{Float64}
    bandwidth::Float64
    effect_vars::Vector{Int}    # Variables z that affect coefficients
    linear_vars::Vector{Int}    # Variables x with varying coefficients
    X::Matrix{Float64}
    y::Vector{Float64}
    fitted::Bool
    n_features::Int

    function StructuredLocalRegression(; bandwidth::Float64=1.0,
                                       effect_vars::Vector{Int}=Int[],
                                       linear_vars::Vector{Int}=Int[])
        new(bandwidth, effect_vars, linear_vars,
            Matrix{Float64}(undef, 0, 0), Float64[], false, 0)
    end
end

function fit!(model::StructuredLocalRegression, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Real})
    n, p = size(X)
    length(y) == n || throw(DimensionMismatch("X and y must have same samples"))

    model.X = Float64.(X)
    model.y = Float64.(y)
    model.n_features = p

    # Default: first half of variables affect coefficients
    if isempty(model.effect_vars)
        model.effect_vars = collect(1:div(p, 2))
    end
    if isempty(model.linear_vars)
        model.linear_vars = collect(div(p, 2) + 1:p)
    end

    model.fitted = true
    return model
end

function predict(model::StructuredLocalRegression, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    n = size(model.X, 1)
    m = size(X_new, 1)
    p_effect = length(model.effect_vars)
    p_linear = length(model.linear_vars)
    ŷ = zeros(m)

    kernel = MultivariateGaussianKernel(model.bandwidth, p_effect)

    for i in 1:m
        # Get effect variables at prediction point
        z0 = X_new[i, model.effect_vars]

        # Compute weights based on effect variables only
        Z_train = model.X[:, model.effect_vars]
        w = weights(kernel, Z_train, z0)

        # Fit local model: y = α + β'x_linear
        X_linear = model.X[:, model.linear_vars]
        X_local = hcat(ones(n), X_linear)

        W = Diagonal(w)
        XtWX = X_local' * W * X_local + 1e-10 * I(p_linear + 1)
        XtWy = X_local' * W * model.y

        try
            β = XtWX \ XtWy
            # Predict using linear variables at new point
            x_new_linear = X_new[i, model.linear_vars]
            ŷ[i] = β[1] + dot(β[2:end], x_new_linear)
        catch
            s = sum(w)
            ŷ[i] = s > 0 ? dot(w, model.y) / s : mean(model.y)
        end
    end

    return ŷ
end

"""
    varying_coefficient_estimates(model::StructuredLocalRegression, z_grid::AbstractMatrix)

Estimate coefficient functions β(z) over a grid of z values.

Returns the estimated coefficients at each grid point, useful for
visualizing how relationships change across the effect space.
"""
function varying_coefficient_estimates(model::StructuredLocalRegression,
                                       z_grid::AbstractMatrix)
    model.fitted || throw(ErrorException("Model must be fitted first"))

    n = size(model.X, 1)
    m = size(z_grid, 1)
    p_effect = length(model.effect_vars)
    p_linear = length(model.linear_vars)

    coefficients = zeros(m, p_linear + 1)

    kernel = MultivariateGaussianKernel(model.bandwidth, p_effect)
    Z_train = model.X[:, model.effect_vars]

    for i in 1:m
        z0 = z_grid[i, :]
        w = weights(kernel, Z_train, z0)

        X_linear = model.X[:, model.linear_vars]
        X_local = hcat(ones(n), X_linear)

        W = Diagonal(w)
        XtWX = X_local' * W * X_local + 1e-10 * I(p_linear + 1)
        XtWy = X_local' * W * model.y

        try
            coefficients[i, :] = XtWX \ XtWy
        catch
            coefficients[i, :] .= 0.0
        end
    end

    return coefficients
end

# ==============================================================================
# Local Likelihood Methods
# ==============================================================================

"""
    LocalLogisticRegression <: ClassificationModel{Int}

Local logistic regression for binary classification.

From ESL: Local likelihood extends local regression to general likelihoods.
For logistic regression:
    maximize ∑ᵢ Kλ(x₀, xᵢ)[yᵢ log p(xᵢ) + (1-yᵢ) log(1-p(xᵢ))]

where p(x) = 1/(1 + exp(-α - β'(x - x₀)))
"""
mutable struct LocalLogisticRegression <: ClassificationModel{Int}
    bandwidth::Float64
    degree::Int  # 0 for local constant, 1 for local linear
    X::Matrix{Float64}
    y::Vector{Int}
    fitted::Bool
    n_features::Int
    max_iter::Int
    tol::Float64

    function LocalLogisticRegression(; bandwidth::Float64=1.0, degree::Int=1,
                                    max_iter::Int=50, tol::Float64=1e-6)
        degree ∈ [0, 1] || throw(ArgumentError("degree must be 0 or 1"))
        new(bandwidth, degree, Matrix{Float64}(undef, 0, 0), Int[], false, 0, max_iter, tol)
    end
end

function fit!(model::LocalLogisticRegression, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Integer})
    n, p = size(X)
    length(y) == n || throw(DimensionMismatch("X and y must have same samples"))

    model.X = Float64.(X)
    model.y = Int.(y)
    model.n_features = p
    model.fitted = true
    return model
end

function predict_proba(model::LocalLogisticRegression, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    n = size(model.X, 1)
    m = size(X_new, 1)
    p = model.n_features
    probs = zeros(m)

    kernel = MultivariateGaussianKernel(model.bandwidth, p)

    for i in 1:m
        x0 = X_new[i, :]
        w = weights(kernel, model.X, x0)

        if model.degree == 0
            # Local constant: weighted proportion
            s = sum(w)
            probs[i] = s > 0 ? dot(w, model.y) / s : mean(model.y)
        else
            # Local linear: IRLS with local weights
            X_local = hcat(ones(n), model.X .- x0')

            # Initialize
            β = zeros(p + 1)

            for iter in 1:model.max_iter
                # Linear predictor
                η = X_local * β

                # Probabilities
                μ = 1 ./ (1 .+ exp.(-η))
                μ = clamp.(μ, 1e-10, 1 - 1e-10)

                # Working weights
                v = μ .* (1 .- μ)

                # Combined weights
                W_combined = w .* v

                # Working response
                z = η .+ (model.y .- μ) ./ v

                # Weighted least squares update
                W_diag = Diagonal(W_combined)
                XtWX = X_local' * W_diag * X_local + 1e-10 * I(p + 1)
                XtWz = X_local' * (W_combined .* z)

                β_new = XtWX \ XtWz

                if maximum(abs.(β_new .- β)) < model.tol
                    β = β_new
                    break
                end
                β = β_new
            end

            # Probability at x0 (where design matrix row is [1, 0, ..., 0])
            probs[i] = 1 / (1 + exp(-β[1]))
        end
    end

    return probs
end

function predict(model::LocalLogisticRegression, X::AbstractMatrix{<:Real})
    probs = predict_proba(model, X)
    return Int.(probs .>= 0.5)
end

# Accessor functions
is_fitted(model::MultivariateLocalLinear) = model.fitted
is_fitted(model::StructuredLocalRegression) = model.fitted
is_fitted(model::LocalLogisticRegression) = model.fitted

function Base.show(io::IO, model::MultivariateLocalLinear)
    if model.fitted
        n = size(model.X, 1)
        p = model.n_features
        print(io, "MultivariateLocalLinear(h=$(model.bandwidth), n=$n, p=$p)")
    else
        print(io, "MultivariateLocalLinear(h=$(model.bandwidth), not fitted)")
    end
end

function Base.show(io::IO, model::LocalLogisticRegression)
    if model.fitted
        n = size(model.X, 1)
        print(io, "LocalLogisticRegression(h=$(model.bandwidth), degree=$(model.degree), n=$n)")
    else
        print(io, "LocalLogisticRegression(h=$(model.bandwidth), degree=$(model.degree), not fitted)")
    end
end

export MultivariateLocalLinear, StructuredLocalRegression, LocalLogisticRegression
export varying_coefficient_estimates
