# ==============================================================================
# Ridge Regression (ESL Section 3.4.1)
# ==============================================================================
#
# This file implements ridge regression, a fundamental shrinkage method
# that addresses multicollinearity and overfitting by adding an L2 penalty.
#
# Reference: ESL Section 3.4.1 - Ridge Regression
# ==============================================================================

"""
    RidgeRegression <: RegressionModel{Float64}

Ridge regression with L2 regularization.

From ESL Section 3.4.1: Ridge regression shrinks the regression coefficients
by imposing a penalty on their size. The ridge coefficients minimize a
penalized residual sum of squares:

    β̂^ridge = argmin_β {∑(yᵢ - β₀ - ∑xᵢⱼβⱼ)² + λ∑βⱼ²}

The solution is:

    β̂^ridge = (X'X + λI)⁻¹X'y

Ridge regression performs a proportional shrinkage. Writing the SVD of
X = UDV', the ridge solution is:

    β̂^ridge = V diag(dⱼ/(dⱼ² + λ)) U'y

where dⱼ are the singular values. This shows that ridge shrinks more
along directions with smaller singular values.

# Properties
- Handles multicollinearity by shrinking coefficients
- Does not perform variable selection (all coefficients remain non-zero)
- Bias-variance tradeoff controlled by λ
- λ → 0: Approaches OLS
- λ → ∞: Approaches zero (all coefficients → 0)

# Fields
- `λ::Float64`: Regularization parameter
- `β::Vector{Float64}`: Coefficient vector
- `β₀::Float64`: Intercept (not penalized)
- `fitted::Bool`: Whether model is fitted
- `standardize::Bool`: Whether to standardize features

# Example
```julia
model = RidgeRegression(λ=1.0)
fit!(model, X, y)
ŷ = predict(model, X_test)

# Cross-validate λ
λ_opt, cv_errors = cv_ridge(X, y; lambdas=10.0 .^ range(-4, 4, length=50))
```
"""
mutable struct RidgeRegression <: RegressionModel{Float64}
    λ::Float64
    β::Vector{Float64}
    β₀::Float64
    fitted::Bool
    standardize::Bool
    fit_intercept::Bool

    # Stored for prediction
    X_mean::Vector{Float64}
    X_std::Vector{Float64}
    y_mean::Float64

    # Diagnostics
    effective_df::Float64
    gcv::Float64

    n_samples::Int
    n_features::Int

    function RidgeRegression(; λ::Real=1.0, standardize::Bool=true,
                            fit_intercept::Bool=true)
        λ ≥ 0 || throw(ArgumentError("λ must be non-negative"))
        new(Float64(λ), Float64[], 0.0, false, standardize, fit_intercept,
            Float64[], Float64[], 0.0, 0.0, 0.0, 0, 0)
    end
end

"""
    fit!(model::RidgeRegression, X::AbstractMatrix, y::AbstractVector)

Fit ridge regression model.

# Algorithm
From ESL Equation 3.44: After centering and (optionally) standardizing X:

1. Center y by subtracting mean(y)
2. Standardize X (subtract mean, divide by std) if standardize=true
3. Compute ridge solution: β̂ = (X'X + λI)⁻¹X'y
4. Compute intercept: β̂₀ = ȳ - x̄'β̂

For numerical stability, we use the SVD formulation or Cholesky decomposition.
"""
function fit!(model::RidgeRegression, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Real})
    n, p = size(X)
    length(y) == n || throw(DimensionMismatch("X and y must have same samples"))

    model.n_samples = n
    model.n_features = p

    X_f = Float64.(X)
    y_f = Float64.(y)

    # Center and standardize
    model.y_mean = mean(y_f)
    y_centered = y_f .- model.y_mean

    model.X_mean = vec(mean(X_f, dims=1))

    if model.standardize
        model.X_std = vec(std(X_f, dims=1))
        model.X_std[model.X_std .== 0] .= 1.0  # Avoid division by zero
        X_scaled = (X_f .- model.X_mean') ./ model.X_std'
    else
        model.X_std = ones(p)
        X_scaled = X_f .- model.X_mean'
    end

    # Solve ridge regression
    # Using Cholesky decomposition for efficiency
    if n >= p
        # More samples than features: use normal equations
        XtX = X_scaled' * X_scaled
        Xty = X_scaled' * y_centered
        A = XtX + model.λ * I
        model.β = cholesky(Hermitian(A)) \ Xty
    else
        # More features than samples: use kernel trick
        # β = X'(XX' + λI)⁻¹y
        XXt = X_scaled * X_scaled'
        A = XXt + model.λ * I
        α = cholesky(Hermitian(A)) \ y_centered
        model.β = X_scaled' * α
    end

    # Unscale coefficients if standardized
    if model.standardize
        model.β = model.β ./ model.X_std
    end

    # Compute intercept
    if model.fit_intercept
        model.β₀ = model.y_mean - dot(model.X_mean, model.β)
    else
        model.β₀ = 0.0
    end

    # Compute effective degrees of freedom
    # df(λ) = trace[X(X'X + λI)⁻¹X'] = ∑ dⱼ²/(dⱼ² + λ)
    _, S, _ = svd(X_scaled)
    model.effective_df = sum(S.^2 ./ (S.^2 .+ model.λ))

    # Compute GCV (Generalized Cross-Validation)
    ŷ = X_f * model.β .+ model.β₀
    rss = sum((y_f .- ŷ).^2)
    model.gcv = rss / (n * (1 - model.effective_df / n)^2)

    model.fitted = true
    return model
end

function predict(model::RidgeRegression, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    size(X, 2) == model.n_features || throw(DimensionMismatch(
        "Expected $(model.n_features) features, got $(size(X, 2))"))
    return X * model.β .+ model.β₀
end

# ==============================================================================
# Cross-Validation for Ridge
# ==============================================================================

"""
    cv_ridge(X::AbstractMatrix, y::AbstractVector;
            lambdas=10.0 .^ range(-4, 4, length=50),
            k::Int=10, rng=Random.GLOBAL_RNG)

Perform K-fold cross-validation to select optimal λ for ridge regression.

From ESL Section 3.4.3: Cross-validation is the standard way to select
the regularization parameter λ.

# Arguments
- `X`: Feature matrix
- `y`: Target vector
- `lambdas`: Vector of λ values to try
- `k`: Number of folds
- `rng`: Random number generator

# Returns
- `(λ_opt, cv_errors, λ_1se)`: Optimal λ, CV errors for each λ, and
  λ within 1 SE of minimum (more regularized)
"""
function cv_ridge(X::AbstractMatrix, y::AbstractVector;
                 lambdas=10.0 .^ range(-4, 4, length=50),
                 k::Int=10, standardize::Bool=true,
                 rng::AbstractRNG=Random.GLOBAL_RNG)
    n = size(X, 1)
    n_lambdas = length(lambdas)

    # Set up cross-validation folds
    folds = partition_indices(n, k; rng=rng)

    # Store CV errors
    cv_errors = zeros(n_lambdas, k)

    for (fold, test_idx) in enumerate(folds)
        train_idx = vcat([folds[j] for j in 1:k if j != fold]...)

        X_train = X[train_idx, :]
        y_train = y[train_idx]
        X_test = X[test_idx, :]
        y_test = y[test_idx]

        for (i, λ) in enumerate(lambdas)
            model = RidgeRegression(λ=λ, standardize=standardize)
            fit!(model, X_train, y_train)
            ŷ = predict(model, X_test)
            cv_errors[i, fold] = mean((y_test .- ŷ).^2)
        end
    end

    # Mean and SE of CV errors
    mean_cv = mean(cv_errors, dims=2) |> vec
    se_cv = std(cv_errors, dims=2) ./ sqrt(k) |> vec

    # Optimal λ (minimum CV error)
    idx_min = argmin(mean_cv)
    λ_opt = lambdas[idx_min]

    # λ within 1 SE of minimum (the "1 SE rule")
    threshold = mean_cv[idx_min] + se_cv[idx_min]
    idx_1se = findfirst(mean_cv .≤ threshold)
    λ_1se = lambdas[idx_1se]

    return (λ_opt=λ_opt, cv_errors=mean_cv, se=se_cv, λ_1se=λ_1se, lambdas=lambdas)
end

"""
    ridge_path(X::AbstractMatrix, y::AbstractVector;
              lambdas=10.0 .^ range(-4, 4, length=100))

Compute the ridge coefficient path across a range of λ values.

From ESL Figure 3.8: The coefficient path shows how coefficients
shrink as λ increases.

# Returns
- `(lambdas, coefficients)` where coefficients is a (n_lambdas × p) matrix
"""
function ridge_path(X::AbstractMatrix, y::AbstractVector;
                   lambdas=10.0 .^ range(-4, 4, length=100),
                   standardize::Bool=true)
    n_lambdas = length(lambdas)
    p = size(X, 2)

    coefficients = zeros(n_lambdas, p)
    effective_df = zeros(n_lambdas)

    for (i, λ) in enumerate(lambdas)
        model = RidgeRegression(λ=λ, standardize=standardize)
        fit!(model, X, y)
        coefficients[i, :] = model.β
        effective_df[i] = model.effective_df
    end

    return (lambdas=lambdas, coefficients=coefficients, effective_df=effective_df)
end

# ==============================================================================
# Analytic Properties
# ==============================================================================

"""
    ridge_effective_df(X::AbstractMatrix, λ::Real)

Compute effective degrees of freedom for ridge regression.

From ESL Equation 3.50: The effective degrees of freedom is:

    df(λ) = trace[X(X'X + λI)⁻¹X'] = ∑ⱼ dⱼ²/(dⱼ² + λ)

where dⱼ are the singular values of X.

This provides a measure of model complexity that decreases smoothly
from p (when λ = 0) to 0 (as λ → ∞).
"""
function ridge_effective_df(X::AbstractMatrix, λ::Real)
    _, S, _ = svd(Float64.(X))
    return sum(S.^2 ./ (S.^2 .+ λ))
end

"""
    ridge_shrinkage_factor(X::AbstractMatrix, λ::Real)

Compute the shrinkage factors for ridge regression.

From ESL Equation 3.47: The ridge solution can be written as:

    β̂^ridge = ∑ⱼ uⱼ (dⱼ²/(dⱼ² + λ)) uⱼ'β̂^LS

The factors dⱼ²/(dⱼ² + λ) show how much shrinkage is applied along
each principal component direction.
"""
function ridge_shrinkage_factors(X::AbstractMatrix, λ::Real)
    _, S, _ = svd(Float64.(X))
    return S.^2 ./ (S.^2 .+ λ)
end

"""
    ridge_bias_variance(X::AbstractMatrix, y::AbstractVector, λ::Real;
                       true_β::Union{Nothing, AbstractVector}=nothing)

Analyze the bias-variance tradeoff for ridge regression.

From ESL Section 3.4.1: As λ increases:
- Bias increases (coefficients shrink toward zero)
- Variance decreases (more stable estimates)

The optimal λ balances these two effects.
"""
function ridge_bias_variance(X::AbstractMatrix, y::AbstractVector, λ::Real;
                            true_β::Union{Nothing, AbstractVector}=nothing)
    n, p = size(X)

    # Fit ridge
    model = RidgeRegression(λ=λ)
    fit!(model, X, y)

    # Estimate variance (this is an approximation)
    ŷ = predict(model, X)
    σ̂² = sum((y .- ŷ).^2) / (n - model.effective_df)

    # Variance of ridge estimator (approximate)
    # Var(β̂^ridge) ≈ σ² × (some matrix depending on X and λ)
    _, S, V = svd(Float64.(X))
    shrink = S.^2 ./ (S.^2 .+ λ)
    # This is a simplified variance measure
    variance = σ̂² * sum(shrink.^2 ./ S.^2)

    # Bias (if true_β known)
    if true_β !== nothing
        bias = norm(model.β - true_β)^2
    else
        bias = nothing
    end

    return (variance=variance, bias=bias, effective_df=model.effective_df)
end

# ==============================================================================
# Bayesian Interpretation
# ==============================================================================

"""
    ridge_bayesian(X::AbstractMatrix, y::AbstractVector;
                  prior_var::Real=1.0, noise_var::Union{Real, Nothing}=nothing)

Fit ridge regression from a Bayesian perspective.

From ESL Section 3.4.1: Ridge regression can be viewed as the posterior
mode when the prior on β is:

    β ~ N(0, τ²I)

and the likelihood is:

    y | X, β ~ N(Xβ, σ²I)

The ridge penalty λ = σ²/τ², so larger prior variance τ² means less
regularization.

# Returns
- Posterior mean (same as ridge estimate)
- Posterior covariance matrix
"""
function ridge_bayesian(X::AbstractMatrix, y::AbstractVector;
                       prior_var::Real=1.0,
                       noise_var::Union{Real, Nothing}=nothing)
    n, p = size(X)
    X_f = Float64.(X)
    y_f = Float64.(y)

    # Estimate noise variance if not provided
    if noise_var === nothing
        # Use OLS residual variance as estimate
        Q, R = qr(hcat(ones(n), X_f))
        β_ols = R \ (Matrix(Q)' * y_f)
        ŷ = hcat(ones(n), X_f) * β_ols
        noise_var = sum((y_f .- ŷ).^2) / (n - p - 1)
    end

    # λ = σ²/τ²
    λ = noise_var / prior_var

    # Fit ridge (posterior mean)
    model = RidgeRegression(λ=λ)
    fit!(model, X_f, y_f)

    # Posterior covariance (for centered X)
    X_centered = X_f .- mean(X_f, dims=1)
    XtX = X_centered' * X_centered
    posterior_precision = XtX / noise_var + I / prior_var
    posterior_cov = inv(posterior_precision)

    return (posterior_mean=model.β, posterior_cov=posterior_cov,
            intercept=model.β₀, λ=λ)
end

# ==============================================================================
# Accessor Functions
# ==============================================================================

coef(model::RidgeRegression) = model.β
intercept(model::RidgeRegression) = model.β₀
is_fitted(model::RidgeRegression) = model.fitted
n_features(model::RidgeRegression) = model.n_features
effective_degrees_of_freedom(model::RidgeRegression) = model.effective_df

function Base.show(io::IO, model::RidgeRegression)
    if model.fitted
        print(io, "RidgeRegression(λ=$(model.λ), df=$(round(model.effective_df, digits=2)))")
    else
        print(io, "RidgeRegression(λ=$(model.λ), not fitted)")
    end
end
