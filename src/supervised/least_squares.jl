# ==============================================================================
# Least Squares Regression (ESL Chapter 2)
# ==============================================================================
#
# This file implements basic least squares regression as introduced in ESL
# Chapter 2. This serves as the foundation for understanding linear methods.
#
# Reference: ESL Section 2.3.1 - Linear Models and Least Squares
# ==============================================================================

"""
    LeastSquares <: RegressionModel{Float64}

Basic least squares regression model.

From ESL Section 2.3.1: Given a vector of inputs X^T = (X₁, X₂, ..., Xₚ),
we predict the output Y via the model:

    Ŷ = β̂₀ + ∑ⱼ Xⱼβ̂ⱼ

The coefficients are chosen to minimize the residual sum of squares:

    RSS(β) = ∑ᵢ(yᵢ - β₀ - ∑ⱼxᵢⱼβⱼ)²

The solution can be written in matrix notation as:

    β̂ = (X^TX)⁻¹X^Ty

# Fields
- `β::Vector{Float64}`: Coefficient vector (excluding intercept)
- `β₀::Float64`: Intercept term
- `fitted::Bool`: Whether the model has been fitted
- `fit_intercept::Bool`: Whether to fit an intercept term

# Mathematical Details

The least squares solution is the linear projection of y onto the column
space of X. The fitted values are:

    ŷ = Xβ̂ = X(X^TX)⁻¹X^Ty = Hy

where H = X(X^TX)⁻¹X^T is the "hat matrix" that maps y to ŷ.

The residuals ê = y - ŷ are orthogonal to the column space of X:
    X^Tê = 0

# Example
```julia
# Generate data
X = randn(100, 3)
β_true = [1.0, -2.0, 0.5]
y = X * β_true + 0.1 * randn(100)

# Fit model
model = LeastSquares()
fit!(model, X, y)

# Predictions
ŷ = predict(model, X)

# Access coefficients
println("Coefficients: ", model.β)
println("Intercept: ", model.β₀)
```
"""
mutable struct LeastSquares <: RegressionModel{Float64}
    β::Vector{Float64}
    β₀::Float64
    fitted::Bool
    fit_intercept::Bool

    # Additional diagnostic information
    residuals::Vector{Float64}
    rss::Float64
    tss::Float64
    r_squared::Float64
    n_samples::Int
    n_features::Int

    function LeastSquares(; fit_intercept::Bool=true)
        new(Float64[], 0.0, false, fit_intercept,
            Float64[], 0.0, 0.0, 0.0, 0, 0)
    end
end

"""
    fit!(model::LeastSquares, X::AbstractMatrix, y::AbstractVector)

Fit the least squares model to training data.

# Algorithm
1. If fit_intercept=true, center the data (subtract means)
2. Solve the normal equations using QR decomposition for numerical stability
3. Compute residuals and R² for diagnostics

The QR decomposition approach solves X = QR, then:
    β̂ = R⁻¹Q^Ty

This is more stable than directly computing (X^TX)⁻¹X^Ty.

# Arguments
- `model`: LeastSquares model to fit
- `X`: Feature matrix (n × p)
- `y`: Target vector (n,)

# Returns
- `model`: The fitted model (modified in place)
"""
function fit!(model::LeastSquares, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Real})
    n, p = size(X)
    length(y) == n || throw(DimensionMismatch(
        "X has $n samples but y has $(length(y)) samples"))

    model.n_samples = n
    model.n_features = p

    # Convert to Float64 for numerical stability
    X_f = Float64.(X)
    y_f = Float64.(y)

    if model.fit_intercept
        # Center the data
        X_mean = vec(mean(X_f, dims=1))
        y_mean = mean(y_f)
        X_centered = X_f .- X_mean'
        y_centered = y_f .- y_mean

        # Solve using QR decomposition
        # This is more stable than normal equations
        Q, R = qr(X_centered)
        model.β = R \ (Matrix(Q)' * y_centered)

        # Compute intercept
        model.β₀ = y_mean - dot(X_mean, model.β)
    else
        # No intercept - fit directly
        Q, R = qr(X_f)
        model.β = R \ (Matrix(Q)' * y_f)
        model.β₀ = 0.0
    end

    # Compute fitted values and residuals
    ŷ = X_f * model.β .+ model.β₀
    model.residuals = y_f .- ŷ

    # Compute RSS and TSS
    model.rss = sum(model.residuals.^2)
    model.tss = sum((y_f .- mean(y_f)).^2)

    # Compute R²
    model.r_squared = model.tss > 0 ? 1 - model.rss / model.tss : 1.0

    model.fitted = true
    return model
end

"""
    predict(model::LeastSquares, X::AbstractMatrix)

Generate predictions for new data.

# Arguments
- `model`: Fitted LeastSquares model
- `X`: Feature matrix (n_new × p)

# Returns
- `ŷ`: Predicted values (n_new,)
"""
function predict(model::LeastSquares, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    size(X, 2) == model.n_features || throw(DimensionMismatch(
        "Expected $(model.n_features) features, got $(size(X, 2))"))

    return X * model.β .+ model.β₀
end

# Single observation prediction
function predict(model::LeastSquares, x::AbstractVector{<:Real})
    return predict(model, reshape(x, 1, :))[1]
end

"""
    residuals(model::LeastSquares)

Get the residuals from the fitted model.
"""
residuals(model::LeastSquares) = model.fitted ? model.residuals :
    throw(ErrorException("Model must be fitted first"))

"""
    r_squared(model::LeastSquares)

Get the R² (coefficient of determination) from the fitted model.
"""
r_squared(model::LeastSquares) = model.fitted ? model.r_squared :
    throw(ErrorException("Model must be fitted first"))

"""
    coef(model::LeastSquares)

Get the coefficient vector (excluding intercept).
"""
coef(model::LeastSquares) = model.fitted ? model.β :
    throw(ErrorException("Model must be fitted first"))

"""
    intercept(model::LeastSquares)

Get the intercept term.
"""
intercept(model::LeastSquares) = model.fitted ? model.β₀ :
    throw(ErrorException("Model must be fitted first"))

"""
    is_fitted(model::LeastSquares)

Check if the model has been fitted.
"""
is_fitted(model::LeastSquares) = model.fitted

"""
    n_features(model::LeastSquares)

Get the number of features in the fitted model.
"""
n_features(model::LeastSquares) = model.fitted ? model.n_features : nothing

# ==============================================================================
# Statistical Inference for Least Squares
# ==============================================================================

"""
    LeastSquaresInference

Container for inference results from least squares regression.

# Fields
- `se::Vector{Float64}`: Standard errors of coefficients
- `t_stats::Vector{Float64}`: t-statistics
- `p_values::Vector{Float64}`: Two-sided p-values
- `conf_int::Matrix{Float64}`: Confidence intervals (p × 2)
- `σ̂²::Float64`: Estimated error variance
- `df::Int`: Degrees of freedom
"""
struct LeastSquaresInference
    se::Vector{Float64}
    t_stats::Vector{Float64}
    p_values::Vector{Float64}
    conf_int::Matrix{Float64}
    σ̂²::Float64
    df::Int
end

"""
    inference(model::LeastSquares, X::AbstractMatrix; α=0.05)

Compute standard errors, t-statistics, and confidence intervals.

From ESL Section 3.2: Under the assumption that the errors εᵢ are
independent with constant variance σ², the least squares estimator has:

    Var(β̂) = (X^TX)⁻¹σ²

The standard errors are the square roots of the diagonal elements.

# Arguments
- `model`: Fitted LeastSquares model
- `X`: Feature matrix used for fitting
- `α`: Significance level for confidence intervals

# Returns
- `LeastSquaresInference` struct with all inference results
"""
function inference(model::LeastSquares, X::AbstractMatrix{<:Real}; α=0.05)
    model.fitted || throw(ErrorException("Model must be fitted first"))

    n, p = size(X)
    X_f = Float64.(X)

    if model.fit_intercept
        X_design = hcat(ones(n), X_f)
        p_total = p + 1
    else
        X_design = X_f
        p_total = p
    end

    # Degrees of freedom
    df = n - p_total

    # Estimate error variance: σ̂² = RSS / (n - p)
    σ̂² = model.rss / df

    # Variance-covariance matrix of β̂
    XtX_inv = safe_inverse(X_design' * X_design)
    var_β = XtX_inv * σ̂²

    # Standard errors
    se = sqrt.(diag(var_β))

    # Full coefficient vector (including intercept if fitted)
    if model.fit_intercept
        β_full = vcat(model.β₀, model.β)
    else
        β_full = model.β
    end

    # t-statistics
    t_stats = β_full ./ se

    # p-values (two-sided)
    t_dist = TDist(df)
    p_values = 2 .* (1 .- cdf.(t_dist, abs.(t_stats)))

    # Confidence intervals
    t_crit = quantile(t_dist, 1 - α/2)
    conf_int = hcat(β_full .- t_crit .* se,
                    β_full .+ t_crit .* se)

    return LeastSquaresInference(se, t_stats, p_values, conf_int, σ̂², df)
end

"""
    summary(model::LeastSquares, X::AbstractMatrix)

Print a summary of the fitted model, similar to R's summary.lm().
"""
function Base.summary(model::LeastSquares, X::AbstractMatrix)
    model.fitted || throw(ErrorException("Model must be fitted first"))

    inf = inference(model, X)

    println("Least Squares Regression Summary")
    println("=" ^ 60)
    println()

    println("Residuals:")
    q = quantile(model.residuals, [0.0, 0.25, 0.5, 0.75, 1.0])
    println("   Min      1Q  Median      3Q     Max")
    println(@sprintf("%7.3f %7.3f %7.3f %7.3f %7.3f", q...))
    println()

    println("Coefficients:")
    println("              Estimate  Std.Error  t-value   Pr(>|t|)")
    println("-" ^ 60)

    if model.fit_intercept
        println(@sprintf("(Intercept) %10.4f %10.4f %8.3f %10.4f",
                        model.β₀, inf.se[1], inf.t_stats[1], inf.p_values[1]))
        for j in 1:length(model.β)
            println(@sprintf("X%-10d %10.4f %10.4f %8.3f %10.4f",
                            j, model.β[j], inf.se[j+1], inf.t_stats[j+1],
                            inf.p_values[j+1]))
        end
    else
        for j in 1:length(model.β)
            println(@sprintf("X%-10d %10.4f %10.4f %8.3f %10.4f",
                            j, model.β[j], inf.se[j], inf.t_stats[j],
                            inf.p_values[j]))
        end
    end
    println("-" ^ 60)
    println()

    println(@sprintf("Residual standard error: %.4f on %d degrees of freedom",
                    sqrt(inf.σ̂²), inf.df))
    println(@sprintf("R-squared: %.4f", model.r_squared))
end

# ==============================================================================
# Weighted Least Squares
# ==============================================================================

"""
    WeightedLeastSquares <: RegressionModel{Float64}

Weighted least squares regression.

From ESL Section 3.2.4: When observations have different variances
Var(εᵢ) = σ²/wᵢ, we use weighted least squares to obtain efficient
estimates.

The weighted least squares solution minimizes:

    ∑ᵢ wᵢ(yᵢ - β₀ - ∑ⱼxᵢⱼβⱼ)²

# Fields
- `β::Vector{Float64}`: Coefficient vector
- `β₀::Float64`: Intercept
- `weights::Vector{Float64}`: Sample weights
- `fitted::Bool`: Whether model is fitted
- `fit_intercept::Bool`: Whether to fit intercept

# Example
```julia
# Generate heteroscedastic data
X = randn(100, 3)
y = X * [1.0, -2.0, 0.5] + randn(100) .* (1 .+ abs.(X[:, 1]))
weights = 1 ./ (1 .+ abs.(X[:, 1])).^2

model = WeightedLeastSquares()
fit!(model, X, y, weights)
```
"""
mutable struct WeightedLeastSquares <: RegressionModel{Float64}
    β::Vector{Float64}
    β₀::Float64
    weights::Vector{Float64}
    fitted::Bool
    fit_intercept::Bool
    n_samples::Int
    n_features::Int

    function WeightedLeastSquares(; fit_intercept::Bool=true)
        new(Float64[], 0.0, Float64[], false, fit_intercept, 0, 0)
    end
end

"""
    fit!(model::WeightedLeastSquares, X::AbstractMatrix, y::AbstractVector,
         weights::AbstractVector)

Fit weighted least squares model.

# Algorithm
Transform the problem to ordinary least squares:
- Let W = diag(√w₁, ..., √wₙ)
- Solve the OLS problem: Wy = WXβ

# Arguments
- `model`: WeightedLeastSquares model
- `X`: Feature matrix
- `y`: Target vector
- `weights`: Sample weights (positive)
"""
function fit!(model::WeightedLeastSquares, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Real}, weights::AbstractVector{<:Real})
    n, p = size(X)
    length(y) == n || throw(DimensionMismatch("X and y must have same samples"))
    length(weights) == n || throw(DimensionMismatch("weights must match samples"))
    all(weights .> 0) || throw(ArgumentError("weights must be positive"))

    model.n_samples = n
    model.n_features = p
    model.weights = Float64.(weights)

    # Transform to OLS
    sqrt_w = sqrt.(model.weights)
    X_w = X .* sqrt_w
    y_w = y .* sqrt_w

    if model.fit_intercept
        # Add weighted intercept column
        X_design = hcat(sqrt_w, X_w)
    else
        X_design = X_w
    end

    # Solve weighted normal equations
    Q, R = qr(X_design)
    β_all = R \ (Matrix(Q)' * y_w)

    if model.fit_intercept
        model.β₀ = β_all[1]
        model.β = β_all[2:end]
    else
        model.β₀ = 0.0
        model.β = β_all
    end

    model.fitted = true
    return model
end

function predict(model::WeightedLeastSquares, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    return X * model.β .+ model.β₀
end

coef(model::WeightedLeastSquares) = model.β
intercept(model::WeightedLeastSquares) = model.β₀
is_fitted(model::WeightedLeastSquares) = model.fitted
n_features(model::WeightedLeastSquares) = model.n_features

# ==============================================================================
# Multiple Response Regression
# ==============================================================================

"""
    MultiResponseLeastSquares <: RegressionModel{Vector{Float64}}

Least squares for multiple response variables.

When there are K response variables Y₁, ..., Yₖ, we can fit separate
regressions or a multivariate regression. Here we fit separate regressions
for simplicity, though they share the same design matrix.

# Fields
- `β::Matrix{Float64}`: Coefficient matrix (p × K)
- `β₀::Vector{Float64}`: Intercept vector (K,)
- `fitted::Bool`: Whether model is fitted
- `fit_intercept::Bool`: Whether to fit intercept
"""
mutable struct MultiResponseLeastSquares <: RegressionModel{Vector{Float64}}
    β::Matrix{Float64}
    β₀::Vector{Float64}
    fitted::Bool
    fit_intercept::Bool
    n_samples::Int
    n_features::Int
    n_responses::Int

    function MultiResponseLeastSquares(; fit_intercept::Bool=true)
        new(Matrix{Float64}(undef, 0, 0), Float64[], false, fit_intercept, 0, 0, 0)
    end
end

"""
    fit!(model::MultiResponseLeastSquares, X::AbstractMatrix, Y::AbstractMatrix)

Fit multiresponse regression.

# Arguments
- `model`: MultiResponseLeastSquares model
- `X`: Feature matrix (n × p)
- `Y`: Response matrix (n × K)
"""
function fit!(model::MultiResponseLeastSquares, X::AbstractMatrix{<:Real},
             Y::AbstractMatrix{<:Real})
    n, p = size(X)
    size(Y, 1) == n || throw(DimensionMismatch("X and Y must have same samples"))

    model.n_samples = n
    model.n_features = p
    model.n_responses = size(Y, 2)

    X_f = Float64.(X)
    Y_f = Float64.(Y)

    if model.fit_intercept
        X_mean = vec(mean(X_f, dims=1))
        Y_mean = vec(mean(Y_f, dims=1))
        X_centered = X_f .- X_mean'

        Q, R = qr(X_centered)
        model.β = R \ (Matrix(Q)' * (Y_f .- Y_mean'))
        model.β₀ = Y_mean .- X_mean' * model.β |> vec
    else
        Q, R = qr(X_f)
        model.β = R \ (Matrix(Q)' * Y_f)
        model.β₀ = zeros(model.n_responses)
    end

    model.fitted = true
    return model
end

function predict(model::MultiResponseLeastSquares, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    return X * model.β .+ model.β₀'
end

is_fitted(model::MultiResponseLeastSquares) = model.fitted
