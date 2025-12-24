# ==============================================================================
# Generalized Additive Models (ESL Section 9.1)
# ==============================================================================
#
# GAMs extend linear models by allowing smooth nonlinear functions of each
# predictor while maintaining additivity.
#
# Reference: ESL Section 9.1 - Generalized Additive Models
# ==============================================================================

"""
    GAM <: RegressionModel{Float64}

Generalized Additive Model.

From ESL Section 9.1: GAMs model the response as:
    E[Y|X₁,...,Xₚ] = α + f₁(X₁) + f₂(X₂) + ... + fₚ(Xₚ)

where each fⱼ is a smooth function estimated from data.

# Properties
- Flexible: captures nonlinear effects
- Interpretable: each function can be examined separately
- Additive: no interactions (by default)
- Fitted via backfitting algorithm

# Fields
- `smoothers`: Type of smoother for each variable (:spline, :loess)
- `smooth_functions`: Fitted smooth functions
- `degrees_of_freedom`: Effective df for each smoother
- `intercept`: Overall mean
"""
mutable struct GAM <: RegressionModel{Float64}
    smoother_type::Symbol
    span::Float64              # For LOESS
    n_knots::Int              # For splines
    smooth_functions::Vector{Any}
    intercept::Float64
    effective_df::Vector{Float64}
    X_train::Matrix{Float64}
    fitted::Bool
    n_features::Int

    # Algorithm parameters
    max_iter::Int
    tol::Float64

    function GAM(; smoother_type::Symbol=:loess, span::Float64=0.5,
                n_knots::Int=10, max_iter::Int=100, tol::Float64=1e-6)
        smoother_type ∈ [:loess, :spline] ||
            throw(ArgumentError("smoother_type must be :loess or :spline"))

        new(smoother_type, span, n_knots, Any[], 0.0, Float64[],
            Matrix{Float64}(undef, 0, 0), false, 0, max_iter, tol)
    end
end

"""
    fit!(model::GAM, X::AbstractMatrix, y::AbstractVector)

Fit GAM using the backfitting algorithm.

From ESL Algorithm 9.1:
1. Initialize: α = mean(y), fⱼ = 0 for all j
2. Cycle until convergence:
   For j = 1,...,p:
     fⱼ = Sⱼ[y - α - ∑_{k≠j} fₖ]
     fⱼ = fⱼ - mean(fⱼ)  # Center for identifiability

The backfitting algorithm iteratively fits each fⱼ to the partial
residuals, holding other functions fixed.
"""
function fit!(model::GAM, X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real})
    n, p = size(X)
    length(y) == n || throw(DimensionMismatch("X and y must have same samples"))

    model.X_train = Float64.(X)
    model.n_features = p

    # Initialize
    model.intercept = mean(y)
    y_centered = y .- model.intercept

    # Initialize smooth functions to zero
    f = [zeros(n) for _ in 1:p]
    model.smooth_functions = Vector{Any}(undef, p)

    # Backfitting iterations
    for iter in 1:model.max_iter
        f_old = [copy(fj) for fj in f]
        max_change = 0.0

        for j in 1:p
            # Partial residuals
            partial_resid = y_centered .- sum(f[k] for k in 1:p if k != j)

            # Fit smoother to partial residuals
            if model.smoother_type == :loess
                smoother = LOESS(span=model.span)
                fit!(smoother, model.X_train[:, j], partial_resid)
                f[j] = predict(smoother, model.X_train[:, j])
                model.smooth_functions[j] = smoother
            else  # spline
                # Use smoothing spline
                knots = quantile(model.X_train[:, j],
                                range(0, 1, length=model.n_knots+2)[2:end-1])
                basis = NaturalSplineBasis(knots)
                spline_model = fit_spline(model.X_train[:, j], partial_resid, basis)
                f[j] = spline_model.fitted_values
                model.smooth_functions[j] = spline_model
            end

            # Center for identifiability
            f[j] .-= mean(f[j])

            # Track convergence
            max_change = max(max_change, maximum(abs.(f[j] .- f_old[j])))
        end

        if max_change < model.tol
            break
        end
    end

    # Estimate effective degrees of freedom
    model.effective_df = zeros(p)
    for j in 1:p
        # Approximate df from smoother
        if model.smoother_type == :loess
            model.effective_df[j] = 1 / model.span * 3  # Rough approximation
        else
            model.effective_df[j] = Float64(model.n_knots)
        end
    end

    model.fitted = true
    return model
end

function predict(model::GAM, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    size(X_new, 2) == model.n_features || throw(DimensionMismatch(
        "Expected $(model.n_features) features"))

    m = size(X_new, 1)
    ŷ = fill(model.intercept, m)

    for j in 1:model.n_features
        if model.smoother_type == :loess
            ŷ .+= predict(model.smooth_functions[j], X_new[:, j])
        else
            ŷ .+= predict_spline(model.smooth_functions[j], X_new[:, j])
        end
    end

    return ŷ
end

"""
    partial_functions(model::GAM, X::AbstractMatrix)

Evaluate each smooth function separately.

Returns matrix where column j contains fⱼ(Xⱼ).
"""
function partial_functions(model::GAM, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    m = size(X, 1)
    f_values = zeros(m, model.n_features)

    for j in 1:model.n_features
        if model.smoother_type == :loess
            f_values[:, j] = predict(model.smooth_functions[j], X[:, j])
        else
            f_values[:, j] = predict_spline(model.smooth_functions[j], X[:, j])
        end
    end

    return f_values
end

"""
    plot_smooth_functions(model::GAM, X::AbstractMatrix, feature_names=nothing)

Generate data for plotting each smooth function.

Returns a vector of NamedTuples with x and y values for each function.
"""
function plot_smooth_functions(model::GAM, X::AbstractMatrix{<:Real};
                              feature_names::Union{Nothing, AbstractVector}=nothing)
    model.fitted || throw(ErrorException("Model must be fitted first"))

    if feature_names === nothing
        feature_names = ["X$j" for j in 1:model.n_features]
    end

    plots_data = []

    for j in 1:model.n_features
        x_j = X[:, j]
        x_grid = range(minimum(x_j), maximum(x_j), length=100)

        if model.smoother_type == :loess
            y_grid = predict(model.smooth_functions[j], collect(x_grid))
        else
            y_grid = predict_spline(model.smooth_functions[j], collect(x_grid))
        end

        push!(plots_data, (
            name=feature_names[j],
            x=collect(x_grid),
            y=y_grid,
            df=model.effective_df[j]
        ))
    end

    return plots_data
end

"""
    GAMClassifier <: ClassificationModel{Int}

Generalized Additive Model for binary classification.

Uses logit link function:
    log(p/(1-p)) = α + f₁(X₁) + ... + fₚ(Xₚ)

Fitted via local scoring algorithm (IRLS with backfitting).
"""
mutable struct GAMClassifier <: ClassificationModel{Int}
    smoother_type::Symbol
    span::Float64
    n_knots::Int
    smooth_functions::Vector{Any}
    intercept::Float64
    X_train::Matrix{Float64}
    fitted::Bool
    n_features::Int
    max_iter::Int
    tol::Float64

    function GAMClassifier(; smoother_type::Symbol=:loess, span::Float64=0.5,
                          n_knots::Int=10, max_iter::Int=100, tol::Float64=1e-6)
        new(smoother_type, span, n_knots, Any[], 0.0,
            Matrix{Float64}(undef, 0, 0), false, 0, max_iter, tol)
    end
end

function fit!(model::GAMClassifier, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Integer})
    n, p = size(X)
    length(y) == n || throw(DimensionMismatch("X and y must have same samples"))

    model.X_train = Float64.(X)
    model.n_features = p
    y_f = Float64.(y)

    # Initialize with logistic regression
    model.intercept = log(mean(y_f) / (1 - mean(y_f)))
    f = [zeros(n) for _ in 1:p]
    model.smooth_functions = Vector{Any}(undef, p)

    # Local scoring (outer loop)
    for outer_iter in 1:model.max_iter
        # Current linear predictor
        η = fill(model.intercept, n) .+ sum(f)

        # Working response and weights
        μ = 1 ./ (1 .+ exp.(-η))
        μ = clamp.(μ, 1e-10, 1 - 1e-10)
        w = μ .* (1 .- μ)
        z = η .+ (y_f .- μ) ./ w

        # Backfitting on working response (inner loop)
        z_centered = z .- model.intercept

        for inner_iter in 1:10
            for j in 1:p
                partial_resid = z_centered .- sum(f[k] for k in 1:p if k != j)

                # Weighted smooth
                if model.smoother_type == :loess
                    smoother = LOESS(span=model.span)
                    # Note: simplified - should use weighted LOESS
                    fit!(smoother, model.X_train[:, j], partial_resid)
                    f[j] = predict(smoother, model.X_train[:, j])
                    model.smooth_functions[j] = smoother
                else
                    knots = quantile(model.X_train[:, j],
                                    range(0, 1, length=model.n_knots+2)[2:end-1])
                    basis = NaturalSplineBasis(knots)
                    spline_model = fit_spline(model.X_train[:, j], partial_resid, basis)
                    f[j] = spline_model.fitted_values
                    model.smooth_functions[j] = spline_model
                end

                f[j] .-= mean(f[j])
            end
        end

        # Update intercept
        η_new = fill(model.intercept, n) .+ sum(f)
        model.intercept = mean(z .- (η_new .- model.intercept))
    end

    model.fitted = true
    return model
end

function predict_proba(model::GAMClassifier, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    m = size(X_new, 1)
    η = fill(model.intercept, m)

    for j in 1:model.n_features
        if model.smoother_type == :loess
            η .+= predict(model.smooth_functions[j], X_new[:, j])
        else
            η .+= predict_spline(model.smooth_functions[j], X_new[:, j])
        end
    end

    p = 1 ./ (1 .+ exp.(-η))
    return hcat(1 .- p, p)
end

function predict(model::GAMClassifier, X_new::AbstractMatrix{<:Real})
    probs = predict_proba(model, X_new)
    return Int.(probs[:, 2] .>= 0.5)
end

# Accessor functions
is_fitted(model::GAM) = model.fitted
is_fitted(model::GAMClassifier) = model.fitted
n_features(model::GAM) = model.n_features
n_features(model::GAMClassifier) = model.n_features

function Base.show(io::IO, model::GAM)
    if model.fitted
        total_df = sum(model.effective_df)
        print(io, "GAM($(model.smoother_type), p=$(model.n_features), df≈$(round(total_df, digits=1)))")
    else
        print(io, "GAM($(model.smoother_type), not fitted)")
    end
end

export GAM, GAMClassifier, partial_functions, plot_smooth_functions
