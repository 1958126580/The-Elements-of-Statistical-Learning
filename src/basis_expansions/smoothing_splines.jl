# ==============================================================================
# Smoothing Splines (ESL Section 5.4)
# ==============================================================================

"""
    SmoothingSpline

Smoothing spline with roughness penalty.

From ESL Section 5.4: The smoothing spline minimizes:
    ∑ᵢ(yᵢ - f(xᵢ))² + λ∫[f''(t)]²dt

where λ controls the tradeoff between fit and smoothness.
"""
mutable struct SmoothingSpline
    λ::Float64
    x::Vector{Float64}
    y::Vector{Float64}
    fitted_values::Vector{Float64}
    effective_df::Float64
    fitted::Bool

    SmoothingSpline(λ::Float64=1.0) = new(λ, Float64[], Float64[], Float64[], 0.0, false)
end

"""
    fit!(model::SmoothingSpline, x::AbstractVector, y::AbstractVector)

Fit smoothing spline.

From ESL Section 5.4.1: The solution is a natural cubic spline with knots at
every unique x value. The hat matrix is S_λ = N(N'N + λΩ)⁻¹N'.
"""
function fit!(model::SmoothingSpline, x::AbstractVector, y::AbstractVector)
    n = length(x)
    model.x = Float64.(x)
    model.y = Float64.(y)

    # Sort by x
    perm = sortperm(model.x)
    x_sorted = model.x[perm]
    y_sorted = model.y[perm]

    # For computational efficiency, use cubic spline smoothing
    # via the Reinsch algorithm or QR decomposition

    # Simplified: use natural spline basis at all points
    basis = NaturalSplineBasis(x_sorted[2:end-1])
    N = basis_matrix(x_sorted, basis)

    # Penalty matrix (second derivative integrated)
    # Simplified: use ridge-like penalty
    p = size(N, 2)
    Ω = diagm(0 => ones(p))
    Ω[1, 1] = 0  # Don't penalize intercept
    Ω[2, 2] = 0  # Don't penalize linear term

    # Solve penalized least squares
    A = N' * N + model.λ * Ω
    b = N' * y_sorted

    θ = A \ b
    ŷ = N * θ

    # Restore original order
    inv_perm = invperm(perm)
    model.fitted_values = ŷ[inv_perm]

    # Effective degrees of freedom: trace of hat matrix
    S = N * ((N' * N + model.λ * Ω) \ N')
    model.effective_df = tr(S)

    model.fitted = true
    return model
end

function predict(model::SmoothingSpline, x_new::AbstractVector)
    model.fitted || throw(ErrorException("Model must be fitted first"))

    # For prediction, use interpolation
    # Simplified: use linear interpolation between fitted values
    n = length(model.x)
    m = length(x_new)
    ŷ = zeros(m)

    perm = sortperm(model.x)
    x_sorted = model.x[perm]
    f_sorted = model.fitted_values[perm]

    for i in 1:m
        xi = x_new[i]

        if xi <= x_sorted[1]
            ŷ[i] = f_sorted[1]
        elseif xi >= x_sorted[end]
            ŷ[i] = f_sorted[end]
        else
            # Find interval
            j = searchsortedlast(x_sorted, xi)
            t = (xi - x_sorted[j]) / (x_sorted[j+1] - x_sorted[j])
            ŷ[i] = (1 - t) * f_sorted[j] + t * f_sorted[j+1]
        end
    end

    return ŷ
end

"""
    cv_smoothing_spline(x, y; lambdas=10.0 .^ range(-4, 4, length=50), k=10)

Select λ for smoothing spline via cross-validation.
"""
function cv_smoothing_spline(x::AbstractVector, y::AbstractVector;
                            lambdas=10.0 .^ range(-4, 4, length=50),
                            k::Int=10)
    n = length(x)
    folds = partition_indices(n, k)
    cv_errors = zeros(length(lambdas))

    for (i, λ) in enumerate(lambdas)
        fold_errors = Float64[]

        for (fold, test_idx) in enumerate(folds)
            train_idx = vcat([folds[j] for j in 1:k if j != fold]...)

            model = SmoothingSpline(λ)
            fit!(model, x[train_idx], y[train_idx])
            ŷ = predict(model, x[test_idx])
            push!(fold_errors, mean((y[test_idx] .- ŷ).^2))
        end

        cv_errors[i] = mean(fold_errors)
    end

    opt_idx = argmin(cv_errors)
    return (λ=lambdas[opt_idx], cv_errors=cv_errors, lambdas=lambdas)
end

export SmoothingSpline, fit!, predict, cv_smoothing_spline
