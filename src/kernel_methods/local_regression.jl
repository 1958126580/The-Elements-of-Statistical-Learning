# ==============================================================================
# Local Linear Regression (ESL Section 6.1.1)
# ==============================================================================
#
# Local linear regression reduces boundary bias by fitting locally weighted
# linear functions instead of constants.
#
# Reference: ESL Section 6.1.1 - Local Linear Regression
# ==============================================================================

"""
    LocalLinearRegression <: RegressionModel{Float64}

Local linear regression smoother (LOESS/LOWESS).

From ESL Section 6.1.1: Local linear regression fits a weighted least squares
line at each target point x₀:

    minimize ∑ᵢ Kλ(x₀, xᵢ)[yᵢ - α(x₀) - β(x₀)xᵢ]²

The estimate at x₀ is then:
    f̂(x₀) = α̂(x₀) + β̂(x₀)x₀

# Advantages over Nadaraya-Watson
- Exactly corrects boundary bias to first order
- Adapts better to design with varying density
- Equivalent to a kernel smoother with effective kernel that sums to 1
  and whose weighted mean is exactly x₀

# Properties
- Reduces boundary bias compared to local constant
- Design-adaptive
- Smooth output
- More computationally expensive than local constant

# Fields
- `kernel::AbstractKernel`: Kernel function with bandwidth
- `x::Vector{Float64}`: Training x values
- `y::Vector{Float64}`: Training y values
"""
mutable struct LocalLinearRegression <: RegressionModel{Float64}
    kernel::AbstractKernel
    x::Vector{Float64}
    y::Vector{Float64}
    fitted::Bool

    LocalLinearRegression(kernel::AbstractKernel=TricubeKernel(1.0)) =
        new(kernel, Float64[], Float64[], false)
end

"""
    fit!(model::LocalLinearRegression, x::AbstractVector, y::AbstractVector)

Fit local linear regression by storing training data.
"""
function fit!(model::LocalLinearRegression, x::AbstractVector{<:Real},
             y::AbstractVector{<:Real})
    length(x) == length(y) || throw(DimensionMismatch("x and y must have same length"))

    model.x = Float64.(x)
    model.y = Float64.(y)
    model.fitted = true
    return model
end

"""
    predict(model::LocalLinearRegression, x_new::AbstractVector)

Predict at new x values using local linear fits.

At each x₀, solves the weighted least squares problem:
    [∑wᵢ    ∑wᵢxᵢ  ][α]   [∑wᵢyᵢ   ]
    [∑wᵢxᵢ  ∑wᵢxᵢ² ][β] = [∑wᵢxᵢyᵢ]

Then f̂(x₀) = α + βx₀.
"""
function predict(model::LocalLinearRegression, x_new::AbstractVector{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    m = length(x_new)
    ŷ = zeros(m)

    for i in 1:m
        x0 = x_new[i]
        w = weights(model.kernel, model.x, x0)

        # Weighted sums for normal equations
        sw = sum(w)
        if sw < 1e-10
            ŷ[i] = mean(model.y)
            continue
        end

        swx = dot(w, model.x)
        swx2 = dot(w, model.x.^2)
        swy = dot(w, model.y)
        swxy = dot(w, model.x .* model.y)

        # Solve 2x2 system
        det_val = sw * swx2 - swx^2

        if abs(det_val) < 1e-10
            # Fallback to weighted mean
            ŷ[i] = swy / sw
        else
            α = (swx2 * swy - swx * swxy) / det_val
            β = (sw * swxy - swx * swy) / det_val
            ŷ[i] = α + β * x0
        end
    end

    return ŷ
end

function predict(model::LocalLinearRegression, x0::Real)
    return predict(model, [x0])[1]
end

"""
    hat_matrix(model::LocalLinearRegression)

Compute the smoothing matrix S.

For local linear regression, the effective kernel at xᵢ for predicting
at x₀ depends on the design points in a more complex way than
Nadaraya-Watson.
"""
function hat_matrix(model::LocalLinearRegression)
    model.fitted || throw(ErrorException("Model must be fitted first"))

    n = length(model.x)
    S = zeros(n, n)

    for i in 1:n
        x0 = model.x[i]
        w = weights(model.kernel, model.x, x0)

        sw = sum(w)
        if sw < 1e-10
            S[i, :] .= 1/n
            continue
        end

        swx = dot(w, model.x)
        swx2 = dot(w, model.x.^2)

        det_val = sw * swx2 - swx^2

        if abs(det_val) < 1e-10
            S[i, :] = w ./ sw
        else
            # Effective kernel weights
            for j in 1:n
                b_j = sw * (model.x[j] - x0) - swx * (1 - (model.x[j] - x0) * swx / swx2)
                # Simplified: compute directly from influence on fit
                xj = model.x[j]
                S[i, j] = w[j] * (swx2 - swx * (xj - x0) + sw * (x0 - xj)^2 + swx * xj - sw * x0 * xj)
            end
            # Normalize
            S[i, :] ./= det_val
        end
    end

    # Recompute properly using direct differentiation
    # S[i,j] = ∂ŷᵢ/∂yⱼ
    for i in 1:n
        x0 = model.x[i]
        w = weights(model.kernel, model.x, x0)

        sw = sum(w)
        if sw < 1e-10
            S[i, :] .= 1/n
            continue
        end

        swx = dot(w, model.x)
        swx2 = dot(w, model.x.^2)
        det_val = sw * swx2 - swx^2

        if abs(det_val) < 1e-10
            S[i, :] = w ./ sw
        else
            for j in 1:n
                # ∂α/∂yⱼ = (swx2 * wⱼ - swx * wⱼxⱼ) / det
                # ∂β/∂yⱼ = (sw * wⱼxⱼ - swx * wⱼ) / det
                # ∂ŷᵢ/∂yⱼ = ∂α/∂yⱼ + x0 * ∂β/∂yⱼ
                xj = model.x[j]
                da_dyj = (swx2 * w[j] - swx * w[j] * xj) / det_val
                db_dyj = (sw * w[j] * xj - swx * w[j]) / det_val
                S[i, j] = da_dyj + x0 * db_dyj
            end
        end
    end

    return S
end

"""
    effective_df(model::LocalLinearRegression)

Compute effective degrees of freedom: tr(S).
"""
function effective_df(model::LocalLinearRegression)
    S = hat_matrix(model)
    return tr(S)
end

# ==============================================================================
# LOESS / LOWESS Implementation
# ==============================================================================

"""
    LOESS <: RegressionModel{Float64}

Locally Estimated Scatterplot Smoothing (Cleveland, 1979).

LOESS uses a nearest-neighbor approach to determine bandwidth, making it
adaptive to local data density.

# Fields
- `span::Float64`: Fraction of data to use in each local fit (0 < span ≤ 1)
- `degree::Int`: Degree of local polynomial (1 or 2)
- `robustness_iters::Int`: Number of robustness iterations
"""
mutable struct LOESS <: RegressionModel{Float64}
    span::Float64
    degree::Int
    robustness_iters::Int
    x::Vector{Float64}
    y::Vector{Float64}
    robustness_weights::Vector{Float64}
    fitted::Bool

    function LOESS(; span::Float64=0.75, degree::Int=1, robustness_iters::Int=0)
        0 < span ≤ 1 || throw(ArgumentError("span must be in (0, 1]"))
        degree ∈ [1, 2] || throw(ArgumentError("degree must be 1 or 2"))

        new(span, degree, robustness_iters, Float64[], Float64[], Float64[], false)
    end
end

"""
    fit!(model::LOESS, x::AbstractVector, y::AbstractVector)

Fit LOESS model with optional robustness iterations.

Robustness iterations use bisquare weights based on residuals to
downweight outliers:
    rᵢ = |yᵢ - ŷᵢ|
    δᵢ = B(rᵢ / (6 × median(r)))

where B(u) = (1-u²)² for |u| < 1, 0 otherwise.
"""
function fit!(model::LOESS, x::AbstractVector{<:Real}, y::AbstractVector{<:Real})
    n = length(x)
    length(y) == n || throw(DimensionMismatch("x and y must have same length"))

    model.x = Float64.(x)
    model.y = Float64.(y)
    model.robustness_weights = ones(n)

    # Initial fit
    if model.robustness_iters > 0
        for iter in 1:model.robustness_iters
            # Compute fitted values with current weights
            ŷ = _loess_predict_internal(model, model.x)

            # Compute residuals
            r = abs.(model.y .- ŷ)
            s = 6 * median(r)

            # Update robustness weights (bisquare)
            for i in 1:n
                u = r[i] / s
                model.robustness_weights[i] = u < 1 ? (1 - u^2)^2 : 0.0
            end
        end
    end

    model.fitted = true
    return model
end

function _loess_predict_internal(model::LOESS, x_new::AbstractVector)
    n = length(model.x)
    m = length(x_new)
    k = ceil(Int, model.span * n)  # Number of neighbors

    ŷ = zeros(m)

    for i in 1:m
        x0 = x_new[i]

        # Find k nearest neighbors
        distances = abs.(model.x .- x0)
        sorted_idx = sortperm(distances)
        neighbor_idx = sorted_idx[1:k]

        # Maximum distance for tricube kernel
        h = distances[sorted_idx[k]]

        # Compute tricube weights
        w = zeros(n)
        for j in neighbor_idx
            u = distances[j] / max(h, 1e-10)
            if u < 1
                w[j] = (1 - u^3)^3
            end
        end

        # Apply robustness weights
        w .*= model.robustness_weights

        # Fit local polynomial
        if model.degree == 1
            # Local linear
            sw = sum(w)
            if sw < 1e-10
                ŷ[i] = mean(model.y)
                continue
            end

            swx = dot(w, model.x)
            swx2 = dot(w, model.x.^2)
            swy = dot(w, model.y)
            swxy = dot(w, model.x .* model.y)

            det_val = sw * swx2 - swx^2

            if abs(det_val) < 1e-10
                ŷ[i] = swy / sw
            else
                α = (swx2 * swy - swx * swxy) / det_val
                β = (sw * swxy - swx * swy) / det_val
                ŷ[i] = α + β * x0
            end
        else
            # Local quadratic
            W = Diagonal(w)
            X_local = hcat(ones(n), model.x, model.x.^2)

            XtWX = X_local' * W * X_local
            XtWy = X_local' * W * model.y

            try
                θ = XtWX \ XtWy
                ŷ[i] = θ[1] + θ[2] * x0 + θ[3] * x0^2
            catch
                ŷ[i] = mean(model.y)
            end
        end
    end

    return ŷ
end

function predict(model::LOESS, x_new::AbstractVector{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    return _loess_predict_internal(model, x_new)
end

function predict(model::LOESS, x0::Real)
    return predict(model, [x0])[1]
end

"""
    cv_loess(x::AbstractVector, y::AbstractVector;
            spans=0.1:0.1:0.9, degree=1, k=10)

Select optimal span for LOESS via cross-validation.
"""
function cv_loess(x::AbstractVector, y::AbstractVector;
                 spans=0.1:0.1:0.9, degree::Int=1, k::Int=10,
                 rng::AbstractRNG=Random.GLOBAL_RNG)
    n = length(x)
    folds = partition_indices(n, k; rng=rng)

    cv_errors = zeros(length(spans))

    for (i, span) in enumerate(spans)
        fold_errors = Float64[]

        for (fold, test_idx) in enumerate(folds)
            train_idx = vcat([folds[j] for j in 1:k if j != fold]...)

            model = LOESS(span=span, degree=degree)
            fit!(model, x[train_idx], y[train_idx])
            ŷ = predict(model, x[test_idx])
            push!(fold_errors, mean((y[test_idx] .- ŷ).^2))
        end

        cv_errors[i] = mean(fold_errors)
    end

    opt_idx = argmin(cv_errors)
    return (span=collect(spans)[opt_idx], cv_errors=cv_errors, spans=collect(spans))
end

# Accessor functions
is_fitted(model::LocalLinearRegression) = model.fitted
is_fitted(model::LOESS) = model.fitted

function Base.show(io::IO, model::LocalLinearRegression)
    h = model.kernel.bandwidth
    if model.fitted
        n = length(model.x)
        print(io, "LocalLinearRegression(h=$h, n=$n)")
    else
        print(io, "LocalLinearRegression(h=$h, not fitted)")
    end
end

function Base.show(io::IO, model::LOESS)
    if model.fitted
        n = length(model.x)
        print(io, "LOESS(span=$(model.span), degree=$(model.degree), n=$n)")
    else
        print(io, "LOESS(span=$(model.span), degree=$(model.degree), not fitted)")
    end
end

export LocalLinearRegression, LOESS, cv_loess
