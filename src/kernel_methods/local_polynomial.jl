# ==============================================================================
# Local Polynomial Regression (ESL Section 6.1.2)
# ==============================================================================
#
# Local polynomial regression generalizes local linear regression to higher
# degrees, providing better bias correction in some situations.
#
# Reference: ESL Section 6.1.2 - Local Polynomial Regression
# ==============================================================================

"""
    LocalPolynomialRegression <: RegressionModel{Float64}

Local polynomial regression of arbitrary degree.

From ESL Section 6.1.2: Local polynomial regression fits a polynomial of
degree d at each target point x₀ using weighted least squares:

    minimize ∑ᵢ Kλ(x₀, xᵢ)[yᵢ - ∑ⱼ βⱼ(x₀)(xᵢ - x₀)ʲ]²

The estimate at x₀ is:
    f̂(x₀) = β̂₀(x₀)

# Properties by Degree
- d=0: Nadaraya-Watson (local constant) - boundary bias
- d=1: Local linear - corrects first-order boundary bias
- d=2: Local quadratic - can capture curvature better but more variance

# Bias-Variance Tradeoff
- Higher degree reduces bias (especially at boundaries)
- Higher degree increases variance
- Odd degrees preferred (d=1, 3) for boundary bias correction

# Fields
- `kernel::AbstractKernel`: Kernel function with bandwidth
- `degree::Int`: Polynomial degree
- `x::Vector{Float64}`: Training x values
- `y::Vector{Float64}`: Training y values
"""
mutable struct LocalPolynomialRegression <: RegressionModel{Float64}
    kernel::AbstractKernel
    degree::Int
    x::Vector{Float64}
    y::Vector{Float64}
    fitted::Bool

    function LocalPolynomialRegression(kernel::AbstractKernel=GaussianKernel(1.0);
                                       degree::Int=1)
        degree ≥ 0 || throw(ArgumentError("degree must be non-negative"))
        new(kernel, degree, Float64[], Float64[], false)
    end
end

"""
    fit!(model::LocalPolynomialRegression, x::AbstractVector, y::AbstractVector)

Fit local polynomial regression by storing training data.
"""
function fit!(model::LocalPolynomialRegression, x::AbstractVector{<:Real},
             y::AbstractVector{<:Real})
    length(x) == length(y) || throw(DimensionMismatch("x and y must have same length"))

    model.x = Float64.(x)
    model.y = Float64.(y)
    model.fitted = true
    return model
end

"""
    predict(model::LocalPolynomialRegression, x_new::AbstractVector)

Predict at new x values using local polynomial fits.

For each x₀, fits the weighted polynomial:
    ŷ = Xβ where X has columns (1, x-x₀, (x-x₀)², ..., (x-x₀)^d)
    β = (X'WX)⁻¹X'Wy

The prediction is β₀ (the intercept term).
"""
function predict(model::LocalPolynomialRegression, x_new::AbstractVector{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    n = length(model.x)
    m = length(x_new)
    d = model.degree
    ŷ = zeros(m)

    for i in 1:m
        x0 = x_new[i]
        w = weights(model.kernel, model.x, x0)

        # Build local design matrix centered at x0
        X_local = zeros(n, d + 1)
        for j in 0:d
            X_local[:, j + 1] = (model.x .- x0).^j
        end

        # Weighted least squares
        W = Diagonal(w)
        XtWX = X_local' * W * X_local
        XtWy = X_local' * W * model.y

        # Regularize if needed
        XtWX += 1e-10 * I(d + 1)

        try
            β = XtWX \ XtWy
            ŷ[i] = β[1]  # Intercept is the prediction at x0
        catch
            # Fallback to weighted mean
            s = sum(w)
            ŷ[i] = s > 0 ? dot(w, model.y) / s : mean(model.y)
        end
    end

    return ŷ
end

function predict(model::LocalPolynomialRegression, x0::Real)
    return predict(model, [x0])[1]
end

"""
    predict_derivative(model::LocalPolynomialRegression, x_new::AbstractVector, order::Int=1)

Estimate derivatives of the regression function.

From ESL: Local polynomial regression of degree d automatically provides
estimates of derivatives up to order d. The k-th derivative estimate at x₀
is k! × β̂ₖ(x₀).
"""
function predict_derivative(model::LocalPolynomialRegression,
                           x_new::AbstractVector{<:Real}, order::Int=1)
    model.fitted || throw(ErrorException("Model must be fitted first"))
    order ≤ model.degree || throw(ArgumentError(
        "Cannot estimate derivative of order $order with degree $(model.degree) polynomial"))

    n = length(model.x)
    m = length(x_new)
    d = model.degree
    derivatives = zeros(m)

    for i in 1:m
        x0 = x_new[i]
        w = weights(model.kernel, model.x, x0)

        # Build local design matrix
        X_local = zeros(n, d + 1)
        for j in 0:d
            X_local[:, j + 1] = (model.x .- x0).^j
        end

        W = Diagonal(w)
        XtWX = X_local' * W * X_local + 1e-10 * I(d + 1)
        XtWy = X_local' * W * model.y

        try
            β = XtWX \ XtWy
            # k-th derivative is k! × βₖ
            derivatives[i] = factorial(order) * β[order + 1]
        catch
            derivatives[i] = 0.0
        end
    end

    return derivatives
end

"""
    hat_matrix(model::LocalPolynomialRegression)

Compute the smoothing matrix S.
"""
function hat_matrix(model::LocalPolynomialRegression)
    model.fitted || throw(ErrorException("Model must be fitted first"))

    n = length(model.x)
    d = model.degree
    S = zeros(n, n)

    for i in 1:n
        x0 = model.x[i]
        w = weights(model.kernel, model.x, x0)

        X_local = zeros(n, d + 1)
        for j in 0:d
            X_local[:, j + 1] = (model.x .- x0).^j
        end

        W = Diagonal(w)
        XtWX = X_local' * W * X_local + 1e-10 * I(d + 1)

        try
            XtWX_inv = inv(XtWX)
            # e₁ = [1, 0, ..., 0]
            e1 = zeros(d + 1)
            e1[1] = 1.0

            # S[i, :] = e₁'(X'WX)⁻¹X'W
            S[i, :] = (e1' * XtWX_inv * X_local' * W)'
        catch
            S[i, :] = w ./ sum(w)
        end
    end

    return S
end

"""
    effective_df(model::LocalPolynomialRegression)

Compute effective degrees of freedom: tr(S).
"""
function effective_df(model::LocalPolynomialRegression)
    S = hat_matrix(model)
    return tr(S)
end

"""
    equivalent_kernel(model::LocalPolynomialRegression, x0::Real)

Compute the equivalent kernel at target point x0.

From ESL: Local polynomial regression can be represented as a linear smoother
f̂(x₀) = ∑ᵢ lᵢ(x₀)yᵢ, where lᵢ(x₀) is the equivalent kernel.

For local polynomial of degree d:
    l(x₀) = e₁'(X'WX)⁻¹X'W

This equivalent kernel shows how much weight each observation receives.
"""
function equivalent_kernel(model::LocalPolynomialRegression, x0::Real)
    model.fitted || throw(ErrorException("Model must be fitted first"))

    n = length(model.x)
    d = model.degree
    w = weights(model.kernel, model.x, x0)

    X_local = zeros(n, d + 1)
    for j in 0:d
        X_local[:, j + 1] = (model.x .- x0).^j
    end

    W = Diagonal(w)
    XtWX = X_local' * W * X_local + 1e-10 * I(d + 1)

    try
        XtWX_inv = inv(XtWX)
        e1 = zeros(d + 1)
        e1[1] = 1.0
        return vec(e1' * XtWX_inv * X_local' * W)
    catch
        return w ./ sum(w)
    end
end

"""
    cv_local_polynomial(x::AbstractVector, y::AbstractVector;
                       bandwidths=nothing, degrees=[0, 1, 2],
                       kernel_type=GaussianKernel, k=10)

Select bandwidth and degree via cross-validation.
"""
function cv_local_polynomial(x::AbstractVector, y::AbstractVector;
                            bandwidths::Union{Nothing, AbstractVector}=nothing,
                            degrees::AbstractVector{Int}=[0, 1, 2],
                            kernel_type::Type{<:AbstractKernel}=GaussianKernel,
                            k::Int=10, rng::AbstractRNG=Random.GLOBAL_RNG)
    n = length(x)

    if bandwidths === nothing
        x_range = maximum(x) - minimum(x)
        bandwidths = x_range .* 10.0 .^ range(-2, 0, length=20)
    end

    folds = partition_indices(n, k; rng=rng)

    best_h = bandwidths[1]
    best_d = degrees[1]
    best_error = Inf
    results = Dict{Tuple{Float64, Int}, Float64}()

    for h in bandwidths
        for d in degrees
            fold_errors = Float64[]

            for (fold, test_idx) in enumerate(folds)
                train_idx = vcat([folds[j] for j in 1:k if j != fold]...)

                kernel = kernel_type(h)
                model = LocalPolynomialRegression(kernel, degree=d)
                fit!(model, x[train_idx], y[train_idx])
                ŷ = predict(model, x[test_idx])
                push!(fold_errors, mean((y[test_idx] .- ŷ).^2))
            end

            cv_error = mean(fold_errors)
            results[(h, d)] = cv_error

            if cv_error < best_error
                best_error = cv_error
                best_h = h
                best_d = d
            end
        end
    end

    return (bandwidth=best_h, degree=best_d, cv_error=best_error, all_results=results)
end

# Accessor functions
is_fitted(model::LocalPolynomialRegression) = model.fitted

function Base.show(io::IO, model::LocalPolynomialRegression)
    h = model.kernel.bandwidth
    d = model.degree
    if model.fitted
        n = length(model.x)
        print(io, "LocalPolynomialRegression(h=$h, degree=$d, n=$n)")
    else
        print(io, "LocalPolynomialRegression(h=$h, degree=$d, not fitted)")
    end
end

export LocalPolynomialRegression, predict_derivative, equivalent_kernel, cv_local_polynomial
