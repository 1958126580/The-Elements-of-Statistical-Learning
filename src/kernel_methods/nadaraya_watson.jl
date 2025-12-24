# ==============================================================================
# Nadaraya-Watson Kernel Regression (ESL Section 6.1)
# ==============================================================================
#
# The Nadaraya-Watson estimator is the simplest kernel smoother, computing
# a locally weighted average of the response at each point.
#
# Reference: ESL Section 6.1 - One-Dimensional Kernel Smoothers
# ==============================================================================

"""
    NadarayaWatson <: RegressionModel{Float64}

Nadaraya-Watson kernel regression estimator.

From ESL Section 6.1: The Nadaraya-Watson estimator is defined as:

    f̂(x₀) = ∑ᵢ Kλ(x₀, xᵢ)yᵢ / ∑ᵢ Kλ(x₀, xᵢ)

This is a locally weighted average using kernel weights. It's the simplest
form of kernel smoothing and is equivalent to fitting a local constant.

# Properties
- Bias at boundaries (asymmetric weight distribution)
- Smooth output (determined by kernel smoothness)
- Bandwidth λ controls bias-variance tradeoff
- Large λ → more bias, less variance (smoother)
- Small λ → less bias, more variance (more wiggly)

# Fields
- `kernel::AbstractKernel`: Kernel function with bandwidth
- `x::Vector{Float64}`: Training x values
- `y::Vector{Float64}`: Training y values

# Example
```julia
model = NadarayaWatson(GaussianKernel(0.5))
fit!(model, x_train, y_train)
ŷ = predict(model, x_test)
```
"""
mutable struct NadarayaWatson <: RegressionModel{Float64}
    kernel::AbstractKernel
    x::Vector{Float64}
    y::Vector{Float64}
    fitted::Bool

    NadarayaWatson(kernel::AbstractKernel=GaussianKernel(1.0)) =
        new(kernel, Float64[], Float64[], false)
end

"""
    fit!(model::NadarayaWatson, x::AbstractVector, y::AbstractVector)

Fit Nadaraya-Watson estimator by storing training data.

The Nadaraya-Watson estimator is non-parametric - fitting simply stores
the training data for use in prediction.
"""
function fit!(model::NadarayaWatson, x::AbstractVector{<:Real},
             y::AbstractVector{<:Real})
    length(x) == length(y) || throw(DimensionMismatch("x and y must have same length"))

    model.x = Float64.(x)
    model.y = Float64.(y)
    model.fitted = true
    return model
end

"""
    predict(model::NadarayaWatson, x_new::AbstractVector)

Predict at new x values using kernel-weighted averages.

For each x₀ in x_new, computes:
    f̂(x₀) = ∑ᵢ K((x₀-xᵢ)/λ)yᵢ / ∑ᵢ K((x₀-xᵢ)/λ)
"""
function predict(model::NadarayaWatson, x_new::AbstractVector{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    m = length(x_new)
    ŷ = zeros(m)

    for i in 1:m
        w = weights(model.kernel, model.x, x_new[i])
        s = sum(w)
        ŷ[i] = s > 0 ? dot(w, model.y) / s : mean(model.y)
    end

    return ŷ
end

"""
    predict(model::NadarayaWatson, x0::Real)

Predict at a single point.
"""
function predict(model::NadarayaWatson, x0::Real)
    return predict(model, [x0])[1]
end

"""
    hat_matrix(model::NadarayaWatson)

Compute the hat (smoother) matrix S such that ŷ = Sy.

From ESL: The hat matrix for kernel smoothers shows how each fitted
value is a linear combination of all training responses:
    Sᵢⱼ = Kλ(xᵢ, xⱼ) / ∑ₖ Kλ(xᵢ, xₖ)

The effective degrees of freedom is tr(S).
"""
function hat_matrix(model::NadarayaWatson)
    model.fitted || throw(ErrorException("Model must be fitted first"))

    n = length(model.x)
    S = zeros(n, n)

    for i in 1:n
        w = weights(model.kernel, model.x, model.x[i])
        s = sum(w)
        S[i, :] = s > 0 ? w ./ s : fill(1/n, n)
    end

    return S
end

"""
    effective_df(model::NadarayaWatson)

Compute effective degrees of freedom: tr(S).

From ESL Section 6.1.3: The effective degrees of freedom provides a
measure of model complexity that accounts for the amount of smoothing.
"""
function effective_df(model::NadarayaWatson)
    S = hat_matrix(model)
    return tr(S)
end

"""
    cv_nadaraya_watson(x::AbstractVector, y::AbstractVector;
                      bandwidths=nothing, kernel_type=GaussianKernel)

Select bandwidth for Nadaraya-Watson via leave-one-out cross-validation.

Minimizes:
    CV(λ) = (1/n)∑(yᵢ - f̂₋ᵢ(xᵢ))²

where f̂₋ᵢ is computed leaving out observation i.
"""
function cv_nadaraya_watson(x::AbstractVector, y::AbstractVector;
                           bandwidths::Union{Nothing, AbstractVector}=nothing,
                           kernel_type::Type{<:AbstractKernel}=GaussianKernel)
    n = length(x)

    # Default bandwidth range based on data
    if bandwidths === nothing
        x_range = maximum(x) - minimum(x)
        bandwidths = x_range .* 10.0 .^ range(-2, 0, length=30)
    end

    cv_errors = zeros(length(bandwidths))

    for (i, h) in enumerate(bandwidths)
        # Leave-one-out error computation
        kernel = kernel_type(h)
        loo_errors = zeros(n)

        for j in 1:n
            # Compute weights without point j
            x_loo = vcat(x[1:j-1], x[j+1:end])
            y_loo = vcat(y[1:j-1], y[j+1:end])

            w = weights(kernel, x_loo, x[j])
            s = sum(w)

            if s > 0
                ŷ_j = dot(w, y_loo) / s
            else
                ŷ_j = mean(y_loo)
            end

            loo_errors[j] = (y[j] - ŷ_j)^2
        end

        cv_errors[i] = mean(loo_errors)
    end

    opt_idx = argmin(cv_errors)
    opt_bandwidth = bandwidths[opt_idx]

    return (bandwidth=opt_bandwidth, cv_errors=cv_errors, bandwidths=bandwidths)
end

"""
    gcv_nadaraya_watson(x::AbstractVector, y::AbstractVector;
                       bandwidths=nothing, kernel_type=GaussianKernel)

Select bandwidth via Generalized Cross-Validation.

From ESL: GCV approximates leave-one-out CV using the hat matrix trace:
    GCV(λ) = (1/n)∑(yᵢ - f̂(xᵢ))² / (1 - tr(S)/n)²

This avoids recomputing the fit for each left-out observation.
"""
function gcv_nadaraya_watson(x::AbstractVector, y::AbstractVector;
                            bandwidths::Union{Nothing, AbstractVector}=nothing,
                            kernel_type::Type{<:AbstractKernel}=GaussianKernel)
    n = length(x)

    if bandwidths === nothing
        x_range = maximum(x) - minimum(x)
        bandwidths = x_range .* 10.0 .^ range(-2, 0, length=30)
    end

    gcv_errors = zeros(length(bandwidths))

    for (i, h) in enumerate(bandwidths)
        kernel = kernel_type(h)
        model = NadarayaWatson(kernel)
        fit!(model, x, y)

        ŷ = predict(model, collect(x))
        rss = sum((y .- ŷ).^2)

        S = hat_matrix(model)
        df = tr(S)

        # GCV formula
        gcv_errors[i] = (rss / n) / (1 - df/n)^2
    end

    opt_idx = argmin(gcv_errors)
    opt_bandwidth = bandwidths[opt_idx]

    return (bandwidth=opt_bandwidth, gcv_errors=gcv_errors, bandwidths=bandwidths)
end

# Accessor functions
is_fitted(model::NadarayaWatson) = model.fitted

function Base.show(io::IO, model::NadarayaWatson)
    kernel_name = typeof(model.kernel).name.name
    h = model.kernel.bandwidth
    if model.fitted
        n = length(model.x)
        print(io, "NadarayaWatson($kernel_name, h=$h, n=$n)")
    else
        print(io, "NadarayaWatson($kernel_name, h=$h, not fitted)")
    end
end

export NadarayaWatson, hat_matrix, effective_df
export cv_nadaraya_watson, gcv_nadaraya_watson
