# ==============================================================================
# Indicator Matrix Approach (ESL Section 4.2)
# ==============================================================================

"""
    IndicatorMatrixClassifier <: ClassificationModel{Int}

Linear regression of indicator response matrix.

From ESL Section 4.2: Fit K separate linear regressions using indicator
response matrix Y where Yᵢₖ = I(yᵢ = k).

Classification: Ĝ(x) = argmax_k f̂ₖ(x) = argmax_k x'β̂ₖ

Note: This can give negative "probabilities" and values > 1.
"""
mutable struct IndicatorMatrixClassifier <: ClassificationModel{Int}
    β::Matrix{Float64}  # p × K
    β₀::Vector{Float64}  # K
    classes::Vector{Int}
    fitted::Bool
    n_features::Int
    n_classes::Int

    IndicatorMatrixClassifier() = new(Matrix{Float64}(undef,0,0), Float64[],
                                      Int[], false, 0, 0)
end

function fit!(model::IndicatorMatrixClassifier, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Integer})
    n, p = size(X)
    model.n_features = p
    model.classes = sort(unique(y))
    K = length(model.classes)
    model.n_classes = K

    # Create indicator matrix
    Y = zeros(n, K)
    class_to_idx = Dict(c => i for (i, c) in enumerate(model.classes))
    for (i, yi) in enumerate(y)
        Y[i, class_to_idx[yi]] = 1.0
    end

    # Fit linear regression: Y = [1 X] [β₀; β]
    X_design = hcat(ones(n), Float64.(X))
    Q, R = qr(X_design)
    β_all = R \ (Matrix(Q)' * Y)

    model.β₀ = β_all[1, :]
    model.β = β_all[2:end, :]
    model.fitted = true
    return model
end

function predict(model::IndicatorMatrixClassifier, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    scores = Float64.(X) * model.β .+ model.β₀'
    return [model.classes[argmax(scores[i, :])] for i in 1:size(X, 1)]
end

function predict_proba(model::IndicatorMatrixClassifier, X::AbstractMatrix{<:Real})
    scores = Float64.(X) * model.β .+ model.β₀'
    # Normalize to sum to 1 (may still have negative values)
    return scores ./ sum(scores, dims=2)
end

is_fitted(model::IndicatorMatrixClassifier) = model.fitted
n_classes(model::IndicatorMatrixClassifier) = model.n_classes
