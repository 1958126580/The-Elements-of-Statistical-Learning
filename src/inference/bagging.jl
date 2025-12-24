# ==============================================================================
# Bagging (ESL Section 8.7)
# ==============================================================================
#
# Bootstrap Aggregating for variance reduction in prediction.
#
# Reference: ESL Section 8.7 - Bagging
# ==============================================================================

"""
    BaggingRegressor <: RegressionModel{Float64}

Bootstrap aggregated regression.

From ESL Section 8.7: Bagging reduces variance by averaging predictions
from models trained on bootstrap samples:

    f̂_bag(x) = (1/B) ∑ᵦ f̂ᵦ(x)

where f̂ᵦ is trained on the b-th bootstrap sample.

# Properties
- Reduces variance without increasing bias
- Most effective for unstable learners (trees, neural networks)
- Out-of-bag (OOB) error provides nearly unbiased error estimate
- Does not reduce bias

# Fields
- `base_learner`: Constructor for base model
- `n_estimators`: Number of bootstrap samples
- `models`: Fitted models
- `oob_predictions`: Out-of-bag predictions for error estimation
"""
mutable struct BaggingRegressor <: RegressionModel{Float64}
    base_learner::Function
    n_estimators::Int
    models::Vector{Any}
    oob_predictions::Vector{Float64}
    oob_counts::Vector{Int}
    oob_error::Float64
    fitted::Bool
    n_samples::Int
    n_features::Int

    function BaggingRegressor(base_learner::Function; n_estimators::Int=100)
        new(base_learner, n_estimators, Any[], Float64[], Int[], 0.0,
            false, 0, 0)
    end
end

function fit!(model::BaggingRegressor, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Real}; rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    model.n_samples = n
    model.n_features = p

    model.models = Any[]
    model.oob_predictions = zeros(n)
    model.oob_counts = zeros(Int, n)

    for b in 1:model.n_estimators
        # Bootstrap sample
        boot_idx = rand(rng, 1:n, n)
        oob_idx = setdiff(1:n, boot_idx)

        X_boot = X[boot_idx, :]
        y_boot = y[boot_idx]

        # Fit base model
        base_model = model.base_learner()
        fit!(base_model, X_boot, y_boot)
        push!(model.models, base_model)

        # Out-of-bag predictions
        if !isempty(oob_idx)
            ŷ_oob = predict(base_model, X[oob_idx, :])
            for (i, idx) in enumerate(oob_idx)
                model.oob_predictions[idx] += ŷ_oob[i]
                model.oob_counts[idx] += 1
            end
        end
    end

    # Compute OOB error
    oob_mask = model.oob_counts .> 0
    oob_mean_pred = model.oob_predictions[oob_mask] ./ model.oob_counts[oob_mask]
    model.oob_error = mean((y[oob_mask] .- oob_mean_pred).^2)

    model.fitted = true
    return model
end

function predict(model::BaggingRegressor, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    m = size(X_new, 1)
    predictions = zeros(m)

    for base_model in model.models
        predictions .+= predict(base_model, X_new)
    end

    return predictions ./ model.n_estimators
end

"""
    predict_all(model::BaggingRegressor, X_new::AbstractMatrix)

Get predictions from all individual models (useful for uncertainty estimation).
"""
function predict_all(model::BaggingRegressor, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    m = size(X_new, 1)
    all_preds = zeros(m, model.n_estimators)

    for (b, base_model) in enumerate(model.models)
        all_preds[:, b] = predict(base_model, X_new)
    end

    return all_preds
end

"""
    prediction_intervals(model::BaggingRegressor, X_new::AbstractMatrix; α=0.05)

Compute prediction intervals using bootstrap distribution.
"""
function prediction_intervals(model::BaggingRegressor, X_new::AbstractMatrix{<:Real};
                             α::Float64=0.05)
    all_preds = predict_all(model, X_new)

    mean_pred = vec(mean(all_preds, dims=2))
    lower = [quantile(all_preds[i, :], α/2) for i in 1:size(X_new, 1)]
    upper = [quantile(all_preds[i, :], 1-α/2) for i in 1:size(X_new, 1)]

    return (mean=mean_pred, lower=lower, upper=upper)
end

"""
    BaggingClassifier <: ClassificationModel{Int}

Bootstrap aggregated classification (voting).

For classification, bagging uses majority voting:
    Ĝ_bag(x) = argmax_k ∑ᵦ I(Ĝᵦ(x) = k)
"""
mutable struct BaggingClassifier <: ClassificationModel{Int}
    base_learner::Function
    n_estimators::Int
    models::Vector{Any}
    classes::Vector{Int}
    oob_predictions::Matrix{Float64}
    oob_counts::Vector{Int}
    oob_error::Float64
    fitted::Bool
    n_samples::Int
    n_features::Int

    function BaggingClassifier(base_learner::Function; n_estimators::Int=100)
        new(base_learner, n_estimators, Any[], Int[],
            Matrix{Float64}(undef, 0, 0), Int[], 0.0, false, 0, 0)
    end
end

function fit!(model::BaggingClassifier, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Integer}; rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    model.n_samples = n
    model.n_features = p
    model.classes = sort(unique(y))
    K = length(model.classes)

    model.models = Any[]
    model.oob_predictions = zeros(n, K)
    model.oob_counts = zeros(Int, n)

    for b in 1:model.n_estimators
        boot_idx = rand(rng, 1:n, n)
        oob_idx = setdiff(1:n, boot_idx)

        X_boot = X[boot_idx, :]
        y_boot = y[boot_idx]

        base_model = model.base_learner()
        fit!(base_model, X_boot, y_boot)
        push!(model.models, base_model)

        # OOB predictions
        if !isempty(oob_idx)
            if hasmethod(predict_proba, (typeof(base_model), typeof(X)))
                probs = predict_proba(base_model, X[oob_idx, :])
                for (i, idx) in enumerate(oob_idx)
                    model.oob_predictions[idx, :] .+= probs[i, :]
                    model.oob_counts[idx] += 1
                end
            else
                ŷ_oob = predict(base_model, X[oob_idx, :])
                for (i, idx) in enumerate(oob_idx)
                    k = findfirst(==(ŷ_oob[i]), model.classes)
                    if k !== nothing
                        model.oob_predictions[idx, k] += 1
                    end
                    model.oob_counts[idx] += 1
                end
            end
        end
    end

    # OOB error
    oob_mask = model.oob_counts .> 0
    n_oob = sum(oob_mask)
    if n_oob > 0
        oob_probs = model.oob_predictions[oob_mask, :] ./ model.oob_counts[oob_mask]
        oob_pred = [model.classes[argmax(oob_probs[i, :])] for i in 1:n_oob]
        model.oob_error = mean(oob_pred .!= y[oob_mask])
    end

    model.fitted = true
    return model
end

function predict_proba(model::BaggingClassifier, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    m = size(X_new, 1)
    K = length(model.classes)
    probs = zeros(m, K)

    for base_model in model.models
        if hasmethod(predict_proba, (typeof(base_model), typeof(X_new)))
            probs .+= predict_proba(base_model, X_new)
        else
            ŷ = predict(base_model, X_new)
            for i in 1:m
                k = findfirst(==(ŷ[i]), model.classes)
                if k !== nothing
                    probs[i, k] += 1
                end
            end
        end
    end

    probs ./= model.n_estimators
    return probs
end

function predict(model::BaggingClassifier, X_new::AbstractMatrix{<:Real})
    probs = predict_proba(model, X_new)
    return [model.classes[argmax(probs[i, :])] for i in 1:size(X_new, 1)]
end

"""
    subagging(base_learner::Function, X::AbstractMatrix, y::AbstractVector;
             subsample_fraction=0.5, n_estimators=100, rng=Random.GLOBAL_RNG)

Subsampling aggregation (Subagging).

Like bagging but uses subsamples without replacement instead of bootstrap.
Can be more effective for some problems.
"""
function subagging(base_learner::Function,
                  X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real};
                  subsample_fraction::Float64=0.5, n_estimators::Int=100,
                  rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    subsample_size = floor(Int, n * subsample_fraction)

    models = Any[]
    oob_predictions = zeros(n)
    oob_counts = zeros(Int, n)

    for b in 1:n_estimators
        # Subsample without replacement
        sample_idx = randperm(rng, n)[1:subsample_size]
        oob_idx = setdiff(1:n, sample_idx)

        X_sub = X[sample_idx, :]
        y_sub = y[sample_idx]

        model = base_learner()
        fit!(model, X_sub, y_sub)
        push!(models, model)

        # OOB predictions
        if !isempty(oob_idx)
            ŷ_oob = predict(model, X[oob_idx, :])
            for (i, idx) in enumerate(oob_idx)
                oob_predictions[idx] += ŷ_oob[i]
                oob_counts[idx] += 1
            end
        end
    end

    # Prediction function
    function predict_fn(X_new)
        m = size(X_new, 1)
        preds = zeros(m)
        for model in models
            preds .+= predict(model, X_new)
        end
        return preds ./ n_estimators
    end

    # OOB error
    oob_mask = oob_counts .> 0
    oob_mean = oob_predictions[oob_mask] ./ oob_counts[oob_mask]
    oob_error = mean((y[oob_mask] .- oob_mean).^2)

    return (predict=predict_fn, models=models, oob_error=oob_error)
end

# Accessor functions
is_fitted(model::BaggingRegressor) = model.fitted
is_fitted(model::BaggingClassifier) = model.fitted

function Base.show(io::IO, model::BaggingRegressor)
    if model.fitted
        print(io, "BaggingRegressor(n=$(model.n_estimators), oob_error=$(round(model.oob_error, digits=4)))")
    else
        print(io, "BaggingRegressor(n=$(model.n_estimators), not fitted)")
    end
end

function Base.show(io::IO, model::BaggingClassifier)
    if model.fitted
        print(io, "BaggingClassifier(n=$(model.n_estimators), oob_error=$(round(model.oob_error, digits=4)))")
    else
        print(io, "BaggingClassifier(n=$(model.n_estimators), not fitted)")
    end
end

export BaggingRegressor, BaggingClassifier
export predict_all, prediction_intervals, subagging
