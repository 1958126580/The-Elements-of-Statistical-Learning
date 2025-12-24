# ==============================================================================
# Hierarchical Mixtures of Experts (ESL Section 9.5)
# ==============================================================================
#
# HME combines tree structure with soft probabilistic splits and
# expert models at the leaves.
#
# Reference: ESL Section 9.5 - Hierarchical Mixtures of Experts
# ==============================================================================

"""
    HME <: RegressionModel{Float64}

Hierarchical Mixtures of Experts.

From ESL Section 9.5: HME uses a tree structure where:
- Internal nodes are "gating networks" that softly partition the input
- Terminal nodes are "experts" (local models)

Unlike hard trees, HME uses soft probabilistic splits:
    gⱼ(x) = exp(vⱼ'x) / ∑ₖexp(vₖ'x)

The prediction is:
    f(x) = ∑ⱼ gⱼ(x) μⱼ(x)

where μⱼ(x) is the j-th expert's prediction.

# Fitting
Uses the EM algorithm:
- E-step: Compute posterior responsibilities for each expert
- M-step: Update gating and expert parameters

# Fields
- `n_experts`: Number of experts
- `expert_type`: Type of expert models (:linear, :constant)
- `max_iter`: Maximum EM iterations
"""
mutable struct HME <: RegressionModel{Float64}
    n_experts::Int
    expert_type::Symbol
    max_iter::Int
    tol::Float64

    # Learned parameters
    gating_weights::Matrix{Float64}    # p+1 × K (logistic regression weights)
    expert_weights::Matrix{Float64}     # p+1 × K (for linear experts)
    expert_variances::Vector{Float64}   # K

    fitted::Bool
    n_features::Int
    log_likelihood::Float64

    function HME(; n_experts::Int=4, expert_type::Symbol=:linear,
                max_iter::Int=100, tol::Float64=1e-6)
        expert_type ∈ [:linear, :constant] ||
            throw(ArgumentError("expert_type must be :linear or :constant"))

        new(n_experts, expert_type, max_iter, tol,
            Matrix{Float64}(undef, 0, 0), Matrix{Float64}(undef, 0, 0),
            Float64[], false, 0, -Inf)
    end
end

"""
    fit!(model::HME, X::AbstractMatrix, y::AbstractVector)

Fit HME using the EM algorithm.
"""
function fit!(model::HME, X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real};
             rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    length(y) == n || throw(DimensionMismatch("X and y must have same samples"))

    model.n_features = p
    K = model.n_experts

    # Add intercept to X
    X_aug = hcat(ones(n), X)

    # Initialize parameters randomly
    model.gating_weights = 0.1 * randn(rng, p + 1, K)
    model.expert_weights = 0.1 * randn(rng, p + 1, K)
    model.expert_variances = ones(K)

    # Initialize with k-means-style clustering
    cluster_idx = rand(rng, 1:K, n)
    for k in 1:K
        mask = cluster_idx .== k
        if sum(mask) > p + 1
            model.expert_weights[:, k] = X_aug[mask, :] \ y[mask]
        end
    end

    prev_ll = -Inf

    for iter in 1:model.max_iter
        # E-step: Compute responsibilities
        responsibilities = _compute_responsibilities(X_aug, y, model)

        # M-step: Update parameters
        _update_gating_network!(model, X_aug, responsibilities)
        _update_experts!(model, X_aug, y, responsibilities)

        # Compute log-likelihood
        ll = _compute_log_likelihood(X_aug, y, model)
        model.log_likelihood = ll

        if abs(ll - prev_ll) < model.tol
            break
        end
        prev_ll = ll
    end

    model.fitted = true
    return model
end

function _compute_responsibilities(X_aug::Matrix{Float64}, y::Vector{Float64},
                                  model::HME)
    n = length(y)
    K = model.n_experts

    # Gating probabilities (softmax)
    logits = X_aug * model.gating_weights
    max_logit = maximum(logits, dims=2)
    exp_logits = exp.(logits .- max_logit)
    gating_probs = exp_logits ./ sum(exp_logits, dims=2)

    # Expert likelihoods
    expert_liks = zeros(n, K)
    for k in 1:K
        μ_k = X_aug * model.expert_weights[:, k]
        σ²_k = model.expert_variances[k]
        expert_liks[:, k] = exp.(-0.5 * (y .- μ_k).^2 / σ²_k) / sqrt(2π * σ²_k)
    end

    # Responsibilities (posterior)
    joint = gating_probs .* expert_liks
    responsibilities = joint ./ (sum(joint, dims=2) .+ 1e-10)

    return responsibilities
end

function _update_gating_network!(model::HME, X_aug::Matrix{Float64},
                                responsibilities::Matrix{Float64})
    n, p_aug = size(X_aug)
    K = model.n_experts

    # IRLS for multinomial logistic regression
    for irls_iter in 1:10
        logits = X_aug * model.gating_weights
        max_logit = maximum(logits, dims=2)
        exp_logits = exp.(logits .- max_logit)
        probs = exp_logits ./ sum(exp_logits, dims=2)

        # Gradient and Hessian approximation
        for k in 1:K
            residual = responsibilities[:, k] .- probs[:, k]
            weights = probs[:, k] .* (1 .- probs[:, k]) .+ 1e-10

            # Weighted least squares update
            W = Diagonal(weights)
            z = model.gating_weights[:, k] .+ (X_aug' * residual) ./ sum(weights)

            try
                model.gating_weights[:, k] = (X_aug' * W * X_aug + 0.01 * I(p_aug)) \
                                             (X_aug' * W * X_aug * z)
            catch
            end
        end
    end
end

function _update_experts!(model::HME, X_aug::Matrix{Float64}, y::Vector{Float64},
                         responsibilities::Matrix{Float64})
    n, p_aug = size(X_aug)
    K = model.n_experts

    for k in 1:K
        w_k = responsibilities[:, k] .+ 1e-10

        if model.expert_type == :linear
            # Weighted least squares
            W = Diagonal(w_k)
            try
                model.expert_weights[:, k] = (X_aug' * W * X_aug + 0.01 * I(p_aug)) \
                                             (X_aug' * W * y)
            catch
            end
        else
            # Weighted mean for constant expert
            model.expert_weights[:, k] .= 0
            model.expert_weights[1, k] = sum(w_k .* y) / sum(w_k)
        end

        # Update variance
        μ_k = X_aug * model.expert_weights[:, k]
        model.expert_variances[k] = sum(w_k .* (y .- μ_k).^2) / sum(w_k)
        model.expert_variances[k] = max(model.expert_variances[k], 0.01)
    end
end

function _compute_log_likelihood(X_aug::Matrix{Float64}, y::Vector{Float64},
                                model::HME)
    n = length(y)
    K = model.n_experts

    # Gating probabilities
    logits = X_aug * model.gating_weights
    max_logit = maximum(logits, dims=2)
    exp_logits = exp.(logits .- max_logit)
    gating_probs = exp_logits ./ sum(exp_logits, dims=2)

    # Mixture likelihood
    ll = 0.0
    for i in 1:n
        lik_i = 0.0
        for k in 1:K
            μ_k = dot(X_aug[i, :], model.expert_weights[:, k])
            σ²_k = model.expert_variances[k]
            lik_i += gating_probs[i, k] *
                    exp(-0.5 * (y[i] - μ_k)^2 / σ²_k) / sqrt(2π * σ²_k)
        end
        ll += log(max(lik_i, 1e-300))
    end

    return ll
end

function predict(model::HME, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    size(X_new, 2) == model.n_features || throw(DimensionMismatch(
        "Expected $(model.n_features) features"))

    n = size(X_new, 1)
    K = model.n_experts
    X_aug = hcat(ones(n), X_new)

    # Gating probabilities
    logits = X_aug * model.gating_weights
    max_logit = maximum(logits, dims=2)
    exp_logits = exp.(logits .- max_logit)
    gating_probs = exp_logits ./ sum(exp_logits, dims=2)

    # Expert predictions
    expert_preds = X_aug * model.expert_weights

    # Weighted combination
    predictions = sum(gating_probs .* expert_preds, dims=2)

    return vec(predictions)
end

"""
    predict_proba(model::HME, X_new::AbstractMatrix)

Return gating probabilities for each expert.
"""
function predict_proba(model::HME, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    n = size(X_new, 1)
    X_aug = hcat(ones(n), X_new)

    logits = X_aug * model.gating_weights
    max_logit = maximum(logits, dims=2)
    exp_logits = exp.(logits .- max_logit)

    return exp_logits ./ sum(exp_logits, dims=2)
end

"""
    expert_predictions(model::HME, X_new::AbstractMatrix)

Get individual expert predictions.
"""
function expert_predictions(model::HME, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    n = size(X_new, 1)
    X_aug = hcat(ones(n), X_new)

    return X_aug * model.expert_weights
end

"""
    SoftDecisionTree

Two-level HME as a soft decision tree.

From ESL: When the gating network is a simple logistic regression,
HME is a soft version of a binary decision tree.
"""
mutable struct SoftDecisionTree <: RegressionModel{Float64}
    depth::Int
    expert_type::Symbol
    hme::HME

    function SoftDecisionTree(; depth::Int=2, expert_type::Symbol=:linear)
        n_experts = 2^depth
        hme = HME(n_experts=n_experts, expert_type=expert_type)
        new(depth, expert_type, hme)
    end
end

function fit!(model::SoftDecisionTree, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Real}; rng::AbstractRNG=Random.GLOBAL_RNG)
    fit!(model.hme, X, y; rng=rng)
    return model
end

function predict(model::SoftDecisionTree, X_new::AbstractMatrix{<:Real})
    return predict(model.hme, X_new)
end

# Accessor functions
is_fitted(model::HME) = model.fitted
is_fitted(model::SoftDecisionTree) = is_fitted(model.hme)

function Base.show(io::IO, model::HME)
    if model.fitted
        ll = round(model.log_likelihood, digits=2)
        print(io, "HME(experts=$(model.n_experts), LL=$ll)")
    else
        print(io, "HME(experts=$(model.n_experts), not fitted)")
    end
end

export HME, SoftDecisionTree, expert_predictions
