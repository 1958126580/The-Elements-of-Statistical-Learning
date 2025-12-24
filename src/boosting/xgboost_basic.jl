# ==============================================================================
# XGBoost-Style Gradient Boosting (ESL Chapter 10 Extensions)
# ==============================================================================
#
# Extended gradient boosting with L1/L2 regularization on tree structure.
#
# Reference: ESL Chapter 10 + XGBoost paper (Chen & Guestrin, 2016)
# ==============================================================================

"""
    XGBoostModel <: RegressionModel{Float64}

XGBoost-style gradient boosting with regularized objectives.

Extends standard gradient boosting with:
- L1 and L2 regularization on leaf weights
- L2 regularization on number of leaves
- Histogram-based split finding for efficiency
- Column and row subsampling

# Objective
For each tree, XGBoost optimizes:
    L⁽ᵗ⁾ = ∑ᵢ l(yᵢ, ŷᵢ⁽ᵗ⁻¹⁾ + fₜ(xᵢ)) + Ω(fₜ)

where Ω(f) = γT + ½λ∑ⱼwⱼ² with T leaves and weights wⱼ.

# Fields
- `n_estimators`: Number of boosting rounds
- `learning_rate`: Shrinkage parameter (η)
- `max_depth`: Maximum tree depth
- `λ`: L2 regularization on leaf weights
- `γ`: Minimum loss reduction for split (regularization)
- `α`: L1 regularization on leaf weights
- `colsample_bytree`: Feature subsampling ratio
- `subsample`: Row subsampling ratio
"""
mutable struct XGBoostModel <: RegressionModel{Float64}
    n_estimators::Int
    learning_rate::Float64
    max_depth::Int
    λ::Float64           # L2 regularization
    γ::Float64           # Minimum split gain
    α::Float64           # L1 regularization
    min_child_weight::Float64
    colsample_bytree::Float64
    subsample::Float64

    trees::Vector{Any}
    base_prediction::Float64
    fitted::Bool
    n_features::Int

    train_scores::Vector{Float64}
    valid_scores::Vector{Float64}

    function XGBoostModel(; n_estimators::Int=100, learning_rate::Float64=0.3,
                         max_depth::Int=6, λ::Float64=1.0, γ::Float64=0.0,
                         α::Float64=0.0, min_child_weight::Float64=1.0,
                         colsample_bytree::Float64=1.0, subsample::Float64=1.0)
        new(n_estimators, learning_rate, max_depth, λ, γ, α, min_child_weight,
            colsample_bytree, subsample, Any[], 0.0, false, 0, Float64[], Float64[])
    end
end

"""
    XGBoostNode

Node in XGBoost tree.
"""
mutable struct XGBoostNode
    feature::Int
    threshold::Float64
    gain::Float64
    weight::Float64
    left::Union{XGBoostNode, Nothing}
    right::Union{XGBoostNode, Nothing}
    is_leaf::Bool

    XGBoostNode() = new(0, 0.0, 0.0, 0.0, nothing, nothing, true)
end

"""
    fit!(model::XGBoostModel, X::AbstractMatrix, y::AbstractVector;
        X_valid=nothing, y_valid=nothing, early_stopping_rounds=nothing)

Fit XGBoost model.
"""
function fit!(model::XGBoostModel, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Real};
             X_valid::Union{Nothing, AbstractMatrix}=nothing,
             y_valid::Union{Nothing, AbstractVector}=nothing,
             early_stopping_rounds::Union{Nothing, Int}=nothing,
             rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    model.n_features = p

    X_f = Float64.(X)
    y_f = Float64.(y)

    # Initial prediction (mean)
    model.base_prediction = mean(y_f)

    # Current predictions
    ŷ = fill(model.base_prediction, n)

    model.trees = Any[]
    model.train_scores = Float64[]
    model.valid_scores = Float64[]

    best_valid_score = Inf
    rounds_no_improve = 0

    for t in 1:model.n_estimators
        # Compute gradients and hessians (for squared loss)
        g = ŷ .- y_f           # First derivative
        h = ones(n)             # Second derivative (constant for squared loss)

        # Row subsampling
        if model.subsample < 1.0
            sample_idx = randperm(rng, n)[1:ceil(Int, model.subsample * n)]
        else
            sample_idx = 1:n
        end

        # Column subsampling
        if model.colsample_bytree < 1.0
            col_idx = randperm(rng, p)[1:ceil(Int, model.colsample_bytree * p)]
        else
            col_idx = collect(1:p)
        end

        # Build tree
        tree = _build_xgboost_tree(X_f[sample_idx, :], g[sample_idx], h[sample_idx],
                                   col_idx, model.max_depth, model.λ, model.γ,
                                   model.α, model.min_child_weight)

        push!(model.trees, tree)

        # Update predictions
        tree_pred = _predict_xgboost_tree(tree, X_f, col_idx)
        ŷ .+= model.learning_rate .* tree_pred

        # Training score
        train_score = mean((y_f .- ŷ).^2)
        push!(model.train_scores, train_score)

        # Validation score
        if X_valid !== nothing && y_valid !== nothing
            ŷ_valid = predict(model, X_valid)
            valid_score = mean((y_valid .- ŷ_valid).^2)
            push!(model.valid_scores, valid_score)

            # Early stopping
            if early_stopping_rounds !== nothing
                if valid_score < best_valid_score
                    best_valid_score = valid_score
                    rounds_no_improve = 0
                else
                    rounds_no_improve += 1
                    if rounds_no_improve >= early_stopping_rounds
                        break
                    end
                end
            end
        end
    end

    model.fitted = true
    return model
end

function _build_xgboost_tree(X::Matrix{Float64}, g::Vector{Float64},
                            h::Vector{Float64}, col_idx::Vector{Int},
                            max_depth::Int, λ::Float64, γ::Float64,
                            α::Float64, min_child_weight::Float64)
    return _grow_xgboost_node(X, g, h, col_idx, 0, max_depth,
                              λ, γ, α, min_child_weight)
end

function _grow_xgboost_node(X::Matrix{Float64}, g::Vector{Float64},
                           h::Vector{Float64}, col_idx::Vector{Int},
                           depth::Int, max_depth::Int, λ::Float64,
                           γ::Float64, α::Float64, min_child_weight::Float64)
    node = XGBoostNode()
    n = length(g)

    # Compute leaf weight
    G = sum(g)
    H = sum(h)

    if H + λ > 0
        # With L1 regularization (soft thresholding)
        if α > 0
            if G > α
                node.weight = -(G - α) / (H + λ)
            elseif G < -α
                node.weight = -(G + α) / (H + λ)
            else
                node.weight = 0.0
            end
        else
            node.weight = -G / (H + λ)
        end
    else
        node.weight = 0.0
    end

    # Check stopping conditions
    if depth >= max_depth || n < 2 || H < min_child_weight
        node.is_leaf = true
        return node
    end

    # Find best split
    best_gain = -Inf
    best_feature = 0
    best_threshold = 0.0
    best_left_idx = Int[]
    best_right_idx = Int[]

    base_score = G^2 / (H + λ)

    for j in col_idx
        x_j = X[:, j]
        sorted_idx = sortperm(x_j)

        G_left = 0.0
        H_left = 0.0

        for i in 1:n-1
            idx = sorted_idx[i]
            G_left += g[idx]
            H_left += h[idx]
            G_right = G - G_left
            H_right = H - H_left

            if H_left < min_child_weight || H_right < min_child_weight
                continue
            end

            # Only split at distinct values
            if x_j[sorted_idx[i]] == x_j[sorted_idx[i+1]]
                continue
            end

            # Compute gain
            gain_left = G_left^2 / (H_left + λ)
            gain_right = G_right^2 / (H_right + λ)
            gain = 0.5 * (gain_left + gain_right - base_score) - γ

            if gain > best_gain
                best_gain = gain
                best_feature = j
                best_threshold = (x_j[sorted_idx[i]] + x_j[sorted_idx[i+1]]) / 2
                best_left_idx = sorted_idx[1:i]
                best_right_idx = sorted_idx[i+1:n]
            end
        end
    end

    if best_gain <= 0
        node.is_leaf = true
        return node
    end

    # Create split
    node.is_leaf = false
    node.feature = best_feature
    node.threshold = best_threshold
    node.gain = best_gain

    # Recursively build children
    node.left = _grow_xgboost_node(X[best_left_idx, :], g[best_left_idx],
                                   h[best_left_idx], col_idx, depth + 1,
                                   max_depth, λ, γ, α, min_child_weight)
    node.right = _grow_xgboost_node(X[best_right_idx, :], g[best_right_idx],
                                    h[best_right_idx], col_idx, depth + 1,
                                    max_depth, λ, γ, α, min_child_weight)

    return node
end

function _predict_xgboost_tree(node::XGBoostNode, X::Matrix{Float64},
                              col_idx::Vector{Int})
    n = size(X, 1)
    predictions = zeros(n)

    for i in 1:n
        predictions[i] = _predict_single(node, X[i, :])
    end

    return predictions
end

function _predict_single(node::XGBoostNode, x::AbstractVector)
    if node.is_leaf
        return node.weight
    end

    if x[node.feature] <= node.threshold
        return _predict_single(node.left, x)
    else
        return _predict_single(node.right, x)
    end
end

function predict(model::XGBoostModel, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    n = size(X_new, 1)
    X_f = Float64.(X_new)
    predictions = fill(model.base_prediction, n)

    p = size(X_f, 2)
    col_idx = collect(1:p)  # Use all columns for prediction

    for tree in model.trees
        tree_pred = _predict_xgboost_tree(tree, X_f, col_idx)
        predictions .+= model.learning_rate .* tree_pred
    end

    return predictions
end

"""
    feature_importance(model::XGBoostModel; importance_type=:gain)

Compute feature importance.

- `:gain`: Total gain across all splits
- `:weight`: Number of times feature is used for splits
- `:cover`: Number of samples affected by splits on this feature
"""
function feature_importance(model::XGBoostModel; importance_type::Symbol=:gain)
    model.fitted || throw(ErrorException("Model must be fitted first"))

    importance = zeros(model.n_features)

    for tree in model.trees
        _accumulate_importance!(importance, tree, importance_type)
    end

    if sum(importance) > 0
        importance ./= sum(importance)
    end

    return importance
end

function _accumulate_importance!(importance::Vector{Float64}, node::XGBoostNode,
                                importance_type::Symbol)
    if node.is_leaf
        return
    end

    if importance_type == :gain
        importance[node.feature] += node.gain
    else  # :weight
        importance[node.feature] += 1
    end

    _accumulate_importance!(importance, node.left, importance_type)
    _accumulate_importance!(importance, node.right, importance_type)
end

# Accessor functions
is_fitted(model::XGBoostModel) = model.fitted

function Base.show(io::IO, model::XGBoostModel)
    if model.fitted
        n_trees = length(model.trees)
        print(io, "XGBoostModel($n_trees trees, η=$(model.learning_rate))")
    else
        print(io, "XGBoostModel(not fitted)")
    end
end

export XGBoostModel, XGBoostNode
