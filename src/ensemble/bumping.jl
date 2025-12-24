# ==============================================================================
# Bumping (ESL Section 8.9)
# ==============================================================================
#
# Bootstrap bumping for model selection and robustness.
#
# Reference: ESL Section 8.9 - Bumping
# ==============================================================================

"""
    BumpingResult

Result of bumping procedure.

# Fields
- `best_model`: The model with best CV performance
- `all_models`: All bootstrapped models
- `cv_scores`: CV scores for each model
- `best_idx`: Index of best model
"""
struct BumpingResult
    best_model::Any
    all_models::Vector{Any}
    cv_scores::Vector{Float64}
    best_idx::Int
end

"""
    bumping(model_fn, X, y; n_bootstrap=50, cv_folds=5, loss_fn=mse_loss,
           rng=Random.GLOBAL_RNG)

Bumping: bootstrap for model selection.

From ESL Section 8.9: Bumping fits models to bootstrap samples and selects
the one with best cross-validation performance on the original data.

This can help find better local optima when the fitting algorithm is
sensitive to initial conditions or the data (e.g., CART trees).

# Arguments
- `model_fn`: Function () → model that creates a new model instance
- `n_bootstrap`: Number of bootstrap samples
- `cv_folds`: Number of CV folds for evaluation
- `loss_fn`: Loss function (y_true, y_pred) → loss

# Example
```julia
# Bumping for decision trees
model_fn() = DecisionTreeRegressor(max_depth=5)
result = bumping(model_fn, X, y; n_bootstrap=100)
best_tree = result.best_model
```
"""
function bumping(model_fn::Function, X::AbstractMatrix{<:Real},
                y::AbstractVector{<:Real};
                n_bootstrap::Int=50, cv_folds::Int=5,
                loss_fn::Function=mse_loss,
                rng::AbstractRNG=Random.GLOBAL_RNG)
    n = size(X, 1)
    X_f = Float64.(X)
    y_f = Float64.(y)

    all_models = Any[]
    cv_scores = Float64[]

    for b in 1:n_bootstrap
        # Generate bootstrap sample
        boot_idx = rand(rng, 1:n, n)

        # Fit model on bootstrap sample
        model = model_fn()
        fit!(model, X_f[boot_idx, :], y_f[boot_idx])
        push!(all_models, model)

        # Evaluate on original data using CV
        score = _cv_evaluate(model, X_f, y_f, cv_folds, loss_fn, rng)
        push!(cv_scores, score)
    end

    # Select best model
    best_idx = argmin(cv_scores)
    best_model = all_models[best_idx]

    return BumpingResult(best_model, all_models, cv_scores, best_idx)
end

"""
    _cv_evaluate(model, X, y, k, loss_fn, rng)

Evaluate model using k-fold cross-validation.
"""
function _cv_evaluate(model, X::Matrix{Float64}, y::Vector{Float64},
                     k::Int, loss_fn::Function, rng::AbstractRNG)
    n = size(X, 1)
    folds = partition_indices(n, k; rng=rng)

    losses = Float64[]

    for (fold, test_idx) in enumerate(folds)
        train_idx = vcat([folds[j] for j in 1:k if j != fold]...)

        # Clone and refit model
        new_model = deepcopy(model)
        fit!(new_model, X[train_idx, :], y[train_idx])

        ŷ = predict(new_model, X[test_idx, :])
        push!(losses, loss_fn(y[test_idx], ŷ))
    end

    return mean(losses)
end

# Default loss function
function mse_loss(y_true, y_pred)
    return mean((y_true .- y_pred).^2)
end

function classification_loss(y_true, y_pred)
    return 1.0 - mean(y_true .== y_pred)
end

"""
    bumping_with_comparison(model_fn, X, y; n_bootstrap=50)

Bumping with comparison to original fit.

Returns both the bumped model and the original model for comparison.
"""
function bumping_with_comparison(model_fn::Function, X::AbstractMatrix{<:Real},
                                 y::AbstractVector{<:Real};
                                 n_bootstrap::Int=50, cv_folds::Int=5,
                                 loss_fn::Function=mse_loss,
                                 rng::AbstractRNG=Random.GLOBAL_RNG)
    # Original fit
    original_model = model_fn()
    fit!(original_model, X, y)
    original_score = _cv_evaluate(original_model, Float64.(X), Float64.(y),
                                  cv_folds, loss_fn, rng)

    # Bumping
    bump_result = bumping(model_fn, X, y; n_bootstrap=n_bootstrap,
                         cv_folds=cv_folds, loss_fn=loss_fn, rng=rng)

    improvement = original_score - bump_result.cv_scores[bump_result.best_idx]

    return (bumped=bump_result.best_model, original=original_model,
            bumped_score=bump_result.cv_scores[bump_result.best_idx],
            original_score=original_score, improvement=improvement,
            all_scores=bump_result.cv_scores)
end

"""
    bumping_regression(X, y; max_depth=5, n_bootstrap=100)

Convenience function for bumping with regression trees.
"""
function bumping_regression(X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real};
                           max_depth::Int=5, min_samples_leaf::Int=5,
                           n_bootstrap::Int=100, cv_folds::Int=5,
                           rng::AbstractRNG=Random.GLOBAL_RNG)
    # We'll use a simple tree structure for demonstration
    function model_fn()
        return SimpleBumpingTree(max_depth, min_samples_leaf)
    end

    return bumping(model_fn, X, y; n_bootstrap=n_bootstrap,
                  cv_folds=cv_folds, loss_fn=mse_loss, rng=rng)
end

"""
    SimpleBumpingTree

Simple regression tree for bumping demonstration.
"""
mutable struct SimpleBumpingTree
    max_depth::Int
    min_samples_leaf::Int
    tree::Any
    fitted::Bool

    SimpleBumpingTree(max_depth::Int=5, min_samples_leaf::Int=5) =
        new(max_depth, min_samples_leaf, nothing, false)
end

mutable struct BumpingTreeNode
    feature::Int
    threshold::Float64
    value::Float64
    left::Union{BumpingTreeNode, Nothing}
    right::Union{BumpingTreeNode, Nothing}
    is_leaf::Bool

    BumpingTreeNode() = new(0, 0.0, 0.0, nothing, nothing, true)
end

function fit!(model::SimpleBumpingTree, X::AbstractMatrix{<:Real},
             y::AbstractVector{<:Real})
    model.tree = _grow_bumping_tree(Float64.(X), Float64.(y), 0,
                                    model.max_depth, model.min_samples_leaf)
    model.fitted = true
    return model
end

function _grow_bumping_tree(X::Matrix{Float64}, y::Vector{Float64},
                           depth::Int, max_depth::Int, min_samples::Int)
    node = BumpingTreeNode()
    n = length(y)
    node.value = mean(y)

    if depth >= max_depth || n < 2 * min_samples || var(y) < 1e-10
        return node
    end

    best_gain = 0.0
    best_feature = 0
    best_threshold = 0.0
    p = size(X, 2)

    base_var = var(y) * n

    for j in 1:p
        x_j = X[:, j]
        unique_vals = sort(unique(x_j))

        for k in 1:length(unique_vals)-1
            thresh = (unique_vals[k] + unique_vals[k+1]) / 2

            left_mask = x_j .<= thresh
            right_mask = .!left_mask

            n_left = sum(left_mask)
            n_right = n - n_left

            if n_left < min_samples || n_right < min_samples
                continue
            end

            var_left = var(y[left_mask]) * n_left
            var_right = var(y[right_mask]) * n_right
            gain = base_var - var_left - var_right

            if gain > best_gain
                best_gain = gain
                best_feature = j
                best_threshold = thresh
            end
        end
    end

    if best_gain <= 0
        return node
    end

    node.is_leaf = false
    node.feature = best_feature
    node.threshold = best_threshold

    left_mask = X[:, best_feature] .<= best_threshold
    right_mask = .!left_mask

    node.left = _grow_bumping_tree(X[left_mask, :], y[left_mask],
                                   depth + 1, max_depth, min_samples)
    node.right = _grow_bumping_tree(X[right_mask, :], y[right_mask],
                                    depth + 1, max_depth, min_samples)

    return node
end

function predict(model::SimpleBumpingTree, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    n = size(X_new, 1)
    predictions = zeros(n)

    for i in 1:n
        predictions[i] = _predict_bumping_tree(model.tree, X_new[i, :])
    end

    return predictions
end

function _predict_bumping_tree(node::BumpingTreeNode, x::AbstractVector)
    if node.is_leaf
        return node.value
    end

    if x[node.feature] <= node.threshold
        return _predict_bumping_tree(node.left, x)
    else
        return _predict_bumping_tree(node.right, x)
    end
end

"""
    bumping_variable_selection(X, y; model_fn, n_bootstrap=100)

Use bumping to find stable variable subsets.

Identifies variables that are consistently selected across bootstrap samples.
"""
function bumping_variable_selection(X::AbstractMatrix{<:Real},
                                   y::AbstractVector{<:Real};
                                   model_fn::Function=nothing,
                                   n_bootstrap::Int=100,
                                   rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    X_f = Float64.(X)
    y_f = Float64.(y)

    # Count how often each variable is selected
    selection_counts = zeros(Int, p)

    for b in 1:n_bootstrap
        # Bootstrap sample
        boot_idx = rand(rng, 1:n, n)

        if model_fn !== nothing
            # Use provided model
            model = model_fn()
            fit!(model, X_f[boot_idx, :], y_f[boot_idx])

            # Get selected variables (depends on model type)
            selected = _get_selected_variables(model, p)
        else
            # Default: use LASSO for variable selection
            selected = _lasso_selection(X_f[boot_idx, :], y_f[boot_idx])
        end

        selection_counts[selected] .+= 1
    end

    # Selection frequency
    selection_freq = selection_counts ./ n_bootstrap

    # Stable variables (selected in >50% of bootstrap samples)
    stable_vars = findall(selection_freq .> 0.5)

    return (frequencies=selection_freq, stable_vars=stable_vars,
            counts=selection_counts)
end

function _get_selected_variables(model, p::Int)
    # Generic: check if model has coefficients
    if hasproperty(model, :β) && length(model.β) == p
        return findall(abs.(model.β) .> 1e-10)
    elseif hasproperty(model, :coefficients)
        coef = model.coefficients
        return findall(abs.(coef[2:end]) .> 1e-10)  # Skip intercept
    else
        return collect(1:p)  # Default: all variables
    end
end

function _lasso_selection(X::Matrix{Float64}, y::Vector{Float64})
    n, p = size(X)

    # Simple coordinate descent LASSO
    β = zeros(p)
    X_centered = X .- mean(X, dims=1)
    y_centered = y .- mean(y)

    λ = 0.1 * maximum(abs.(X_centered' * y_centered)) / n

    for iter in 1:100
        for j in 1:p
            residual = y_centered .- X_centered * β .+ X_centered[:, j] * β[j]
            ρ = dot(X_centered[:, j], residual) / n
            z = dot(X_centered[:, j], X_centered[:, j]) / n

            # Soft threshold
            if ρ > λ
                β[j] = (ρ - λ) / z
            elseif ρ < -λ
                β[j] = (ρ + λ) / z
            else
                β[j] = 0.0
            end
        end
    end

    return findall(abs.(β) .> 1e-10)
end

"""
    stability_selection(X, y; model_fn, n_bootstrap=100, threshold=0.6)

Stability selection (Meinshausen & Bühlmann, 2010).

Combine subsampling with variable selection for stable inference.
"""
function stability_selection(X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real};
                            model_fn::Function=nothing,
                            n_bootstrap::Int=100, threshold::Float64=0.6,
                            subsample_fraction::Float64=0.5,
                            rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    X_f = Float64.(X)
    y_f = Float64.(y)

    # Selection counts
    selection_counts = zeros(Int, p)
    sub_n = floor(Int, subsample_fraction * n)

    for b in 1:n_bootstrap
        # Subsample (without replacement)
        sub_idx = randperm(rng, n)[1:sub_n]

        if model_fn !== nothing
            model = model_fn()
            fit!(model, X_f[sub_idx, :], y_f[sub_idx])
            selected = _get_selected_variables(model, p)
        else
            selected = _lasso_selection(X_f[sub_idx, :], y_f[sub_idx])
        end

        selection_counts[selected] .+= 1
    end

    # Selection probabilities
    selection_prob = selection_counts ./ n_bootstrap

    # Selected variables (above threshold)
    selected_vars = findall(selection_prob .>= threshold)

    # Per-family error rate control (Meinshausen & Bühlmann)
    # E[V] ≤ q² / (2 * threshold - 1) * p / n_bootstrap
    # where V is number of false positives, q is average selection size

    avg_selected = mean(selection_counts)
    expected_fp = avg_selected^2 / (2 * threshold - 1) * p / n_bootstrap

    return (probabilities=selection_prob, selected=selected_vars,
            expected_false_positives=expected_fp, threshold=threshold)
end

is_fitted(model::SimpleBumpingTree) = model.fitted

export BumpingResult, bumping, bumping_with_comparison
export bumping_regression, SimpleBumpingTree
export bumping_variable_selection, stability_selection
export mse_loss, classification_loss
