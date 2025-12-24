# ==============================================================================
# Boosting Regularization Methods (ESL Section 10.12)
# ==============================================================================
#
# Regularization techniques for gradient boosting to prevent overfitting.
#
# Reference: ESL Section 10.12 - Regularization
# ==============================================================================

"""
    regularized_gradient_boosting(X, y; <options>)

Gradient boosting with comprehensive regularization options.

From ESL Section 10.12: Several regularization strategies:
1. Shrinkage (learning rate): Scale each tree contribution by ν ∈ (0,1]
2. Subsampling: Train each tree on random subset of data
3. Early stopping: Stop before complete convergence
4. Tree constraints: Limit depth, leaves, etc.
"""
function regularized_gradient_boosting(X::AbstractMatrix{<:Real},
                                      y::AbstractVector{<:Real};
                                      learning_rate::Float64=0.1,
                                      n_estimators::Int=1000,
                                      subsample::Float64=0.5,
                                      max_depth::Int=3,
                                      min_samples_leaf::Int=10,
                                      validation_fraction::Float64=0.2,
                                      early_stopping_rounds::Int=50,
                                      verbose::Bool=false,
                                      rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    X_f = Float64.(X)
    y_f = Float64.(y)

    # Split into train/validation
    n_val = floor(Int, validation_fraction * n)
    n_train = n - n_val

    perm = randperm(rng, n)
    train_idx = perm[1:n_train]
    val_idx = perm[n_train+1:end]

    X_train, y_train = X_f[train_idx, :], y_f[train_idx]
    X_val, y_val = X_f[val_idx, :], y_f[val_idx]

    # Initialize
    base_pred = mean(y_train)
    ŷ_train = fill(base_pred, n_train)
    ŷ_val = fill(base_pred, n_val)

    trees = Any[]
    train_scores = Float64[]
    val_scores = Float64[]

    best_val_score = Inf
    best_n_trees = 0
    rounds_no_improve = 0

    for t in 1:n_estimators
        # Subsample
        sub_n = ceil(Int, subsample * n_train)
        sub_idx = randperm(rng, n_train)[1:sub_n]

        # Compute residuals
        residuals = y_train .- ŷ_train

        # Fit tree to residuals (simplified)
        tree = _fit_regression_tree(X_train[sub_idx, :], residuals[sub_idx],
                                   max_depth, min_samples_leaf)

        push!(trees, tree)

        # Update predictions
        tree_pred_train = _predict_tree(tree, X_train)
        tree_pred_val = _predict_tree(tree, X_val)

        ŷ_train .+= learning_rate .* tree_pred_train
        ŷ_val .+= learning_rate .* tree_pred_val

        # Scores
        train_score = mean((y_train .- ŷ_train).^2)
        val_score = mean((y_val .- ŷ_val).^2)

        push!(train_scores, train_score)
        push!(val_scores, val_score)

        if verbose && t % 50 == 0
            println("Round $t: train=$(round(train_score, digits=4)), val=$(round(val_score, digits=4))")
        end

        # Early stopping
        if val_score < best_val_score
            best_val_score = val_score
            best_n_trees = t
            rounds_no_improve = 0
        else
            rounds_no_improve += 1
            if rounds_no_improve >= early_stopping_rounds
                if verbose
                    println("Early stopping at round $t (best: $best_n_trees)")
                end
                break
            end
        end
    end

    # Trim to best number of trees
    trees = trees[1:best_n_trees]

    # Prediction function
    function predict_fn(X_new)
        m = size(X_new, 1)
        preds = fill(base_pred, m)
        for tree in trees
            preds .+= learning_rate .* _predict_tree(tree, X_new)
        end
        return preds
    end

    return (predict=predict_fn, trees=trees, n_trees=best_n_trees,
            train_scores=train_scores, val_scores=val_scores,
            base_prediction=base_pred)
end

# Simple regression tree for demonstration
function _fit_regression_tree(X::Matrix{Float64}, y::Vector{Float64},
                             max_depth::Int, min_samples::Int)
    return _grow_simple_tree(X, y, 0, max_depth, min_samples)
end

mutable struct SimpleTreeNode
    feature::Int
    threshold::Float64
    value::Float64
    left::Union{SimpleTreeNode, Nothing}
    right::Union{SimpleTreeNode, Nothing}
    is_leaf::Bool

    SimpleTreeNode() = new(0, 0.0, 0.0, nothing, nothing, true)
end

function _grow_simple_tree(X::Matrix{Float64}, y::Vector{Float64},
                          depth::Int, max_depth::Int, min_samples::Int)
    node = SimpleTreeNode()
    n = length(y)
    node.value = mean(y)

    if depth >= max_depth || n < 2 * min_samples
        return node
    end

    best_gain = 0.0
    best_feature = 0
    best_threshold = 0.0
    p = size(X, 2)

    base_var = var(y) * n

    for j in 1:p
        x_j = X[:, j]
        sorted_idx = sortperm(x_j)

        for i in min_samples:n-min_samples
            thresh = (x_j[sorted_idx[i]] + x_j[sorted_idx[i+1]]) / 2

            left_idx = x_j .<= thresh
            right_idx = .!left_idx

            n_left = sum(left_idx)
            n_right = n - n_left

            if n_left < min_samples || n_right < min_samples
                continue
            end

            var_left = var(y[left_idx]) * n_left
            var_right = var(y[right_idx]) * n_right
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

    node.left = _grow_simple_tree(X[left_mask, :], y[left_mask],
                                 depth + 1, max_depth, min_samples)
    node.right = _grow_simple_tree(X[right_mask, :], y[right_mask],
                                  depth + 1, max_depth, min_samples)

    return node
end

function _predict_tree(node::SimpleTreeNode, X::Matrix{Float64})
    n = size(X, 1)
    predictions = zeros(n)
    for i in 1:n
        predictions[i] = _predict_single_tree(node, X[i, :])
    end
    return predictions
end

function _predict_single_tree(node::SimpleTreeNode, x::AbstractVector)
    if node.is_leaf
        return node.value
    end

    if x[node.feature] <= node.threshold
        return _predict_single_tree(node.left, x)
    else
        return _predict_single_tree(node.right, x)
    end
end

"""
    optimal_n_estimators_cv(X, y; lambdas, learning_rates, k=5)

Cross-validate to find optimal regularization parameters.
"""
function optimal_boosting_params_cv(X::AbstractMatrix{<:Real},
                                   y::AbstractVector{<:Real};
                                   learning_rates::AbstractVector=[0.01, 0.05, 0.1, 0.2],
                                   max_depths::AbstractVector=[2, 3, 4, 5],
                                   subsamples::AbstractVector=[0.5, 0.8, 1.0],
                                   k::Int=5, max_trees::Int=500,
                                   rng::AbstractRNG=Random.GLOBAL_RNG)
    n = size(X, 1)
    folds = partition_indices(n, k; rng=rng)

    best_params = nothing
    best_score = Inf

    results = []

    for lr in learning_rates
        for depth in max_depths
            for subsample in subsamples
                cv_scores = Float64[]

                for (fold, test_idx) in enumerate(folds)
                    train_idx = vcat([folds[j] for j in 1:k if j != fold]...)

                    result = regularized_gradient_boosting(
                        X[train_idx, :], y[train_idx];
                        learning_rate=lr, max_depth=depth, subsample=subsample,
                        n_estimators=max_trees, validation_fraction=0.2,
                        early_stopping_rounds=20, rng=rng
                    )

                    ŷ_test = result.predict(X[test_idx, :])
                    push!(cv_scores, mean((y[test_idx] .- ŷ_test).^2))
                end

                mean_score = mean(cv_scores)
                push!(results, (lr=lr, depth=depth, subsample=subsample,
                               score=mean_score, std=std(cv_scores)))

                if mean_score < best_score
                    best_score = mean_score
                    best_params = (learning_rate=lr, max_depth=depth,
                                  subsample=subsample)
                end
            end
        end
    end

    return (best_params=best_params, best_score=best_score, all_results=results)
end

"""
    shrinkage_analysis(X, y; learning_rates, n_estimators=1000)

Analyze the effect of shrinkage on boosting performance.

From ESL: Smaller learning rates generally require more trees but often
achieve better performance.
"""
function shrinkage_analysis(X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real};
                           learning_rates::AbstractVector=[0.01, 0.05, 0.1, 0.2, 0.5, 1.0],
                           n_estimators::Int=1000, validation_fraction::Float64=0.2,
                           rng::AbstractRNG=Random.GLOBAL_RNG)
    n = size(X, 1)
    n_val = floor(Int, validation_fraction * n)

    perm = randperm(rng, n)
    train_idx = perm[1:n-n_val]
    val_idx = perm[n-n_val+1:end]

    X_train, y_train = Float64.(X[train_idx, :]), Float64.(y[train_idx])
    X_val, y_val = Float64.(X[val_idx, :]), Float64.(y[val_idx])

    results = Dict()

    for lr in learning_rates
        ŷ_train = fill(mean(y_train), length(y_train))
        ŷ_val = fill(mean(y_train), length(y_val))

        val_scores = Float64[]

        for t in 1:n_estimators
            residuals = y_train .- ŷ_train
            tree = _fit_regression_tree(X_train, residuals, 3, 10)

            ŷ_train .+= lr .* _predict_tree(tree, X_train)
            ŷ_val .+= lr .* _predict_tree(tree, X_val)

            push!(val_scores, mean((y_val .- ŷ_val).^2))
        end

        results[lr] = (scores=val_scores, best_score=minimum(val_scores),
                      best_round=argmin(val_scores))
    end

    return results
end

export regularized_gradient_boosting, optimal_boosting_params_cv, shrinkage_analysis
