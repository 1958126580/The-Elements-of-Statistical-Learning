# ==============================================================================
# Variable Importance Methods (ESL Section 15.3.2)
# ==============================================================================
#
# Methods for measuring variable importance in ensemble models.
#
# Reference: ESL Section 15.3.2 - Variable Importance
# ==============================================================================

"""
    AbstractImportanceMethod

Abstract type for variable importance computation methods.
"""
abstract type AbstractImportanceMethod end

"""
    PermutationImportance <: AbstractImportanceMethod

Permutation-based variable importance (Breiman, 2001).

From ESL: Measure importance by permuting each variable and observing
the decrease in prediction accuracy. Works for any model type.

# Algorithm
1. Compute baseline score on test/OOB data
2. For each variable j:
   a. Permute values of variable j
   b. Compute score with permuted data
   c. Importance = baseline_score - permuted_score
"""
struct PermutationImportance <: AbstractImportanceMethod
    n_repeats::Int
    random_state::Union{Nothing, Int}

    PermutationImportance(; n_repeats::Int=10, random_state=nothing) =
        new(n_repeats, random_state)
end

"""
    compute_importance(method::PermutationImportance, model, X, y;
                      score_fn=mse_score, rng=Random.GLOBAL_RNG)

Compute permutation importance for each feature.

# Arguments
- `model`: Fitted model with predict method
- `X`: Feature matrix
- `y`: Target vector
- `score_fn`: Scoring function (lower is worse, like MSE)
"""
function compute_importance(method::PermutationImportance, model,
                           X::AbstractMatrix{<:Real}, y::AbstractVector;
                           score_fn::Function=mse_score,
                           rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    X_f = Float64.(X)
    y_f = Float64.(y)

    # Baseline score
    ŷ = predict(model, X_f)
    baseline_score = score_fn(y_f, ŷ)

    # Importance for each feature
    importances = zeros(p)
    importance_std = zeros(p)

    for j in 1:p
        scores = zeros(method.n_repeats)

        for r in 1:method.n_repeats
            # Permute column j
            X_permuted = copy(X_f)
            X_permuted[:, j] = X_f[randperm(rng, n), j]

            ŷ_perm = predict(model, X_permuted)
            scores[r] = score_fn(y_f, ŷ_perm)
        end

        # Importance = increase in error after permutation
        importances[j] = mean(scores) - baseline_score
        importance_std[j] = std(scores)
    end

    return (importance=importances, std=importance_std,
            baseline_score=baseline_score)
end

# Default scoring function (MSE - lower is better, so permutation increases it)
function mse_score(y_true, y_pred)
    return mean((y_true .- y_pred).^2)
end

function accuracy_score(y_true, y_pred)
    # For classification, return negative accuracy (so increase = worse)
    return -mean(y_true .== y_pred)
end

"""
    ImpurityImportance <: AbstractImportanceMethod

Impurity-based importance (Gini importance for trees).

From ESL: For tree-based methods, importance is the total decrease
in node impurity from splits on that variable, averaged over all trees.

Also known as Mean Decrease in Impurity (MDI).
"""
struct ImpurityImportance <: AbstractImportanceMethod end

"""
    compute_importance(method::ImpurityImportance, model)

Compute impurity-based importance from tree ensemble.
"""
function compute_importance(method::ImpurityImportance, model)
    # Check if model has trees with impurity information
    if !hasproperty(model, :trees)
        throw(ArgumentError("Model must have trees field for impurity importance"))
    end

    # Get number of features from first tree
    p = _get_n_features(model)
    importance = zeros(p)

    for tree in model.trees
        _accumulate_impurity_importance!(importance, tree)
    end

    # Normalize
    if sum(importance) > 0
        importance ./= sum(importance)
    end

    return (importance=importance,)
end

function _get_n_features(model)
    if hasproperty(model, :n_features)
        return model.n_features
    else
        # Infer from trees
        return _max_feature_in_tree(model.trees[1])
    end
end

function _max_feature_in_tree(node)
    if node === nothing || (hasproperty(node, :is_leaf) && node.is_leaf)
        return 0
    end

    max_feat = hasproperty(node, :feature) ? node.feature : 0

    if hasproperty(node, :left) && node.left !== nothing
        max_feat = max(max_feat, _max_feature_in_tree(node.left))
    end
    if hasproperty(node, :right) && node.right !== nothing
        max_feat = max(max_feat, _max_feature_in_tree(node.right))
    end

    return max_feat
end

function _accumulate_impurity_importance!(importance::Vector{Float64}, node)
    if node === nothing
        return
    end

    if hasproperty(node, :is_leaf) && node.is_leaf
        return
    end

    # Add impurity decrease for this split
    if hasproperty(node, :feature) && hasproperty(node, :gain)
        if node.feature > 0 && node.feature <= length(importance)
            importance[node.feature] += max(node.gain, 0.0)
        end
    end

    # Recurse
    if hasproperty(node, :left)
        _accumulate_impurity_importance!(importance, node.left)
    end
    if hasproperty(node, :right)
        _accumulate_impurity_importance!(importance, node.right)
    end
end

"""
    DropColumnImportance <: AbstractImportanceMethod

Drop-column importance: retrain model without each feature.

Most computationally expensive but provides unbiased importance
for correlated features.
"""
struct DropColumnImportance <: AbstractImportanceMethod end

"""
    compute_importance(method::DropColumnImportance, model_type, X, y;
                      score_fn, cv_folds=5, rng)

Compute drop-column importance by retraining without each feature.
"""
function compute_importance(method::DropColumnImportance, model_type::Type,
                           X::AbstractMatrix{<:Real}, y::AbstractVector;
                           score_fn::Function=mse_score, cv_folds::Int=5,
                           model_kwargs::NamedTuple=NamedTuple(),
                           rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    X_f = Float64.(X)
    y_f = Float64.(y)

    # Baseline score with all features
    baseline_score = _cv_score(model_type, X_f, y_f, score_fn, cv_folds,
                               model_kwargs, rng)

    importance = zeros(p)

    for j in 1:p
        # Create data without feature j
        X_dropped = X_f[:, setdiff(1:p, j)]

        # CV score without this feature
        dropped_score = _cv_score(model_type, X_dropped, y_f, score_fn,
                                  cv_folds, model_kwargs, rng)

        # Importance = increase in error when dropped
        importance[j] = dropped_score - baseline_score
    end

    return (importance=importance, baseline_score=baseline_score)
end

function _cv_score(model_type::Type, X, y, score_fn, k, model_kwargs, rng)
    n = size(X, 1)
    folds = partition_indices(n, k; rng=rng)

    scores = Float64[]

    for (fold, test_idx) in enumerate(folds)
        train_idx = vcat([folds[j] for j in 1:k if j != fold]...)

        model = model_type(; model_kwargs...)
        fit!(model, X[train_idx, :], y[train_idx])

        ŷ = predict(model, X[test_idx, :])
        push!(scores, score_fn(y[test_idx], ŷ))
    end

    return mean(scores)
end

"""
    SHAPImportance <: AbstractImportanceMethod

SHAP (SHapley Additive exPlanations) importance.

Based on Shapley values from game theory. Provides fair attribution
of feature contributions to predictions.

Note: Full SHAP is computationally expensive (2^p subsets).
This implements approximate SHAP using sampling.
"""
struct SHAPImportance <: AbstractImportanceMethod
    n_samples::Int

    SHAPImportance(; n_samples::Int=100) = new(n_samples)
end

"""
    compute_importance(method::SHAPImportance, model, X;
                      background_data=nothing, rng)

Compute approximate SHAP values.

# Arguments
- `background_data`: Reference data for computing expectations
"""
function compute_importance(method::SHAPImportance, model,
                           X::AbstractMatrix{<:Real};
                           background_data::Union{Nothing, AbstractMatrix}=nothing,
                           rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    X_f = Float64.(X)

    if background_data === nothing
        background_data = X_f
    end
    n_bg = size(background_data, 1)

    # SHAP values for each instance and feature
    shap_values = zeros(n, p)

    for i in 1:n
        x = X_f[i, :]

        for j in 1:p
            # Approximate Shapley value by sampling coalitions
            marginal_contributions = Float64[]

            for s in 1:method.n_samples
                # Random coalition (subset of features)
                coalition = rand(rng, Bool, p)
                coalition[j] = false  # Exclude feature j

                # Random background instance
                bg_idx = rand(rng, 1:n_bg)
                bg = background_data[bg_idx, :]

                # Construct instances with/without feature j
                x_with = copy(bg)
                x_without = copy(bg)

                for k in 1:p
                    if coalition[k]
                        x_with[k] = x[k]
                        x_without[k] = x[k]
                    end
                end
                x_with[j] = x[j]

                # Marginal contribution
                pred_with = predict(model, reshape(x_with, 1, p))[1]
                pred_without = predict(model, reshape(x_without, 1, p))[1]
                push!(marginal_contributions, pred_with - pred_without)
            end

            shap_values[i, j] = mean(marginal_contributions)
        end
    end

    # Aggregate importance (mean absolute SHAP value)
    importance = vec(mean(abs.(shap_values), dims=1))

    return (importance=importance, shap_values=shap_values)
end

"""
    VariableImportanceResult

Container for variable importance results.
"""
struct VariableImportanceResult
    importance::Vector{Float64}
    feature_names::Vector{String}
    method::String
    std::Union{Nothing, Vector{Float64}}
end

"""
    rank_features(result::VariableImportanceResult)

Rank features by importance (highest first).
"""
function rank_features(result::VariableImportanceResult)
    perm = sortperm(result.importance, rev=true)
    return [(rank=i, feature=result.feature_names[perm[i]],
             importance=result.importance[perm[i]])
            for i in 1:length(perm)]
end

"""
    variable_importance(model, X, y; method=:permutation, feature_names=nothing)

Unified interface for computing variable importance.

# Arguments
- `method`: :permutation, :impurity, :shap
- `feature_names`: Optional names for features
"""
function variable_importance(model, X::AbstractMatrix{<:Real},
                            y::AbstractVector;
                            method::Symbol=:permutation,
                            feature_names::Union{Nothing, Vector{String}}=nothing,
                            rng::AbstractRNG=Random.GLOBAL_RNG)
    p = size(X, 2)

    if feature_names === nothing
        feature_names = ["X$i" for i in 1:p]
    end

    if method == :permutation
        result = compute_importance(PermutationImportance(), model, X, Float64.(y); rng=rng)
        return VariableImportanceResult(result.importance, feature_names,
                                        "permutation", result.std)
    elseif method == :impurity
        result = compute_importance(ImpurityImportance(), model)
        return VariableImportanceResult(result.importance, feature_names,
                                        "impurity", nothing)
    elseif method == :shap
        result = compute_importance(SHAPImportance(), model, X; rng=rng)
        return VariableImportanceResult(result.importance, feature_names,
                                        "shap", nothing)
    else
        throw(ArgumentError("Unknown importance method: $method"))
    end
end

"""
    compare_importance_methods(model, X, y; rng)

Compare different importance methods on the same model.
"""
function compare_importance_methods(model, X::AbstractMatrix{<:Real},
                                   y::AbstractVector;
                                   rng::AbstractRNG=Random.GLOBAL_RNG)
    p = size(X, 2)
    feature_names = ["X$i" for i in 1:p]

    results = Dict{Symbol, VariableImportanceResult}()

    # Permutation
    perm_result = compute_importance(PermutationImportance(n_repeats=10),
                                    model, X, Float64.(y); rng=rng)
    results[:permutation] = VariableImportanceResult(
        perm_result.importance, feature_names, "permutation", perm_result.std)

    # Try impurity if applicable
    try
        imp_result = compute_importance(ImpurityImportance(), model)
        results[:impurity] = VariableImportanceResult(
            imp_result.importance, feature_names, "impurity", nothing)
    catch
        # Model doesn't support impurity importance
    end

    return results
end

"""
    partial_dependence_importance(model, X; n_grid=20)

Compute importance based on partial dependence range.

Features with larger range in partial dependence are more important.
"""
function partial_dependence_importance(model, X::AbstractMatrix{<:Real};
                                       n_grid::Int=20)
    n, p = size(X)
    X_f = Float64.(X)

    importance = zeros(p)

    for j in 1:p
        # Grid for feature j
        grid = range(minimum(X_f[:, j]), maximum(X_f[:, j]), length=n_grid)

        pd_values = zeros(n_grid)

        for (k, val) in enumerate(grid)
            X_modified = copy(X_f)
            X_modified[:, j] .= val
            pd_values[k] = mean(predict(model, X_modified))
        end

        # Importance = range of partial dependence
        importance[j] = maximum(pd_values) - minimum(pd_values)
    end

    # Normalize
    if sum(importance) > 0
        importance ./= sum(importance)
    end

    return importance
end

export AbstractImportanceMethod, PermutationImportance, ImpurityImportance
export DropColumnImportance, SHAPImportance
export compute_importance, variable_importance
export VariableImportanceResult, rank_features
export compare_importance_methods, partial_dependence_importance
export mse_score, accuracy_score
