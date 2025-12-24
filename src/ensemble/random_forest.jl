# ==============================================================================
# Random Forests (ESL Chapter 15)
# ==============================================================================
#
# Implementation of Random Forests for regression and classification.
#
# From ESL Section 15.1: "Random forests is a substantial modification of
# bagging that builds a large collection of de-correlated trees, and then
# averages them."
#
# Key innovations over bagging:
# 1. Random feature selection at each split (reduces correlation between trees)
# 2. Out-of-bag (OOB) error estimation
# 3. Variable importance measures
# 4. Proximity matrices for clustering and outlier detection
#
# Reference: ESL Chapter 15 - Random Forests
# ==============================================================================

# ==============================================================================
# Decision Tree Node Structures
# ==============================================================================

"""
    TreeNode

Abstract type for decision tree nodes.
"""
abstract type TreeNode end

"""
    RegressionLeaf <: TreeNode

Leaf node for regression trees, stores the predicted value.

From ESL Equation 9.13: At each terminal node, the prediction is the
average of training observations in that node.

# Fields
- `value::Float64`: Predicted value (mean of training targets in this leaf)
- `n_samples::Int`: Number of training samples in this leaf
"""
struct RegressionLeaf <: TreeNode
    value::Float64
    n_samples::Int
end

"""
    ClassificationLeaf <: TreeNode

Leaf node for classification trees, stores class probabilities.

From ESL Section 9.2.1: The class prediction is the majority class in the
terminal node, and probabilities are estimated by class proportions.

# Fields
- `class_probs::Vector{Float64}`: Class probability distribution
- `n_samples::Int`: Number of training samples in this leaf
- `majority_class::Int`: Most frequent class in this leaf
"""
struct ClassificationLeaf <: TreeNode
    class_probs::Vector{Float64}
    n_samples::Int
    majority_class::Int
end

"""
    SplitNode <: TreeNode

Internal node representing a split on a feature.

From ESL Section 9.2: At each node, we find the best split that minimizes
the total impurity of the two child nodes.

# Fields
- `feature_idx::Int`: Index of feature to split on
- `threshold::Float64`: Threshold value for split (x[feature_idx] ≤ threshold goes left)
- `left::TreeNode`: Left child (samples with feature ≤ threshold)
- `right::TreeNode`: Right child (samples with feature > threshold)
- `impurity::Float64`: Impurity at this node
- `n_samples::Int`: Number of samples at this node
- `impurity_decrease::Float64`: Decrease in impurity from this split
"""
struct SplitNode <: TreeNode
    feature_idx::Int
    threshold::Float64
    left::TreeNode
    right::TreeNode
    impurity::Float64
    n_samples::Int
    impurity_decrease::Float64
end

# ==============================================================================
# Helper Functions for Tree Building
# ==============================================================================

"""
    gini_impurity(y::AbstractVector{Int}, n_classes::Int)

Compute Gini impurity for classification.

From ESL Equation 9.17: Gini index = ∑ₖ p̂ₖ(1 - p̂ₖ) = 1 - ∑ₖ p̂ₖ²

where p̂ₖ is the proportion of class k in the node.

The Gini index is minimized when all samples belong to the same class.

# Arguments
- `y`: Integer class labels
- `n_classes`: Total number of classes

# Returns
- Gini impurity value
"""
function gini_impurity(y::AbstractVector{Int}, n_classes::Int)
    n = length(y)
    n == 0 && return 0.0

    counts = zeros(Int, n_classes)
    for yi in y
        counts[yi] += 1
    end

    gini = 1.0
    for count in counts
        if count > 0
            p = count / n
            gini -= p * p
        end
    end

    return gini
end

"""
    variance_impurity(y::AbstractVector{<:Real})

Compute variance (MSE) impurity for regression.

From ESL Section 9.2.1: For regression, we use squared-error node impurity:
Qₘ(T) = (1/Nₘ) ∑ᵢ∈Rₘ (yᵢ - ȳₘ)²

# Arguments
- `y`: Target values

# Returns
- Variance impurity
"""
function variance_impurity(y::AbstractVector{<:Real})
    n = length(y)
    n == 0 && return 0.0
    return var(y; corrected=false)
end

"""
    find_best_split(X::AbstractMatrix, y::AbstractVector, feature_indices::AbstractVector,
                    min_samples_split::Int, is_classification::Bool, n_classes::Int)

Find the best split among specified features.

From ESL Section 9.2: "Finding the best binary partition in terms of minimum
sum of squares is generally computationally infeasible. Hence we proceed with
a greedy algorithm."

# Arguments
- `X`: Feature matrix (n × p)
- `y`: Target values
- `feature_indices`: Indices of features to consider for splitting
- `min_samples_split`: Minimum samples required to split
- `is_classification`: Whether this is a classification problem
- `n_classes`: Number of classes (for classification)

# Returns
- `(best_feature, best_threshold, best_impurity_decrease)` or `nothing` if no valid split
"""
function find_best_split(X::AbstractMatrix, y::AbstractVector,
                         feature_indices::AbstractVector{Int},
                         min_samples_split::Int, is_classification::Bool,
                         n_classes::Int)
    n = size(X, 1)
    n < min_samples_split && return nothing

    # Compute current impurity
    current_impurity = if is_classification
        gini_impurity(y, n_classes)
    else
        variance_impurity(y)
    end

    best_impurity_decrease = 0.0
    best_feature = 0
    best_threshold = 0.0

    # Try each feature
    for feature_idx in feature_indices
        # Get unique values for this feature
        x_feature = X[:, feature_idx]
        unique_vals = unique(x_feature)

        # Skip if feature is constant
        length(unique_vals) < 2 && continue

        # Try splits at midpoints between consecutive unique values
        sorted_vals = sort(unique_vals)
        for i in 1:(length(sorted_vals) - 1)
            threshold = (sorted_vals[i] + sorted_vals[i + 1]) / 2

            # Split data
            left_mask = x_feature .<= threshold
            n_left = sum(left_mask)
            n_right = n - n_left

            # Check minimum samples
            if n_left < min_samples_split ÷ 2 || n_right < min_samples_split ÷ 2
                continue
            end

            # Compute impurity decrease
            if is_classification
                left_impurity = gini_impurity(y[left_mask], n_classes)
                right_impurity = gini_impurity(y[.!left_mask], n_classes)
            else
                left_impurity = variance_impurity(y[left_mask])
                right_impurity = variance_impurity(y[.!left_mask])
            end

            # Weighted impurity of children
            weighted_impurity = (n_left / n) * left_impurity + (n_right / n) * right_impurity
            impurity_decrease = current_impurity - weighted_impurity

            if impurity_decrease > best_impurity_decrease
                best_impurity_decrease = impurity_decrease
                best_feature = feature_idx
                best_threshold = threshold
            end
        end
    end

    # Return nothing if no good split found
    best_impurity_decrease <= 0.0 && return nothing

    return (feature=best_feature, threshold=best_threshold,
            impurity_decrease=best_impurity_decrease)
end

"""
    build_tree(X::AbstractMatrix, y::AbstractVector, feature_indices::AbstractVector,
               max_depth::Int, min_samples_split::Int, min_samples_leaf::Int,
               current_depth::Int, is_classification::Bool, n_classes::Int)

Recursively build a decision tree using CART algorithm.

From ESL Algorithm 9.1: Regression tree algorithm using recursive binary splitting.

# Arguments
- `X`: Feature matrix
- `y`: Target vector
- `feature_indices`: Available features for splitting
- `max_depth`: Maximum tree depth
- `min_samples_split`: Minimum samples to attempt split
- `min_samples_leaf`: Minimum samples in a leaf
- `current_depth`: Current depth in recursion
- `is_classification`: Whether building a classification tree
- `n_classes`: Number of classes (for classification)

# Returns
- TreeNode (either SplitNode or Leaf)
"""
function build_tree(X::AbstractMatrix, y::AbstractVector,
                    feature_indices::AbstractVector{Int},
                    max_depth::Int, min_samples_split::Int, min_samples_leaf::Int,
                    current_depth::Int, is_classification::Bool, n_classes::Int)
    n = length(y)

    # Check stopping criteria
    if current_depth >= max_depth || n < min_samples_split
        return create_leaf(y, is_classification, n_classes)
    end

    # Check if all targets are the same
    if is_classification
        if all(y .== y[1])
            return create_leaf(y, is_classification, n_classes)
        end
    else
        if all(y .≈ y[1])
            return create_leaf(y, is_classification, n_classes)
        end
    end

    # Find best split
    split_info = find_best_split(X, y, feature_indices, min_samples_split,
                                  is_classification, n_classes)

    if split_info === nothing
        return create_leaf(y, is_classification, n_classes)
    end

    # Split data
    left_mask = X[:, split_info.feature] .<= split_info.threshold
    n_left = sum(left_mask)
    n_right = n - n_left

    # Check minimum leaf size
    if n_left < min_samples_leaf || n_right < min_samples_leaf
        return create_leaf(y, is_classification, n_classes)
    end

    # Recursively build children
    left_child = build_tree(X[left_mask, :], y[left_mask], feature_indices,
                           max_depth, min_samples_split, min_samples_leaf,
                           current_depth + 1, is_classification, n_classes)

    right_child = build_tree(X[.!left_mask, :], y[.!left_mask], feature_indices,
                            max_depth, min_samples_split, min_samples_leaf,
                            current_depth + 1, is_classification, n_classes)

    # Compute current impurity
    current_impurity = if is_classification
        gini_impurity(y, n_classes)
    else
        variance_impurity(y)
    end

    return SplitNode(split_info.feature, split_info.threshold,
                     left_child, right_child, current_impurity, n,
                     split_info.impurity_decrease)
end

"""
    create_leaf(y::AbstractVector, is_classification::Bool, n_classes::Int)

Create an appropriate leaf node based on target values.
"""
function create_leaf(y::AbstractVector, is_classification::Bool, n_classes::Int)
    n = length(y)

    if is_classification
        # Compute class probabilities
        counts = zeros(Int, n_classes)
        for yi in y
            counts[yi] += 1
        end
        probs = counts ./ n
        majority_class = argmax(counts)
        return ClassificationLeaf(probs, n, majority_class)
    else
        # Return mean for regression
        return RegressionLeaf(mean(y), n)
    end
end

"""
    predict_tree(node::TreeNode, x::AbstractVector)

Predict a single sample using a decision tree.

# Arguments
- `node`: Root node of tree
- `x`: Feature vector for single sample

# Returns
- Prediction (Float64 for regression, class probabilities for classification)
"""
function predict_tree(node::RegressionLeaf, x::AbstractVector)
    return node.value
end

function predict_tree(node::ClassificationLeaf, x::AbstractVector)
    return node.class_probs
end

function predict_tree(node::SplitNode, x::AbstractVector)
    if x[node.feature_idx] <= node.threshold
        return predict_tree(node.left, x)
    else
        return predict_tree(node.right, x)
    end
end

"""
    compute_feature_importance!(importances::Vector{Float64}, node::TreeNode)

Accumulate feature importance from impurity decreases in tree.

From ESL Section 15.3.1: "At each split in each tree, the improvement in the
split-criterion is the importance measure attributed to the splitting variable."
"""
function compute_feature_importance!(importances::Vector{Float64}, node::TreeNode)
    return  # Leaf nodes don't contribute
end

function compute_feature_importance!(importances::Vector{Float64}, node::SplitNode)
    # Add this node's impurity decrease to the feature's importance
    # Weight by number of samples
    importances[node.feature_idx] += node.impurity_decrease * node.n_samples

    # Recursively process children
    compute_feature_importance!(importances, node.left)
    compute_feature_importance!(importances, node.right)
end

# ==============================================================================
# Random Forest Regressor
# ==============================================================================

"""
    RandomForestRegressor <: RegressionModel{Float64}

Random forest for regression tasks.

From ESL Section 15.1: "The essential idea in bagging is to average many noisy
but approximately unbiased models, and hence reduce the variance. Trees are
ideal candidates for bagging, since they can capture complex interaction
structures in the data, and if grown sufficiently deep, have relatively low bias."

Random forests improve upon bagging by:
1. Using random feature selection at each split (typically m = √p features)
2. This decorrelates the trees, reducing variance further

# Algorithm (ESL Algorithm 15.1)
For b = 1 to B:
  1. Draw a bootstrap sample Z* of size N from the training data
  2. Grow a random-forest tree Tᵦ to the bootstrapped data by recursively:
     a. Select m variables at random from the p variables
     b. Pick the best variable/split-point among the m
     c. Split the node into two daughter nodes
  3. Output the ensemble of trees {Tᵦ}₁ᴮ

Prediction: f̂ᵣf(x) = (1/B) ∑ᵦ₌₁ᴮ Tᵦ(x)

# Fields
- `n_trees::Int`: Number of trees in forest (B in ESL notation)
- `max_features::Union{Int,Symbol}`: Number of features to consider at each split
  - `:sqrt` uses √p (default, recommended in ESL)
  - `:log2` uses log₂(p)
  - Integer specifies exact number
- `max_depth::Int`: Maximum depth of each tree
- `min_samples_split::Int`: Minimum samples required to split a node
- `min_samples_leaf::Int`: Minimum samples required in a leaf
- `bootstrap::Bool`: Whether to use bootstrap sampling
- `trees::Vector{TreeNode}`: The fitted trees
- `oob_predictions::Vector{Float64}`: Out-of-bag predictions for training data
- `oob_error::Float64`: Out-of-bag MSE estimate
- `feature_importances::Vector{Float64}`: Variable importance scores
- `n_features::Int`: Number of features
- `fitted::Bool`: Whether model has been fitted
"""
mutable struct RandomForestRegressor <: RegressionModel{Float64}
    # Hyperparameters
    n_trees::Int
    max_features::Union{Int,Symbol}
    max_depth::Int
    min_samples_split::Int
    min_samples_leaf::Int
    bootstrap::Bool

    # Fitted components
    trees::Vector{TreeNode}
    oob_predictions::Vector{Float64}
    oob_counts::Vector{Int}
    oob_error::Float64
    feature_importances::Vector{Float64}

    # Metadata
    n_features::Int
    n_samples::Int
    fitted::Bool

    function RandomForestRegressor(;
        n_trees::Int=100,
        max_features::Union{Int,Symbol}=:sqrt,
        max_depth::Int=typemax(Int),
        min_samples_split::Int=2,
        min_samples_leaf::Int=1,
        bootstrap::Bool=true
    )
        n_trees > 0 || throw(ArgumentError("n_trees must be positive"))
        min_samples_split >= 2 || throw(ArgumentError("min_samples_split must be ≥ 2"))
        min_samples_leaf >= 1 || throw(ArgumentError("min_samples_leaf must be ≥ 1"))

        new(n_trees, max_features, max_depth, min_samples_split, min_samples_leaf,
            bootstrap, TreeNode[], Float64[], Int[], 0.0, Float64[],
            0, 0, false)
    end
end

"""
    fit!(model::RandomForestRegressor, X::AbstractMatrix, y::AbstractVector;
         rng::AbstractRNG=Random.GLOBAL_RNG, parallel::Bool=true)

Fit a random forest regressor to training data.

# Arguments
- `model`: RandomForestRegressor to fit
- `X`: Feature matrix (n × p)
- `y`: Target vector (length n)
- `rng`: Random number generator
- `parallel`: Use parallel tree building (if Julia has threads)

# Returns
- `model`: Fitted model (modified in place)
"""
function fit!(model::RandomForestRegressor, X::AbstractMatrix{<:Real},
              y::AbstractVector{<:Real};
              rng::AbstractRNG=Random.GLOBAL_RNG, parallel::Bool=true)
    n, p = size(X)
    length(y) == n || throw(DimensionMismatch("X and y must have same number of rows"))

    model.n_samples = n
    model.n_features = p

    # Determine number of features to consider at each split
    m = if model.max_features isa Symbol
        if model.max_features == :sqrt
            max(1, floor(Int, sqrt(p)))
        elseif model.max_features == :log2
            max(1, floor(Int, log2(p)))
        else
            throw(ArgumentError("max_features symbol must be :sqrt or :log2"))
        end
    else
        min(model.max_features, p)
    end

    # Initialize for OOB error estimation
    model.oob_predictions = zeros(n)
    model.oob_counts = zeros(Int, n)
    model.feature_importances = zeros(p)
    model.trees = Vector{TreeNode}(undef, model.n_trees)

    # Build trees (potentially in parallel)
    if parallel && Threads.nthreads() > 1
        # Parallel tree building
        Threads.@threads for b in 1:model.n_trees
            # Use different RNG for each thread
            thread_rng = Random.MersenneTwister(rand(rng, UInt))
            build_single_tree!(model, X, y, b, m, thread_rng)
        end
    else
        # Sequential tree building
        for b in 1:model.n_trees
            build_single_tree!(model, X, y, b, m, rng)
        end
    end

    # Compute OOB error
    oob_mask = model.oob_counts .> 0
    if sum(oob_mask) > 0
        oob_mean_pred = model.oob_predictions[oob_mask] ./ model.oob_counts[oob_mask]
        model.oob_error = mean((y[oob_mask] .- oob_mean_pred).^2)
    else
        model.oob_error = NaN
    end

    # Normalize feature importances
    if sum(model.feature_importances) > 0
        model.feature_importances ./= sum(model.feature_importances)
    end

    model.fitted = true
    return model
end

"""
    build_single_tree!(model::RandomForestRegressor, X, y, tree_idx, m, rng)

Build a single tree for the random forest.
"""
function build_single_tree!(model::RandomForestRegressor, X, y, tree_idx, m, rng)
    n = model.n_samples

    # Bootstrap sample
    if model.bootstrap
        boot_idx = rand(rng, 1:n, n)
        oob_idx = setdiff(1:n, unique(boot_idx))
        X_boot = X[boot_idx, :]
        y_boot = y[boot_idx]
    else
        boot_idx = 1:n
        oob_idx = Int[]
        X_boot = X
        y_boot = y
    end

    # Build tree with random feature selection at each split
    # For random forests, we select m features at each split
    # This is handled by passing a subset of features to each split
    tree = build_tree_rf(X_boot, y_boot, m, model.max_depth,
                         model.min_samples_split, model.min_samples_leaf,
                         1, false, 0, rng)

    model.trees[tree_idx] = tree

    # Compute OOB predictions (thread-safe accumulation needed for parallel)
    if !isempty(oob_idx)
        for idx in oob_idx
            pred = predict_tree(tree, X[idx, :])
            # Use atomic operations for thread safety
            Base.@lock model.oob_predictions begin
                model.oob_predictions[idx] += pred
                model.oob_counts[idx] += 1
            end
        end
    end

    # Accumulate feature importances (thread-safe)
    temp_importances = zeros(model.n_features)
    compute_feature_importance!(temp_importances, tree)
    Base.@lock model.feature_importances begin
        model.feature_importances .+= temp_importances
    end
end

"""
    build_tree_rf(X, y, m, max_depth, min_samples_split, min_samples_leaf,
                  current_depth, is_classification, n_classes, rng)

Build a tree with random feature selection (for random forest).

This differs from regular tree building by randomly selecting m features
at each split instead of considering all features.
"""
function build_tree_rf(X::AbstractMatrix, y::AbstractVector, m::Int,
                       max_depth::Int, min_samples_split::Int, min_samples_leaf::Int,
                       current_depth::Int, is_classification::Bool, n_classes::Int,
                       rng::AbstractRNG)
    n, p = size(X)

    # Check stopping criteria
    if current_depth >= max_depth || n < min_samples_split
        return create_leaf(y, is_classification, n_classes)
    end

    # Check if all targets are the same
    if is_classification
        if all(y .== y[1])
            return create_leaf(y, is_classification, n_classes)
        end
    else
        if length(unique(y)) == 1
            return create_leaf(y, is_classification, n_classes)
        end
    end

    # Randomly select m features to consider
    # From ESL Section 15.1: "At each split, a random sample of m predictors
    # is chosen as split candidates from the full set of p predictors"
    feature_indices = randperm(rng, p)[1:min(m, p)]

    # Find best split among selected features
    split_info = find_best_split(X, y, feature_indices, min_samples_split,
                                  is_classification, n_classes)

    if split_info === nothing
        return create_leaf(y, is_classification, n_classes)
    end

    # Split data
    left_mask = X[:, split_info.feature] .<= split_info.threshold
    n_left = sum(left_mask)
    n_right = n - n_left

    # Check minimum leaf size
    if n_left < min_samples_leaf || n_right < min_samples_leaf
        return create_leaf(y, is_classification, n_classes)
    end

    # Recursively build children
    left_child = build_tree_rf(X[left_mask, :], y[left_mask], m,
                              max_depth, min_samples_split, min_samples_leaf,
                              current_depth + 1, is_classification, n_classes, rng)

    right_child = build_tree_rf(X[.!left_mask, :], y[.!left_mask], m,
                               max_depth, min_samples_split, min_samples_leaf,
                               current_depth + 1, is_classification, n_classes, rng)

    # Compute current impurity
    current_impurity = if is_classification
        gini_impurity(y, n_classes)
    else
        variance_impurity(y)
    end

    return SplitNode(split_info.feature, split_info.threshold,
                     left_child, right_child, current_impurity, n,
                     split_info.impurity_decrease)
end

"""
    predict(model::RandomForestRegressor, X::AbstractMatrix)

Make predictions with fitted random forest regressor.

From ESL Section 15.1: f̂ᵣf(x) = (1/B) ∑ᵦ₌₁ᴮ Tᵦ(x)

# Arguments
- `model`: Fitted RandomForestRegressor
- `X`: Feature matrix (m × p)

# Returns
- Predictions (length m)
"""
function predict(model::RandomForestRegressor, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    size(X, 2) == model.n_features || throw(DimensionMismatch(
        "X has $(size(X, 2)) features, expected $(model.n_features)"))

    m = size(X, 1)
    predictions = zeros(m)

    for tree in model.trees
        for i in 1:m
            predictions[i] += predict_tree(tree, X[i, :])
        end
    end

    return predictions ./ model.n_trees
end

# ==============================================================================
# Random Forest Classifier
# ==============================================================================

"""
    RandomForestClassifier <: ClassificationModel{Int}

Random forest for classification tasks.

From ESL Section 15.1: For classification, the random forest prediction
is the majority vote over the B trees, or the class with the highest
average probability.

# Algorithm
Similar to regression, but:
- Uses Gini impurity for splits
- Predictions are by majority voting or averaging probabilities
- Recommended m = √p features per split

# Fields
Same as RandomForestRegressor, plus:
- `classes::Vector{Int}`: Unique class labels
- `n_classes::Int`: Number of classes
"""
mutable struct RandomForestClassifier <: ClassificationModel{Int}
    # Hyperparameters
    n_trees::Int
    max_features::Union{Int,Symbol}
    max_depth::Int
    min_samples_split::Int
    min_samples_leaf::Int
    bootstrap::Bool

    # Fitted components
    trees::Vector{TreeNode}
    oob_predictions::Matrix{Float64}  # n_samples × n_classes
    oob_counts::Vector{Int}
    oob_error::Float64
    feature_importances::Vector{Float64}

    # Metadata
    classes::Vector{Int}
    n_classes::Int
    n_features::Int
    n_samples::Int
    fitted::Bool

    function RandomForestClassifier(;
        n_trees::Int=100,
        max_features::Union{Int,Symbol}=:sqrt,
        max_depth::Int=typemax(Int),
        min_samples_split::Int=2,
        min_samples_leaf::Int=1,
        bootstrap::Bool=true
    )
        n_trees > 0 || throw(ArgumentError("n_trees must be positive"))
        min_samples_split >= 2 || throw(ArgumentError("min_samples_split must be ≥ 2"))
        min_samples_leaf >= 1 || throw(ArgumentError("min_samples_leaf must be ≥ 1"))

        new(n_trees, max_features, max_depth, min_samples_split, min_samples_leaf,
            bootstrap, TreeNode[], Matrix{Float64}(undef, 0, 0), Int[],
            0.0, Float64[], Int[], 0, 0, 0, false)
    end
end

"""
    fit!(model::RandomForestClassifier, X::AbstractMatrix, y::AbstractVector{<:Integer};
         rng::AbstractRNG=Random.GLOBAL_RNG, parallel::Bool=true)

Fit a random forest classifier to training data.

# Arguments
- `model`: RandomForestClassifier to fit
- `X`: Feature matrix (n × p)
- `y`: Target vector of integer class labels (length n)
- `rng`: Random number generator
- `parallel`: Use parallel tree building

# Returns
- `model`: Fitted model (modified in place)
"""
function fit!(model::RandomForestClassifier, X::AbstractMatrix{<:Real},
              y::AbstractVector{<:Integer};
              rng::AbstractRNG=Random.GLOBAL_RNG, parallel::Bool=true)
    n, p = size(X)
    length(y) == n || throw(DimensionMismatch("X and y must have same number of rows"))

    model.n_samples = n
    model.n_features = p
    model.classes = sort(unique(y))
    model.n_classes = length(model.classes)

    # Ensure classes are 1-indexed
    y_encoded = [findfirst(==(yi), model.classes) for yi in y]

    # Determine number of features to consider at each split
    m = if model.max_features isa Symbol
        if model.max_features == :sqrt
            max(1, floor(Int, sqrt(p)))
        elseif model.max_features == :log2
            max(1, floor(Int, log2(p)))
        else
            throw(ArgumentError("max_features symbol must be :sqrt or :log2"))
        end
    else
        min(model.max_features, p)
    end

    # Initialize for OOB error estimation
    model.oob_predictions = zeros(n, model.n_classes)
    model.oob_counts = zeros(Int, n)
    model.feature_importances = zeros(p)
    model.trees = Vector{TreeNode}(undef, model.n_trees)

    # Build trees
    if parallel && Threads.nthreads() > 1
        Threads.@threads for b in 1:model.n_trees
            thread_rng = Random.MersenneTwister(rand(rng, UInt))
            build_single_tree_classifier!(model, X, y_encoded, b, m, thread_rng)
        end
    else
        for b in 1:model.n_trees
            build_single_tree_classifier!(model, X, y_encoded, b, m, rng)
        end
    end

    # Compute OOB error
    oob_mask = model.oob_counts .> 0
    if sum(oob_mask) > 0
        oob_probs = model.oob_predictions[oob_mask, :] ./ model.oob_counts[oob_mask]
        oob_pred = [argmax(oob_probs[i, :]) for i in 1:size(oob_probs, 1)]
        model.oob_error = mean(oob_pred .!= y_encoded[oob_mask])
    else
        model.oob_error = NaN
    end

    # Normalize feature importances
    if sum(model.feature_importances) > 0
        model.feature_importances ./= sum(model.feature_importances)
    end

    model.fitted = true
    return model
end

"""
    build_single_tree_classifier!(model::RandomForestClassifier, X, y, tree_idx, m, rng)

Build a single tree for the random forest classifier.
"""
function build_single_tree_classifier!(model::RandomForestClassifier, X, y, tree_idx, m, rng)
    n = model.n_samples

    # Bootstrap sample
    if model.bootstrap
        boot_idx = rand(rng, 1:n, n)
        oob_idx = setdiff(1:n, unique(boot_idx))
        X_boot = X[boot_idx, :]
        y_boot = y[boot_idx]
    else
        boot_idx = 1:n
        oob_idx = Int[]
        X_boot = X
        y_boot = y
    end

    # Build classification tree
    tree = build_tree_rf(X_boot, y_boot, m, model.max_depth,
                         model.min_samples_split, model.min_samples_leaf,
                         1, true, model.n_classes, rng)

    model.trees[tree_idx] = tree

    # Compute OOB predictions
    if !isempty(oob_idx)
        for idx in oob_idx
            probs = predict_tree(tree, X[idx, :])
            Base.@lock model.oob_predictions begin
                model.oob_predictions[idx, :] .+= probs
                model.oob_counts[idx] += 1
            end
        end
    end

    # Accumulate feature importances
    temp_importances = zeros(model.n_features)
    compute_feature_importance!(temp_importances, tree)
    Base.@lock model.feature_importances begin
        model.feature_importances .+= temp_importances
    end
end

"""
    predict_proba(model::RandomForestClassifier, X::AbstractMatrix)

Predict class probabilities with fitted random forest classifier.

From ESL Section 15.1: Average the class probabilities across all trees.

# Arguments
- `model`: Fitted RandomForestClassifier
- `X`: Feature matrix (m × p)

# Returns
- Probability matrix (m × n_classes)
"""
function predict_proba(model::RandomForestClassifier, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    size(X, 2) == model.n_features || throw(DimensionMismatch(
        "X has $(size(X, 2)) features, expected $(model.n_features)"))

    m = size(X, 1)
    probs = zeros(m, model.n_classes)

    for tree in model.trees
        for i in 1:m
            tree_probs = predict_tree(tree, X[i, :])
            probs[i, :] .+= tree_probs
        end
    end

    return probs ./ model.n_trees
end

"""
    predict(model::RandomForestClassifier, X::AbstractMatrix)

Make class predictions with fitted random forest classifier.

# Arguments
- `model`: Fitted RandomForestClassifier
- `X`: Feature matrix (m × p)

# Returns
- Predicted class labels (length m)
"""
function predict(model::RandomForestClassifier, X::AbstractMatrix{<:Real})
    probs = predict_proba(model, X)
    class_indices = [argmax(probs[i, :]) for i in 1:size(X, 1)]
    return [model.classes[idx] for idx in class_indices]
end

# ==============================================================================
# Variable Importance
# ==============================================================================

"""
    impurity_importance(model::Union{RandomForestRegressor,RandomForestClassifier})

Get variable importance based on impurity decrease.

From ESL Section 15.3.1: "At each split in each tree, the improvement in the
split-criterion is the importance measure attributed to the splitting variable,
and is accumulated over all the trees in the forest separately for each variable."

This is also called "Gini importance" or "mean decrease in impurity."

# Arguments
- `model`: Fitted random forest model

# Returns
- Vector of importance scores (one per feature)
"""
function impurity_importance(model::Union{RandomForestRegressor,RandomForestClassifier})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    return copy(model.feature_importances)
end

"""
    permutation_importance(model::Union{RandomForestRegressor,RandomForestClassifier},
                          X::AbstractMatrix, y::AbstractVector;
                          n_repeats::Int=10, rng::AbstractRNG=Random.GLOBAL_RNG)

Compute permutation-based variable importance.

From ESL Section 15.3.2: "The second measure is the total decrease in node
impurities from splitting on the variable, averaged over all trees."

However, permutation importance is more robust: we randomly permute each
feature and measure the decrease in model performance (increase in error).

# Algorithm
For each feature j:
  1. Record baseline OOB error
  2. Permute feature j values in OOB samples
  3. Compute new OOB error
  4. Importance = increase in error
  5. Repeat and average over n_repeats

# Arguments
- `model`: Fitted random forest
- `X`: Feature matrix (same as training data for OOB-based importance)
- `y`: Target vector
- `n_repeats`: Number of permutation repeats
- `rng`: Random number generator

# Returns
- Vector of importance scores (one per feature)
"""
function permutation_importance(model::RandomForestRegressor,
                               X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real};
                               n_repeats::Int=10, rng::AbstractRNG=Random.GLOBAL_RNG)
    model.fitted || throw(ErrorException("Model must be fitted first"))
    n, p = size(X)

    # Compute baseline error
    baseline_pred = predict(model, X)
    baseline_error = mean((y .- baseline_pred).^2)

    importances = zeros(p)

    for feature_idx in 1:p
        feature_importance = 0.0

        for _ in 1:n_repeats
            # Create copy with permuted feature
            X_perm = copy(X)
            X_perm[:, feature_idx] .= X_perm[randperm(rng, n), feature_idx]

            # Compute error with permuted feature
            perm_pred = predict(model, X_perm)
            perm_error = mean((y .- perm_pred).^2)

            # Importance is increase in error
            feature_importance += (perm_error - baseline_error)
        end

        importances[feature_idx] = feature_importance / n_repeats
    end

    return importances
end

function permutation_importance(model::RandomForestClassifier,
                               X::AbstractMatrix{<:Real}, y::AbstractVector{<:Integer};
                               n_repeats::Int=10, rng::AbstractRNG=Random.GLOBAL_RNG)
    model.fitted || throw(ErrorException("Model must be fitted first"))
    n, p = size(X)

    # Encode y
    y_encoded = [findfirst(==(yi), model.classes) for yi in y]

    # Compute baseline error (misclassification rate)
    baseline_pred = predict(model, X)
    baseline_pred_encoded = [findfirst(==(yi), model.classes) for yi in baseline_pred]
    baseline_error = mean(baseline_pred_encoded .!= y_encoded)

    importances = zeros(p)

    for feature_idx in 1:p
        feature_importance = 0.0

        for _ in 1:n_repeats
            X_perm = copy(X)
            X_perm[:, feature_idx] .= X_perm[randperm(rng, n), feature_idx]

            perm_pred = predict(model, X_perm)
            perm_pred_encoded = [findfirst(==(yi), model.classes) for yi in perm_pred]
            perm_error = mean(perm_pred_encoded .!= y_encoded)

            feature_importance += (perm_error - baseline_error)
        end

        importances[feature_idx] = feature_importance / n_repeats
    end

    return importances
end

# ==============================================================================
# Proximity Matrix
# ==============================================================================

"""
    proximity_matrix(model::Union{RandomForestRegressor,RandomForestClassifier},
                     X::AbstractMatrix)

Compute the proximity matrix for samples.

From ESL Section 15.2: "After a training set is run down all of the trees,
the proximities can be formed into an n × n matrix. The (i,j) element is the
fraction of trees in which observations i and j fall in the same terminal node."

The proximity matrix can be used for:
1. Clustering observations (via MDS or hierarchical clustering)
2. Outlier detection (samples with low average proximity to others)
3. Missing value imputation

# Arguments
- `model`: Fitted random forest
- `X`: Feature matrix (m × p)

# Returns
- Proximity matrix (m × m), values in [0, 1]
"""
function proximity_matrix(model::Union{RandomForestRegressor,RandomForestClassifier},
                         X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    m = size(X, 1)

    # Initialize proximity matrix
    prox = zeros(m, m)

    # For each tree, find which samples end up in the same leaf
    for tree in model.trees
        # Get leaf assignments for all samples
        leaves = [get_leaf_id(tree, X[i, :]) for i in 1:m]

        # Increment proximity for samples in same leaf
        for i in 1:m
            for j in i:m
                if leaves[i] == leaves[j]
                    prox[i, j] += 1
                    if i != j
                        prox[j, i] += 1
                    end
                end
            end
        end
    end

    # Normalize by number of trees
    return prox ./ model.n_trees
end

"""
    get_leaf_id(node::TreeNode, x::AbstractVector, id::Int=1)

Get unique identifier for the leaf that sample x falls into.

# Arguments
- `node`: Current tree node
- `x`: Feature vector
- `id`: Current node ID (for tracking position in tree)

# Returns
- Leaf ID
"""
function get_leaf_id(node::Union{RegressionLeaf,ClassificationLeaf},
                     x::AbstractVector, id::Int=1)
    return id
end

function get_leaf_id(node::SplitNode, x::AbstractVector, id::Int=1)
    if x[node.feature_idx] <= node.threshold
        return get_leaf_id(node.left, x, 2 * id)  # Left child
    else
        return get_leaf_id(node.right, x, 2 * id + 1)  # Right child
    end
end

# ==============================================================================
# Out-of-Bag Methods
# ==============================================================================

"""
    oob_score(model::Union{RandomForestRegressor,RandomForestClassifier})

Get the out-of-bag error estimate.

From ESL Section 15.3.3: "The out-of-bag error estimate is almost identical
to that obtained by N-fold cross-validation, but is much more convenient."

For regression: Returns OOB MSE
For classification: Returns OOB misclassification rate

# Arguments
- `model`: Fitted random forest

# Returns
- OOB error estimate
"""
function oob_score(model::Union{RandomForestRegressor,RandomForestClassifier})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    return model.oob_error
end

"""
    oob_predictions(model::Union{RandomForestRegressor,RandomForestClassifier})

Get the out-of-bag predictions for training samples.

# Arguments
- `model`: Fitted random forest

# Returns
- OOB predictions (for regression) or probabilities (for classification)
"""
function oob_predictions(model::RandomForestRegressor)
    model.fitted || throw(ErrorException("Model must be fitted first"))

    oob_mask = model.oob_counts .> 0
    predictions = fill(NaN, model.n_samples)
    predictions[oob_mask] = model.oob_predictions[oob_mask] ./ model.oob_counts[oob_mask]

    return predictions
end

function oob_predictions(model::RandomForestClassifier)
    model.fitted || throw(ErrorException("Model must be fitted first"))

    oob_mask = model.oob_counts .> 0
    n_with_oob = sum(oob_mask)
    probs = zeros(model.n_samples, model.n_classes)

    for i in 1:model.n_samples
        if oob_mask[i]
            probs[i, :] = model.oob_predictions[i, :] ./ model.oob_counts[i]
        else
            probs[i, :] .= NaN
        end
    end

    return probs
end

# ==============================================================================
# Utility Functions
# ==============================================================================

"""
    n_features(model::Union{RandomForestRegressor,RandomForestClassifier})

Get number of features the model was trained on.
"""
function n_features(model::Union{RandomForestRegressor,RandomForestClassifier})
    model.fitted || return nothing
    return model.n_features
end

"""
    n_classes(model::RandomForestClassifier)

Get number of classes for classification model.
"""
function n_classes(model::RandomForestClassifier)
    model.fitted || return nothing
    return model.n_classes
end

is_fitted(model::Union{RandomForestRegressor,RandomForestClassifier}) = model.fitted

# ==============================================================================
# Pretty Printing
# ==============================================================================

function Base.show(io::IO, model::RandomForestRegressor)
    if model.fitted
        print(io, "RandomForestRegressor(n_trees=$(model.n_trees), ",
              "max_features=$(model.max_features), ",
              "oob_error=$(round(model.oob_error, digits=4)))")
    else
        print(io, "RandomForestRegressor(n_trees=$(model.n_trees), ",
              "max_features=$(model.max_features), not fitted)")
    end
end

function Base.show(io::IO, model::RandomForestClassifier)
    if model.fitted
        print(io, "RandomForestClassifier(n_trees=$(model.n_trees), ",
              "max_features=$(model.max_features), ",
              "n_classes=$(model.n_classes), ",
              "oob_error=$(round(model.oob_error, digits=4)))")
    else
        print(io, "RandomForestClassifier(n_trees=$(model.n_trees), ",
              "max_features=$(model.max_features), not fitted)")
    end
end

# ==============================================================================
# Exports
# ==============================================================================

export RandomForestRegressor, RandomForestClassifier
export fit!, predict, predict_proba
export impurity_importance, permutation_importance
export proximity_matrix
export oob_score, oob_predictions
export n_features, n_classes, is_fitted
