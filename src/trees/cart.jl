# ==============================================================================
# CART: Classification and Regression Trees (ESL Chapter 9)
# ==============================================================================
#
# This file implements the complete CART algorithm including tree growing,
# cost-complexity pruning, and cross-validation for optimal tree selection.
#
# Reference: ESL Chapter 9 - Additive Models, Trees, and Related Methods
#            Specifically Section 9.2 - Tree-Based Methods
# ==============================================================================

"""
    DecisionTreeNode

Represents a node in a decision tree (binary tree structure).

# Fields
- `is_leaf::Bool`: Whether this is a terminal node
- `prediction::Union{Float64, Int}`: Prediction value (mean for regression, mode for classification)
- `split_feature::Int`: Index of feature to split on (0 for leaf nodes)
- `split_value::Float64`: Threshold value for split
- `left::Union{DecisionTreeNode, Nothing}`: Left child (≤ threshold)
- `right::Union{DecisionTreeNode, Nothing}`: Right child (> threshold)
- `n_samples::Int`: Number of samples in this node
- `impurity::Float64`: Node impurity (RSS for regression, Gini/entropy for classification)
- `value::Vector{Float64}`: Distribution of values (for classification: class counts)
- `depth::Int`: Depth of this node in tree (root = 0)
"""
mutable struct DecisionTreeNode
    is_leaf::Bool
    prediction::Float64  # Can represent both continuous and discrete (class index)
    split_feature::Int
    split_value::Float64
    left::Union{DecisionTreeNode, Nothing}
    right::Union{DecisionTreeNode, Nothing}
    n_samples::Int
    impurity::Float64
    value::Vector{Float64}
    depth::Int

    function DecisionTreeNode(; is_leaf=true, prediction=0.0, split_feature=0,
                              split_value=0.0, left=nothing, right=nothing,
                              n_samples=0, impurity=0.0, value=Float64[],
                              depth=0)
        new(is_leaf, prediction, split_feature, split_value, left, right,
            n_samples, impurity, value, depth)
    end
end

# ==============================================================================
# Splitting Criteria (ESL Section 9.2.3)
# ==============================================================================

"""
    SplitCriterion

Abstract type for splitting criteria used in tree construction.
"""
abstract type SplitCriterion end

"""
    RSS <: SplitCriterion

Residual Sum of Squares criterion for regression trees.

From ESL Equation 9.13: For regression, we seek the split that minimizes:

    ∑(i∈R₁) (yᵢ - ȳ₁)² + ∑(i∈R₂) (yᵢ - ȳ₂)²

where R₁ and R₂ are the two regions, and ȳ₁, ȳ₂ are the means in each region.
"""
struct RSS <: SplitCriterion end

"""
    GiniIndex <: SplitCriterion

Gini index for classification trees.

From ESL Equation 9.16: The Gini index is defined as:

    ∑ₖ p̂ₘₖ(1 - p̂ₘₖ)

where p̂ₘₖ is the proportion of class k observations in node m.
This measures node impurity - a small value indicates node purity.
"""
struct GiniIndex <: SplitCriterion end

"""
    Entropy <: SplitCriterion

Cross-entropy (deviance) for classification trees.

From ESL Equation 9.17: The cross-entropy or deviance is:

    -∑ₖ p̂ₘₖ log(p̂ₘₖ)

Alternative to Gini index for measuring node impurity.
"""
struct Entropy <: SplitCriterion end

"""
    compute_impurity(criterion::SplitCriterion, y::AbstractVector)

Compute node impurity according to the specified criterion.
"""
function compute_impurity(::RSS, y::AbstractVector{<:Real})
    if isempty(y)
        return 0.0
    end
    ȳ = mean(y)
    return sum((y .- ȳ).^2) / length(y)
end

function compute_impurity(::GiniIndex, y::AbstractVector{<:Integer})
    if isempty(y)
        return 0.0
    end
    n = length(y)
    classes = unique(y)
    gini = 0.0
    for c in classes
        p = count(==(c), y) / n
        gini += p * (1 - p)
    end
    return gini
end

function compute_impurity(::Entropy, y::AbstractVector{<:Integer})
    if isempty(y)
        return 0.0
    end
    n = length(y)
    classes = unique(y)
    entropy = 0.0
    for c in classes
        p = count(==(c), y) / n
        if p > 0
            entropy -= p * log2(p)
        end
    end
    return entropy
end

# ==============================================================================
# Regression Tree (ESL Section 9.2)
# ==============================================================================

"""
    RegressionTree <: RegressionModel{Float64}

CART regression tree with cost-complexity pruning.

From ESL Section 9.2: A regression tree partitions the feature space into
regions and fits a constant (the mean) in each region. The tree is grown
greedily by recursively partitioning each region to minimize RSS.

Cost-complexity pruning (ESL Section 9.2.2): We find the subtree Tₐ ⊂ T₀
that minimizes:

    Cₐ(T) = ∑ₘ ∑(xᵢ∈Rₘ) (yᵢ - ŷₘ)² + α|T|

where |T| is the number of terminal nodes, and α ≥ 0 is the complexity parameter.

# Fields
- `root::Union{DecisionTreeNode, Nothing}`: Root node of the tree
- `max_depth::Int`: Maximum tree depth (default: -1 for unlimited)
- `min_samples_split::Int`: Minimum samples required to split (default: 2)
- `min_samples_leaf::Int`: Minimum samples required in leaf (default: 1)
- `min_impurity_decrease::Float64`: Minimum impurity decrease for split (default: 0.0)
- `criterion::SplitCriterion`: Splitting criterion (default: RSS())
- `fitted::Bool`: Whether model is fitted
- `n_features::Int`: Number of input features
- `n_samples::Int`: Number of training samples
- `feature_importances::Vector{Float64}`: Importance of each feature
- `pruning_alphas::Vector{Float64}`: Sequence of α values for pruning
- `pruned_trees::Vector{DecisionTreeNode}`: Sequence of pruned subtrees

# Example
```julia
# Fit a regression tree
tree = RegressionTree(max_depth=5, min_samples_split=10)
fit!(tree, X, y)

# Predict
ŷ = predict(tree, X_test)

# Prune using cross-validation
α_opt = prune_cv!(tree, X, y, n_folds=5)
ŷ_pruned = predict(tree, X_test)

# Variable importance
importance = feature_importance(tree)
```
"""
mutable struct RegressionTree <: RegressionModel{Float64}
    root::Union{DecisionTreeNode, Nothing}
    max_depth::Int
    min_samples_split::Int
    min_samples_leaf::Int
    min_impurity_decrease::Float64
    criterion::SplitCriterion
    fitted::Bool
    n_features::Int
    n_samples::Int
    feature_importances::Vector{Float64}
    pruning_alphas::Vector{Float64}
    pruned_trees::Vector{DecisionTreeNode}

    function RegressionTree(; max_depth::Int=-1,
                           min_samples_split::Int=2,
                           min_samples_leaf::Int=1,
                           min_impurity_decrease::Float64=0.0,
                           criterion::SplitCriterion=RSS())
        max_depth >= -1 || throw(ArgumentError("max_depth must be ≥ -1"))
        min_samples_split >= 2 || throw(ArgumentError("min_samples_split must be ≥ 2"))
        min_samples_leaf >= 1 || throw(ArgumentError("min_samples_leaf must be ≥ 1"))

        new(nothing, max_depth, min_samples_split, min_samples_leaf,
            min_impurity_decrease, criterion, false, 0, 0, Float64[],
            Float64[], DecisionTreeNode[])
    end
end

"""
    fit!(tree::RegressionTree, X::AbstractMatrix, y::AbstractVector)

Fit a regression tree using the CART algorithm.

From ESL Algorithm 9.1: Regression tree algorithm:
1. Start with all data in root node
2. For each node, find the best split (j, s) that minimizes:
   min[min(∑(xᵢ∈R₁) (yᵢ - c₁)²) + min(∑(xᵢ∈R₂) (yᵢ - c₂)²)]
3. Recursively split child nodes until stopping criteria met
4. Assign each terminal node the mean of training observations in it

# Algorithm
1. Grow full tree
2. Compute cost-complexity pruning sequence
"""
function fit!(tree::RegressionTree, X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real})
    n, p = size(X)
    length(y) == n || throw(DimensionMismatch("X and y must have same number of samples"))

    tree.n_samples = n
    tree.n_features = p
    tree.feature_importances = zeros(p)

    # Convert to Float64 for consistency
    X_f = Float64.(X)
    y_f = Float64.(y)

    # Grow the tree recursively
    tree.root = grow_tree(X_f, y_f, 1:n, tree.criterion, 0,
                         tree.max_depth, tree.min_samples_split,
                         tree.min_samples_leaf, tree.min_impurity_decrease,
                         tree.feature_importances)

    # Normalize feature importances
    if sum(tree.feature_importances) > 0
        tree.feature_importances ./= sum(tree.feature_importances)
    end

    tree.fitted = true
    return tree
end

"""
    grow_tree(X, y, indices, criterion, depth, max_depth,
              min_samples_split, min_samples_leaf, min_impurity_decrease,
              feature_importances)

Recursively grow a decision tree.

From ESL Section 9.2.1: At each node, we exhaustively search over all
features and all possible split points to find the best split.
"""
function grow_tree(X::Matrix{Float64}, y::Vector{Float64},
                  indices::AbstractVector{Int},
                  criterion::SplitCriterion, depth::Int,
                  max_depth::Int, min_samples_split::Int,
                  min_samples_leaf::Int, min_impurity_decrease::Float64,
                  feature_importances::Vector{Float64})
    n = length(indices)
    y_node = y[indices]

    # Compute node statistics
    node_impurity = compute_impurity(criterion, y_node)
    node_prediction = mean(y_node)
    node_value = [node_prediction]  # For regression, just store the mean

    # Check stopping criteria
    if (max_depth >= 0 && depth >= max_depth) ||
       n < min_samples_split ||
       n < 2 * min_samples_leaf ||
       node_impurity < 1e-10
        return DecisionTreeNode(
            is_leaf=true,
            prediction=node_prediction,
            n_samples=n,
            impurity=node_impurity,
            value=node_value,
            depth=depth
        )
    end

    # Find best split
    best_feature, best_value, best_impurity_decrease = find_best_split(
        X, y, indices, criterion, min_samples_leaf
    )

    # If no valid split found or impurity decrease too small, make leaf
    if best_feature == 0 || best_impurity_decrease < min_impurity_decrease
        return DecisionTreeNode(
            is_leaf=true,
            prediction=node_prediction,
            n_samples=n,
            impurity=node_impurity,
            value=node_value,
            depth=depth
        )
    end

    # Update feature importance
    # Importance = weighted impurity decrease
    feature_importances[best_feature] += (n / length(y)) * best_impurity_decrease

    # Split the data
    left_mask = X[indices, best_feature] .<= best_value
    left_indices = indices[left_mask]
    right_indices = indices[.!left_mask]

    # Recursively build children
    left_child = grow_tree(X, y, left_indices, criterion, depth + 1,
                          max_depth, min_samples_split, min_samples_leaf,
                          min_impurity_decrease, feature_importances)

    right_child = grow_tree(X, y, right_indices, criterion, depth + 1,
                           max_depth, min_samples_split, min_samples_leaf,
                           min_impurity_decrease, feature_importances)

    return DecisionTreeNode(
        is_leaf=false,
        prediction=node_prediction,
        split_feature=best_feature,
        split_value=best_value,
        left=left_child,
        right=right_child,
        n_samples=n,
        impurity=node_impurity,
        value=node_value,
        depth=depth
    )
end

"""
    find_best_split(X, y, indices, criterion, min_samples_leaf)

Find the best split for a node.

From ESL Section 9.2.1: For each feature j and split point s, we define:
    R₁(j,s) = {X | Xⱼ ≤ s} and R₂(j,s) = {X | Xⱼ > s}

And seek to solve:
    min[min(∑(xᵢ∈R₁) (yᵢ - c₁)²) + min(∑(xᵢ∈R₂) (yᵢ - c₂)²)]

For regression, the inner minimization is solved by:
    ĉ₁ = avg(yᵢ | xᵢ ∈ R₁) and ĉ₂ = avg(yᵢ | xᵢ ∈ R₂)
"""
function find_best_split(X::Matrix{Float64}, y::Vector{Float64},
                        indices::AbstractVector{Int},
                        criterion::SplitCriterion,
                        min_samples_leaf::Int)
    n, p = size(X)
    y_node = y[indices]
    parent_impurity = compute_impurity(criterion, y_node)

    best_feature = 0
    best_value = 0.0
    best_impurity_decrease = -Inf

    # Try all features
    for j in 1:p
        # Get unique sorted values for this feature
        x_j = X[indices, j]
        sorted_unique = sort(unique(x_j))

        # Try all split points (midpoints between consecutive unique values)
        for i in 1:(length(sorted_unique) - 1)
            split_value = (sorted_unique[i] + sorted_unique[i + 1]) / 2

            # Split the data
            left_mask = x_j .<= split_value
            right_mask = .!left_mask

            n_left = sum(left_mask)
            n_right = sum(right_mask)

            # Check minimum samples constraint
            if n_left < min_samples_leaf || n_right < min_samples_leaf
                continue
            end

            # Compute impurities
            y_left = y_node[left_mask]
            y_right = y_node[right_mask]

            impurity_left = compute_impurity(criterion, y_left)
            impurity_right = compute_impurity(criterion, y_right)

            # Weighted impurity of children
            child_impurity = (n_left * impurity_left + n_right * impurity_right) / length(y_node)

            # Impurity decrease (ESL Equation 9.15)
            impurity_decrease = parent_impurity - child_impurity

            if impurity_decrease > best_impurity_decrease
                best_impurity_decrease = impurity_decrease
                best_feature = j
                best_value = split_value
            end
        end
    end

    return best_feature, best_value, best_impurity_decrease
end

function predict(tree::RegressionTree, X::AbstractMatrix{<:Real})
    tree.fitted || throw(ErrorException("Model must be fitted first"))
    size(X, 2) == tree.n_features || throw(DimensionMismatch(
        "Expected $(tree.n_features) features, got $(size(X, 2))"))

    n = size(X, 1)
    predictions = zeros(Float64, n)

    for i in 1:n
        predictions[i] = predict_one(tree.root, X[i, :])
    end

    return predictions
end

"""
    predict_one(node::DecisionTreeNode, x::AbstractVector)

Predict for a single sample by traversing the tree.
"""
function predict_one(node::Union{DecisionTreeNode, Nothing}, x::AbstractVector)
    node === nothing && throw(ErrorException("Cannot predict with null node"))

    # If leaf, return prediction
    if node.is_leaf
        return node.prediction
    end

    # Otherwise, recurse
    if x[node.split_feature] <= node.split_value
        return predict_one(node.left, x)
    else
        return predict_one(node.right, x)
    end
end

# ==============================================================================
# Classification Tree
# ==============================================================================

"""
    ClassificationTree <: ClassificationModel{Int}

CART classification tree with cost-complexity pruning.

From ESL Section 9.2.4: In a classification tree, we predict the most
common class in each terminal node. The Gini index or cross-entropy
are used as splitting criteria.

# Fields
- Same as RegressionTree, plus:
- `classes::Vector{Int}`: Unique class labels
- `n_classes::Int`: Number of classes

# Example
```julia
# Fit a classification tree
tree = ClassificationTree(max_depth=10, criterion=GiniIndex())
fit!(tree, X, y)

# Predict classes
ŷ = predict(tree, X_test)

# Predict class probabilities
probs = predict_proba(tree, X_test)
```
"""
mutable struct ClassificationTree <: ClassificationModel{Int}
    root::Union{DecisionTreeNode, Nothing}
    max_depth::Int
    min_samples_split::Int
    min_samples_leaf::Int
    min_impurity_decrease::Float64
    criterion::SplitCriterion
    fitted::Bool
    n_features::Int
    n_samples::Int
    classes::Vector{Int}
    n_classes::Int
    feature_importances::Vector{Float64}
    pruning_alphas::Vector{Float64}
    pruned_trees::Vector{DecisionTreeNode}

    function ClassificationTree(; max_depth::Int=-1,
                               min_samples_split::Int=2,
                               min_samples_leaf::Int=1,
                               min_impurity_decrease::Float64=0.0,
                               criterion::SplitCriterion=GiniIndex())
        max_depth >= -1 || throw(ArgumentError("max_depth must be ≥ -1"))
        min_samples_split >= 2 || throw(ArgumentError("min_samples_split must be ≥ 2"))
        min_samples_leaf >= 1 || throw(ArgumentError("min_samples_leaf must be ≥ 1"))

        new(nothing, max_depth, min_samples_split, min_samples_leaf,
            min_impurity_decrease, criterion, false, 0, 0, Int[], 0,
            Float64[], Float64[], DecisionTreeNode[])
    end
end

function fit!(tree::ClassificationTree, X::AbstractMatrix{<:Real}, y::AbstractVector{<:Integer})
    n, p = size(X)
    length(y) == n || throw(DimensionMismatch("X and y must have same number of samples"))

    tree.n_samples = n
    tree.n_features = p
    tree.classes = sort(unique(y))
    tree.n_classes = length(tree.classes)
    tree.feature_importances = zeros(p)

    # Convert to Float64 and Int
    X_f = Float64.(X)
    y_int = Int.(y)

    # Grow the tree recursively
    tree.root = grow_classification_tree(X_f, y_int, 1:n, tree.criterion, 0,
                                         tree.max_depth, tree.min_samples_split,
                                         tree.min_samples_leaf, tree.min_impurity_decrease,
                                         tree.classes, tree.feature_importances)

    # Normalize feature importances
    if sum(tree.feature_importances) > 0
        tree.feature_importances ./= sum(tree.feature_importances)
    end

    tree.fitted = true
    return tree
end

"""
    grow_classification_tree(X, y, indices, criterion, depth, ...)

Recursively grow a classification tree.
"""
function grow_classification_tree(X::Matrix{Float64}, y::Vector{Int},
                                 indices::AbstractVector{Int},
                                 criterion::SplitCriterion, depth::Int,
                                 max_depth::Int, min_samples_split::Int,
                                 min_samples_leaf::Int, min_impurity_decrease::Float64,
                                 classes::Vector{Int},
                                 feature_importances::Vector{Float64})
    n = length(indices)
    y_node = y[indices]

    # Compute node statistics
    node_impurity = compute_impurity(criterion, y_node)

    # Count classes and find most common
    class_counts = [count(==(c), y_node) for c in classes]
    node_value = Float64.(class_counts)
    most_common_class = classes[argmax(class_counts)]

    # Check stopping criteria
    if (max_depth >= 0 && depth >= max_depth) ||
       n < min_samples_split ||
       n < 2 * min_samples_leaf ||
       node_impurity < 1e-10 ||
       length(unique(y_node)) == 1  # All same class
        return DecisionTreeNode(
            is_leaf=true,
            prediction=Float64(most_common_class),
            n_samples=n,
            impurity=node_impurity,
            value=node_value,
            depth=depth
        )
    end

    # Find best split
    best_feature, best_value, best_impurity_decrease = find_best_split_classification(
        X, y, indices, criterion, min_samples_leaf, classes
    )

    # If no valid split found or impurity decrease too small, make leaf
    if best_feature == 0 || best_impurity_decrease < min_impurity_decrease
        return DecisionTreeNode(
            is_leaf=true,
            prediction=Float64(most_common_class),
            n_samples=n,
            impurity=node_impurity,
            value=node_value,
            depth=depth
        )
    end

    # Update feature importance
    feature_importances[best_feature] += (n / length(y)) * best_impurity_decrease

    # Split the data
    left_mask = X[indices, best_feature] .<= best_value
    left_indices = indices[left_mask]
    right_indices = indices[.!left_mask]

    # Recursively build children
    left_child = grow_classification_tree(X, y, left_indices, criterion, depth + 1,
                                         max_depth, min_samples_split, min_samples_leaf,
                                         min_impurity_decrease, classes, feature_importances)

    right_child = grow_classification_tree(X, y, right_indices, criterion, depth + 1,
                                          max_depth, min_samples_split, min_samples_leaf,
                                          min_impurity_decrease, classes, feature_importances)

    return DecisionTreeNode(
        is_leaf=false,
        prediction=Float64(most_common_class),
        split_feature=best_feature,
        split_value=best_value,
        left=left_child,
        right=right_child,
        n_samples=n,
        impurity=node_impurity,
        value=node_value,
        depth=depth
    )
end

function find_best_split_classification(X::Matrix{Float64}, y::Vector{Int},
                                       indices::AbstractVector{Int},
                                       criterion::SplitCriterion,
                                       min_samples_leaf::Int,
                                       classes::Vector{Int})
    n, p = size(X)
    y_node = y[indices]
    parent_impurity = compute_impurity(criterion, y_node)

    best_feature = 0
    best_value = 0.0
    best_impurity_decrease = -Inf

    # Try all features
    for j in 1:p
        # Get unique sorted values for this feature
        x_j = X[indices, j]
        sorted_unique = sort(unique(x_j))

        # Try all split points
        for i in 1:(length(sorted_unique) - 1)
            split_value = (sorted_unique[i] + sorted_unique[i + 1]) / 2

            # Split the data
            left_mask = x_j .<= split_value
            right_mask = .!left_mask

            n_left = sum(left_mask)
            n_right = sum(right_mask)

            # Check minimum samples constraint
            if n_left < min_samples_leaf || n_right < min_samples_leaf
                continue
            end

            # Compute impurities
            y_left = y_node[left_mask]
            y_right = y_node[right_mask]

            impurity_left = compute_impurity(criterion, y_left)
            impurity_right = compute_impurity(criterion, y_right)

            # Weighted impurity of children
            child_impurity = (n_left * impurity_left + n_right * impurity_right) / length(y_node)

            # Impurity decrease
            impurity_decrease = parent_impurity - child_impurity

            if impurity_decrease > best_impurity_decrease
                best_impurity_decrease = impurity_decrease
                best_feature = j
                best_value = split_value
            end
        end
    end

    return best_feature, best_value, best_impurity_decrease
end

function predict(tree::ClassificationTree, X::AbstractMatrix{<:Real})
    tree.fitted || throw(ErrorException("Model must be fitted first"))
    size(X, 2) == tree.n_features || throw(DimensionMismatch(
        "Expected $(tree.n_features) features, got $(size(X, 2))"))

    n = size(X, 1)
    predictions = zeros(Int, n)

    for i in 1:n
        predictions[i] = Int(predict_one(tree.root, X[i, :]))
    end

    return predictions
end

"""
    predict_proba(tree::ClassificationTree, X::AbstractMatrix)

Predict class probabilities for each sample.

From ESL Section 9.2.5: The probability of class k in node m is:
    p̂ₘₖ = (# of class k observations in node m) / (# observations in node m)
"""
function predict_proba(tree::ClassificationTree, X::AbstractMatrix{<:Real})
    tree.fitted || throw(ErrorException("Model must be fitted first"))
    size(X, 2) == tree.n_features || throw(DimensionMismatch(
        "Expected $(tree.n_features) features, got $(size(X, 2))"))

    n = size(X, 1)
    probabilities = zeros(Float64, n, tree.n_classes)

    for i in 1:n
        node = get_leaf_node(tree.root, X[i, :])
        # Normalize class counts to get probabilities
        probabilities[i, :] = node.value ./ sum(node.value)
    end

    return probabilities
end

"""
    get_leaf_node(node::DecisionTreeNode, x::AbstractVector)

Get the leaf node for a given sample.
"""
function get_leaf_node(node::DecisionTreeNode, x::AbstractVector)
    if node.is_leaf
        return node
    end

    if x[node.split_feature] <= node.split_value
        return get_leaf_node(node.left, x)
    else
        return get_leaf_node(node.right, x)
    end
end

# ==============================================================================
# Cost-Complexity Pruning (ESL Section 9.2.2)
# ==============================================================================

"""
    prune!(tree::Union{RegressionTree, ClassificationTree}, α::Float64)

Prune tree using cost-complexity parameter α.

From ESL Equation 9.19: We seek the subtree Tₐ that minimizes:

    Cₐ(T) = ∑ₘ Nₘ Qₘ(T) + α|T|

where:
- Nₘ is the number of observations in terminal node m
- Qₘ(T) is the node impurity
- |T| is the number of terminal nodes
- α ≥ 0 trades off tree size and goodness of fit

For each α, there is a unique smallest tree Tₐ that minimizes Cₐ(T).
"""
function prune!(tree::Union{RegressionTree, ClassificationTree}, α::Float64)
    tree.fitted || throw(ErrorException("Model must be fitted first"))
    α >= 0 || throw(ArgumentError("α must be non-negative"))

    # Clone the tree and prune the clone
    tree.root = prune_node(tree.root, α, tree.criterion)
    return tree
end

"""
    prune_node(node::DecisionTreeNode, α::Float64, criterion::SplitCriterion)

Recursively prune a node based on cost-complexity criterion.

From ESL: For each internal node, we compare the cost-complexity of:
1. Keeping the subtree: Cₐ(Tₜ) = R(Tₜ) + α|Tₜ|
2. Collapsing to leaf: Cₐ(t) = R(t) + α

where R(T) = ∑ₘ Nₘ Qₘ(T) is the total impurity.

If Cₐ(t) ≤ Cₐ(Tₜ), we prune (collapse the subtree to a leaf).
"""
function prune_node(node::Union{DecisionTreeNode, Nothing}, α::Float64,
                   criterion::SplitCriterion)
    node === nothing && return nothing

    if node.is_leaf
        return node
    end

    # Recursively prune children first
    node.left = prune_node(node.left, α, criterion)
    node.right = prune_node(node.right, α, criterion)

    # Compute cost of subtree
    subtree_cost = compute_subtree_cost(node, α)

    # Compute cost if we make this a leaf
    leaf_cost = node.n_samples * node.impurity + α

    # Prune if leaf is better or equal
    if leaf_cost <= subtree_cost
        return DecisionTreeNode(
            is_leaf=true,
            prediction=node.prediction,
            n_samples=node.n_samples,
            impurity=node.impurity,
            value=node.value,
            depth=node.depth
        )
    end

    return node
end

"""
    compute_subtree_cost(node::DecisionTreeNode, α::Float64)

Compute the cost-complexity Cₐ(T) for a subtree.
"""
function compute_subtree_cost(node::DecisionTreeNode, α::Float64)
    if node.is_leaf
        return node.n_samples * node.impurity + α
    end

    left_cost = compute_subtree_cost(node.left, α)
    right_cost = compute_subtree_cost(node.right, α)

    return left_cost + right_cost
end

"""
    compute_pruning_path(tree::Union{RegressionTree, ClassificationTree})

Compute the sequence of pruned trees for different α values.

From ESL Section 9.2.2: The algorithm produces a finite sequence of
subtrees T₀ ⊃ T₁ ⊃ ... ⊃ {root} as α increases from 0 to ∞.

# Algorithm (ESL Algorithm 9.2: Weakest Link Pruning)
1. Start with full tree T₀
2. For each internal node, compute:
   gₜ = [R(t) - R(Tₜ)] / (|Tₜ| - 1)
   where t is the node and Tₜ is its subtree
3. Find node with smallest gₜ and prune it
4. Repeat until only root remains

# Returns
- Vector of (α, tree) pairs
"""
function compute_pruning_path(tree::Union{RegressionTree, ClassificationTree})
    tree.fitted || throw(ErrorException("Model must be fitted first"))

    pruning_sequence = Tuple{Float64, DecisionTreeNode}[]

    # Start with full tree (α = 0)
    current_tree = deepcopy(tree.root)
    push!(pruning_sequence, (0.0, deepcopy(current_tree)))

    # Iteratively prune weakest link
    while !current_tree.is_leaf
        # Find weakest link
        α_min, weakest_node_path = find_weakest_link(current_tree)

        if α_min == Inf
            break  # No more nodes to prune
        end

        # Prune the weakest link
        current_tree = prune_weakest_link(current_tree, weakest_node_path)
        push!(pruning_sequence, (α_min, deepcopy(current_tree)))
    end

    return pruning_sequence
end

"""
    find_weakest_link(node::DecisionTreeNode)

Find the internal node with smallest gₜ = [R(t) - R(Tₜ)] / (|Tₜ| - 1).

This is the "weakest link" that will be pruned next.
"""
function find_weakest_link(node::DecisionTreeNode, path::Vector{Symbol}=Symbol[])
    if node.is_leaf
        return Inf, Symbol[]
    end

    # Compute gₜ for this node
    r_t = node.n_samples * node.impurity  # R(t)
    r_subtree = compute_subtree_impurity(node)  # R(Tₜ)
    n_leaves = count_leaves(node)  # |Tₜ|

    if n_leaves <= 1
        g_t = Inf
    else
        g_t = (r_t - r_subtree) / (n_leaves - 1)
    end

    # Recursively check children
    best_g = g_t
    best_path = copy(path)

    if !node.left.is_leaf
        left_g, left_path = find_weakest_link(node.left, vcat(path, :left))
        if left_g < best_g
            best_g = left_g
            best_path = left_path
        end
    end

    if !node.right.is_leaf
        right_g, right_path = find_weakest_link(node.right, vcat(path, :right))
        if right_g < best_g
            best_g = right_g
            best_path = right_path
        end
    end

    return best_g, best_path
end

"""
    compute_subtree_impurity(node::DecisionTreeNode)

Compute total impurity R(Tₜ) = ∑ₘ Nₘ Qₘ(T) for subtree.
"""
function compute_subtree_impurity(node::DecisionTreeNode)
    if node.is_leaf
        return node.n_samples * node.impurity
    end
    return compute_subtree_impurity(node.left) + compute_subtree_impurity(node.right)
end

"""
    count_leaves(node::DecisionTreeNode)

Count the number of terminal nodes (leaves) in a tree.
"""
function count_leaves(node::Union{DecisionTreeNode, Nothing})
    node === nothing && return 0
    node.is_leaf && return 1
    return count_leaves(node.left) + count_leaves(node.right)
end

"""
    prune_weakest_link(node::DecisionTreeNode, path::Vector{Symbol})

Prune the node at the specified path.
"""
function prune_weakest_link(node::DecisionTreeNode, path::Vector{Symbol})
    if isempty(path)
        # Collapse this node to a leaf
        return DecisionTreeNode(
            is_leaf=true,
            prediction=node.prediction,
            n_samples=node.n_samples,
            impurity=node.impurity,
            value=node.value,
            depth=node.depth
        )
    end

    # Recurse to find the node to prune
    new_node = deepcopy(node)
    direction = path[1]
    remaining_path = path[2:end]

    if direction == :left
        new_node.left = prune_weakest_link(node.left, remaining_path)
    else
        new_node.right = prune_weakest_link(node.right, remaining_path)
    end

    return new_node
end

# ==============================================================================
# Cross-Validation for Optimal α Selection (ESL Section 9.2.2)
# ==============================================================================

"""
    prune_cv!(tree::Union{RegressionTree, ClassificationTree},
             X::AbstractMatrix, y::AbstractVector;
             n_folds::Int=5, metric=nothing)

Select optimal pruning parameter α using K-fold cross-validation.

From ESL Section 9.2.2: We use cross-validation to estimate the
prediction error for each subtree in the pruning sequence, and
select the α that minimizes the CV error.

# Algorithm
1. For each fold k:
   a. Train tree on training data
   b. Compute pruning sequence {Tₐ}
   c. Evaluate each Tₐ on validation data
2. Average CV errors across folds for each α
3. Select α that minimizes CV error (or use 1-SE rule)

# Arguments
- `tree`: Fitted tree to prune
- `X`: Training features
- `y`: Training targets
- `n_folds`: Number of CV folds (default: 5)
- `metric`: Evaluation metric (default: MSE for regression, misclass for classification)

# Returns
- Optimal α value
"""
function prune_cv!(tree::Union{RegressionTree, ClassificationTree},
                  X::AbstractMatrix, y::AbstractVector;
                  n_folds::Int=5, metric=nothing)
    tree.fitted || throw(ErrorException("Model must be fitted first"))

    # Default metrics
    if metric === nothing
        metric = tree isa RegressionTree ? mse : misclassification_rate
    end

    n = size(X, 1)

    # Create folds
    fold_size = n ÷ n_folds
    indices = shuffle(1:n)

    # Get pruning sequence for full tree
    pruning_path = compute_pruning_path(tree)
    alphas = [α for (α, _) in pruning_path]

    # Store CV scores for each alpha
    cv_scores = Dict(α => Float64[] for α in alphas)

    # Cross-validation
    for k in 1:n_folds
        # Split data
        test_start = (k - 1) * fold_size + 1
        test_end = k == n_folds ? n : k * fold_size
        test_idx = indices[test_start:test_end]
        train_idx = indices[setdiff(1:n, test_start:test_end)]

        X_train, X_test = X[train_idx, :], X[test_idx, :]
        y_train, y_test = y[train_idx], y[test_idx]

        # Fit tree on training fold
        fold_tree = typeof(tree)(
            max_depth=tree.max_depth,
            min_samples_split=tree.min_samples_split,
            min_samples_leaf=tree.min_samples_leaf,
            min_impurity_decrease=tree.min_impurity_decrease,
            criterion=tree.criterion
        )
        fit!(fold_tree, X_train, y_train)

        # Get pruning path for this fold
        fold_pruning_path = compute_pruning_path(fold_tree)

        # Evaluate each α
        for (α, pruned_root) in fold_pruning_path
            # Temporarily set root to pruned version
            original_root = fold_tree.root
            fold_tree.root = pruned_root

            # Predict and evaluate
            ŷ = predict(fold_tree, X_test)
            score = metric(y_test, ŷ)
            push!(cv_scores[α], score)

            # Restore original root
            fold_tree.root = original_root
        end
    end

    # Find α with minimum average CV error
    avg_scores = [mean(cv_scores[α]) for α in alphas]
    std_scores = [std(cv_scores[α]) for α in alphas]

    best_idx = argmin(avg_scores)
    best_α = alphas[best_idx]
    best_score = avg_scores[best_idx]

    # 1-SE rule: Select largest α within 1 SE of minimum
    se_threshold = best_score + std_scores[best_idx]
    for i in length(alphas):-1:1
        if avg_scores[i] <= se_threshold
            best_α = alphas[i]
            break
        end
    end

    # Store pruning information
    tree.pruning_alphas = alphas

    # Prune the tree with optimal α
    prune!(tree, best_α)

    return best_α
end

"""
    misclassification_rate(y_true, y_pred)

Compute misclassification rate for classification.
"""
function misclassification_rate(y_true::AbstractVector, y_pred::AbstractVector)
    return mean(y_true .!= y_pred)
end

# ==============================================================================
# Feature Importance (ESL Section 10.13.1, extended to single trees)
# ==============================================================================

"""
    feature_importance(tree::Union{RegressionTree, ClassificationTree})

Get feature importance scores.

From ESL Section 10.13.1 (for boosting, but applicable to single trees):
Variable importance is measured by the sum of squared improvements in
impurity weighted by the number of samples:

    Î²ⱼ = ∑ₜ I(vₜ = j) · Δimpurity(t) · (Nₜ / N)

where:
- The sum is over all internal nodes t
- I(vₜ = j) indicates whether node t splits on variable j
- Δimpurity(t) is the decrease in impurity from the split
- Nₜ / N is the proportion of samples at node t

# Returns
- Vector of importance scores (normalized to sum to 1)
"""
function feature_importance(tree::Union{RegressionTree, ClassificationTree})
    tree.fitted || throw(ErrorException("Model must be fitted first"))
    return tree.feature_importances
end

# ==============================================================================
# Tree Visualization and Printing
# ==============================================================================

"""
    print_tree(tree::Union{RegressionTree, ClassificationTree};
              max_depth::Int=-1, feature_names::Vector{String}=String[])

Print a text representation of the tree.

# Arguments
- `tree`: The tree to print
- `max_depth`: Maximum depth to print (-1 for all)
- `feature_names`: Names of features (optional)
"""
function print_tree(tree::Union{RegressionTree, ClassificationTree};
                   max_depth::Int=-1, feature_names::Vector{String}=String[])
    tree.fitted || throw(ErrorException("Model must be fitted first"))

    if isempty(feature_names)
        feature_names = ["X$i" for i in 1:tree.n_features]
    end

    print_node(tree.root, feature_names, "", true, max_depth)
end

"""
    print_node(node::DecisionTreeNode, feature_names, prefix, is_tail, max_depth)

Recursively print a tree node.
"""
function print_node(node::Union{DecisionTreeNode, Nothing}, feature_names::Vector{String},
                   prefix::String, is_tail::Bool, max_depth::Int)
    node === nothing && return

    if max_depth >= 0 && node.depth >= max_depth
        return
    end

    # Print current node
    connector = is_tail ? "└── " : "├── "

    if node.is_leaf
        println(prefix, connector, "Leaf: predict $(node.prediction) ",
                "(n=$(node.n_samples), impurity=$(round(node.impurity, digits=4)))")
    else
        feature_name = feature_names[node.split_feature]
        println(prefix, connector, "$feature_name ≤ $(round(node.split_value, digits=4)) ",
                "(n=$(node.n_samples), impurity=$(round(node.impurity, digits=4)))")

        # Prepare prefix for children
        extension = is_tail ? "    " : "│   "
        new_prefix = prefix * extension

        # Print children
        print_node(node.left, feature_names, new_prefix, false, max_depth)
        print_node(node.right, feature_names, new_prefix, true, max_depth)
    end
end

"""
    tree_depth(tree::Union{RegressionTree, ClassificationTree})

Get the maximum depth of the tree.
"""
function tree_depth(tree::Union{RegressionTree, ClassificationTree})
    tree.fitted || throw(ErrorException("Model must be fitted first"))
    return node_depth(tree.root)
end

function node_depth(node::Union{DecisionTreeNode, Nothing})
    node === nothing && return 0
    node.is_leaf && return node.depth
    return max(node_depth(node.left), node_depth(node.right))
end

"""
    tree_size(tree::Union{RegressionTree, ClassificationTree})

Get the number of nodes (internal + leaves) in the tree.
"""
function tree_size(tree::Union{RegressionTree, ClassificationTree})
    tree.fitted || throw(ErrorException("Model must be fitted first"))
    return count_nodes(tree.root)
end

function count_nodes(node::Union{DecisionTreeNode, Nothing})
    node === nothing && return 0
    node.is_leaf && return 1
    return 1 + count_nodes(node.left) + count_nodes(node.right)
end

# ==============================================================================
# Interface Functions
# ==============================================================================

is_fitted(tree::Union{RegressionTree, ClassificationTree}) = tree.fitted
n_features(tree::Union{RegressionTree, ClassificationTree}) = tree.n_features
n_classes(tree::ClassificationTree) = tree.n_classes

function Base.show(io::IO, tree::RegressionTree)
    if tree.fitted
        n_leaves = count_leaves(tree.root)
        depth = tree_depth(tree)
        print(io, "RegressionTree(fitted, depth=$depth, leaves=$n_leaves)")
    else
        print(io, "RegressionTree(not fitted)")
    end
end

function Base.show(io::IO, tree::ClassificationTree)
    if tree.fitted
        n_leaves = count_leaves(tree.root)
        depth = tree_depth(tree)
        print(io, "ClassificationTree(fitted, depth=$depth, leaves=$n_leaves, ",
              "n_classes=$(tree.n_classes))")
    else
        print(io, "ClassificationTree(not fitted)")
    end
end

# ==============================================================================
# Exports
# ==============================================================================

export DecisionTreeNode
export SplitCriterion, RSS, GiniIndex, Entropy
export RegressionTree, ClassificationTree
export fit!, predict, predict_proba
export prune!, prune_cv!
export compute_pruning_path
export feature_importance
export print_tree, tree_depth, tree_size
export is_fitted, n_features, n_classes
