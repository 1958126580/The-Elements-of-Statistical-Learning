# CART Implementation - ESL Chapter 9

This document provides detailed documentation for the Classification and Regression Trees (CART) implementation based on **The Elements of Statistical Learning (ESL), Chapter 9: Additive Models, Trees, and Related Methods**.

## Table of Contents

1. [Overview](#overview)
2. [Theoretical Background](#theoretical-background)
3. [Implementation Details](#implementation-details)
4. [Usage Examples](#usage-examples)
5. [Algorithm References](#algorithm-references)
6. [Performance Considerations](#performance-considerations)

## Overview

CART is a nonparametric method for regression and classification that recursively partitions the feature space into rectangular regions and fits a simple model (constant) in each region.

### Key Features

- **Regression Trees**: Use RSS (Residual Sum of Squares) for splitting
- **Classification Trees**: Support both Gini index and Cross-entropy (deviance)
- **Cost-Complexity Pruning**: Weakest link pruning with α parameter
- **Cross-Validation**: Automatic selection of optimal tree size
- **Feature Importance**: Variable importance measures
- **Tree Visualization**: Text-based tree printing

## Theoretical Background

### Tree Construction (ESL Section 9.2.1)

#### Regression Trees

For regression, we partition the feature space into M regions R₁, R₂, ..., Rₘ and model the response as a constant cₘ in each region:

```
f(x) = ∑ₘ cₘ I(x ∈ Rₘ)
```

**ESL Equation 9.13**: Given a partition, the optimal constant in each region is the average:

```
ĉₘ = avg(yᵢ | xᵢ ∈ Rₘ)
```

**Finding the Best Split**: At each node, we seek the splitting variable j and split point s that solve:

```
min[min(∑(xᵢ∈R₁(j,s)) (yᵢ - c₁)²) + min(∑(xᵢ∈R₂(j,s)) (yᵢ - c₂)²)]
j,s   c₁                            c₂
```

where:
- R₁(j,s) = {X | Xⱼ ≤ s}
- R₂(j,s) = {X | Xⱼ > s}

The inner minimization is solved by the region averages.

#### Classification Trees

**ESL Section 9.2.4**: For K-class classification, let p̂ₘₖ represent the proportion of class k observations in node m:

```
p̂ₘₖ = (1/Nₘ) ∑(xᵢ∈Rₘ) I(yᵢ = k)
```

We classify observations in node m to class k(m) = argmax_k p̂ₘₖ.

**Splitting Criteria**:

1. **Gini Index** (ESL Equation 9.16):
   ```
   ∑ₖ p̂ₘₖ(1 - p̂ₘₖ)
   ```
   Measures node impurity; small value indicates node is pure.

2. **Cross-Entropy/Deviance** (ESL Equation 9.17):
   ```
   -∑ₖ p̂ₘₖ log p̂ₘₖ
   ```
   Alternative measure of node impurity.

3. **Misclassification Error**:
   ```
   1 - max_k p̂ₘₖ
   ```
   Less sensitive for tree growing but useful for pruning.

### Cost-Complexity Pruning (ESL Section 9.2.2)

**The Problem**: Large trees overfit; small trees underfit. How to find the right size?

**ESL Equation 9.19**: Define the cost-complexity criterion:

```
Cₐ(T) = ∑ₘ Nₘ Qₘ(T) + α|T|
```

where:
- Nₘ = number of observations in terminal node m
- Qₘ(T) = node impurity measure
- |T| = number of terminal nodes (tree size)
- α ≥ 0 = complexity parameter

**Key Result**: For each α, there exists a unique smallest subtree Tₐ ⊂ T₀ that minimizes Cₐ(T).

**ESL Algorithm 9.2: Weakest Link Pruning**

1. Start with full tree T₀
2. For each internal node t, compute:
   ```
   gₜ = [R(t) - R(Tₜ)] / (|Tₜ| - 1)
   ```
   where Tₜ is the subtree rooted at t, R(T) = ∑ₘ Nₘ Qₘ(T)
3. Find the node with smallest gₜ (weakest link)
4. Collapse that node to create T₁
5. Repeat until only root remains

This produces a sequence: T₀ ⊃ T₁ ⊃ ... ⊃ {root}

### Cross-Validation for Tree Selection

**ESL Section 9.2.2**: Use K-fold cross-validation to select optimal α:

1. Split data into K folds
2. For each fold k:
   - Train tree on other K-1 folds
   - Compute pruning sequence
   - Evaluate each tree size on fold k
3. Average CV error for each α
4. Select α minimizing CV error (or use 1-SE rule)

**1-SE Rule**: Choose the largest α (smallest tree) whose CV error is within 1 standard error of the minimum.

### Variable Importance (ESL Section 10.13.1)

Though discussed for boosting, the concept applies to single trees:

```
Î²ⱼ = ∑ₜ I(vₜ = j) · Δimpurity(t) · (Nₜ / N)
```

where:
- Sum is over all internal nodes t
- I(vₜ = j) indicates split on variable j
- Δimpurity(t) = impurity decrease from split
- Nₜ / N = proportion of samples at node

## Implementation Details

### Core Data Structures

#### DecisionTreeNode

```julia
mutable struct DecisionTreeNode
    is_leaf::Bool                    # Terminal node?
    prediction::Float64              # Predicted value
    split_feature::Int              # Index of split variable
    split_value::Float64            # Split threshold
    left::Union{DecisionTreeNode, Nothing}   # Left child (≤)
    right::Union{DecisionTreeNode, Nothing}  # Right child (>)
    n_samples::Int                  # Samples in node
    impurity::Float64               # Node impurity
    value::Vector{Float64}          # Class distribution
    depth::Int                      # Depth in tree
end
```

#### RegressionTree

```julia
mutable struct RegressionTree <: RegressionModel{Float64}
    root::Union{DecisionTreeNode, Nothing}
    max_depth::Int                  # Maximum depth (-1 = unlimited)
    min_samples_split::Int          # Minimum samples to split
    min_samples_leaf::Int           # Minimum samples in leaf
    min_impurity_decrease::Float64  # Minimum impurity decrease
    criterion::SplitCriterion       # RSS()
    fitted::Bool
    n_features::Int
    n_samples::Int
    feature_importances::Vector{Float64}
    pruning_alphas::Vector{Float64}
    pruned_trees::Vector{DecisionTreeNode}
end
```

#### ClassificationTree

Similar to RegressionTree, with additional fields:
- `classes::Vector{Int}`: Unique class labels
- `n_classes::Int`: Number of classes
- `criterion`: GiniIndex() or Entropy()

### Key Algorithms

#### 1. Tree Growing (`grow_tree`)

**Pseudocode**:
```
function grow_tree(X, y, indices, criterion, depth, ...):
    # Base cases (stopping criteria)
    if depth >= max_depth or n < min_samples_split or ...:
        return create_leaf(y[indices])

    # Find best split
    best_feature, best_value, best_decrease = find_best_split(...)

    if no valid split or best_decrease < threshold:
        return create_leaf(y[indices])

    # Split data
    left_indices = indices where X[i, best_feature] <= best_value
    right_indices = remaining indices

    # Recursively build children
    left_child = grow_tree(X, y, left_indices, ...)
    right_child = grow_tree(X, y, right_indices, ...)

    return create_node(best_feature, best_value, left_child, right_child)
```

**Complexity**: O(n² p log n) in worst case
- For each of ~n nodes
- Try all p features
- For each feature, try ~n split points
- Each split evaluation is O(n)

#### 2. Finding Best Split (`find_best_split`)

**For Regression**:
```
function find_best_split(X, y, indices, RSS, min_samples_leaf):
    parent_impurity = RSS(y[indices])
    best_decrease = -∞

    for feature j in 1:p:
        for split_value s:
            # Split data
            left = indices where X[i,j] <= s
            right = indices where X[i,j] > s

            if |left| < min_samples_leaf or |right| < min_samples_leaf:
                continue

            # Compute weighted impurity
            n_left, n_right = |left|, |right|
            impurity_left = RSS(y[left])
            impurity_right = RSS(y[right])

            child_impurity = (n_left·impurity_left + n_right·impurity_right) / n
            decrease = parent_impurity - child_impurity

            if decrease > best_decrease:
                best_decrease = decrease
                best_feature = j
                best_split = s

    return best_feature, best_split, best_decrease
```

**Optimization**: Only try split points between consecutive unique values.

#### 3. Cost-Complexity Pruning (`prune_node`)

**For each node**, compare:
1. **Subtree cost**: Cₐ(Tₜ) = R(Tₜ) + α|Tₜ|
2. **Leaf cost**: Cₐ(t) = R(t) + α

If leaf cost ≤ subtree cost, prune (collapse to leaf).

```julia
function prune_node(node, α, criterion):
    if node.is_leaf:
        return node

    # Recursively prune children
    node.left = prune_node(node.left, α, criterion)
    node.right = prune_node(node.right, α, criterion)

    # Compare costs
    subtree_cost = compute_subtree_cost(node, α)
    leaf_cost = node.n_samples * node.impurity + α

    if leaf_cost <= subtree_cost:
        return collapse_to_leaf(node)

    return node
```

#### 4. Pruning Sequence (`compute_pruning_path`)

Implements weakest link pruning (ESL Algorithm 9.2):

```julia
function compute_pruning_path(tree):
    sequence = [(0.0, copy(tree.root))]
    current = copy(tree.root)

    while !current.is_leaf:
        # Find weakest link: minimum gₜ
        α, path = find_weakest_link(current)

        # Prune it
        current = prune_at_path(current, path)

        # Add to sequence
        push!(sequence, (α, copy(current)))

    return sequence
```

## Usage Examples

### Basic Regression Tree

```julia
using ElementsOfStatisticalLearning

# Prepare data
X_train, y_train = ...
X_test, y_test = ...

# Fit regression tree
tree = RegressionTree(
    max_depth=5,
    min_samples_split=10,
    min_samples_leaf=5
)
fit!(tree, X_train, y_train)

# Predict
ŷ = predict(tree, X_test)

# Evaluate
test_mse = mean((y_test .- ŷ).^2)
println("Test MSE: $test_mse")

# Print tree
print_tree(tree, max_depth=3)

# Feature importance
importance = feature_importance(tree)
```

### Classification with Cross-Validation

```julia
# Fit classification tree
tree = ClassificationTree(
    max_depth=-1,  # No limit
    min_samples_split=2,
    criterion=GiniIndex()
)
fit!(tree, X_train, y_train)

# Prune using cross-validation
optimal_α = prune_cv!(tree, X_train, y_train, n_folds=10)

# Predict classes and probabilities
ŷ = predict(tree, X_test)
probs = predict_proba(tree, X_test)

# Evaluate
accuracy = mean(y_test .== ŷ)
```

### Manual Pruning

```julia
# Fit large tree
tree = RegressionTree(max_depth=-1, min_samples_split=2)
fit!(tree, X_train, y_train)

# Compute pruning sequence
pruning_path = compute_pruning_path(tree)

# Examine different tree sizes
for (α, pruned_root) in pruning_path
    n_leaves = count_leaves(pruned_root)
    println("α = $α, leaves = $n_leaves")
end

# Prune with specific α
prune!(tree, α=0.01)
```

## Algorithm References

### ESL Chapter 9 Key Sections

- **Section 9.2**: Tree-Based Methods
  - 9.2.1: Regression Trees (Algorithm for growing)
  - 9.2.2: Cost-Complexity Pruning (Algorithm 9.2)
  - 9.2.3: Stopping Rules
  - 9.2.4: Classification Trees
  - 9.2.5: Other Issues (Missing values, categorical predictors)

### Key Equations

| Equation | Description | Implementation |
|----------|-------------|----------------|
| 9.13 | Optimal constant in region: ĉₘ = avg(yᵢ ∈ Rₘ) | `mean(y_node)` |
| 9.15 | Impurity decrease | `parent_impurity - child_impurity` |
| 9.16 | Gini index: ∑ₖ p̂ₘₖ(1-p̂ₘₖ) | `compute_impurity(GiniIndex(), y)` |
| 9.17 | Cross-entropy: -∑ₖ p̂ₘₖ log p̂ₘₖ | `compute_impurity(Entropy(), y)` |
| 9.19 | Cost-complexity: Cₐ(T) = ∑ₘ Nₘ Qₘ(T) + α\|T\| | `compute_subtree_cost(node, α)` |

### Algorithms

| Algorithm | ESL Reference | Function |
|-----------|---------------|----------|
| Tree Growing | Section 9.2.1 | `grow_tree` |
| Best Split | Section 9.2.1 | `find_best_split` |
| Weakest Link Pruning | Algorithm 9.2 | `compute_pruning_path` |
| CV for Tree Size | Section 9.2.2 | `prune_cv!` |

## Performance Considerations

### Computational Complexity

1. **Tree Growing**: O(n² p log n)
   - Can be reduced to O(np log n) with sorted features

2. **Prediction**: O(log n) average, O(n) worst case
   - Depends on tree balance

3. **Pruning Sequence**: O(n² |T₀|)
   - |T₀| is size of initial tree

### Memory Usage

- Tree storage: O(|T|) where |T| is number of nodes
- Feature importance: O(p)
- Pruning sequence: O(|T|²) in worst case

### Optimization Opportunities

1. **Presort Features**: Sort features once, update pointers during splitting
2. **Parallel Splits**: Evaluate features in parallel
3. **Approximate Splits**: For large datasets, consider only quantile-based splits
4. **Early Stopping**: Stop when impurity decrease < threshold

## Comparison with Other Implementations

### scikit-learn (Python)

Our implementation closely follows scikit-learn's `DecisionTreeRegressor` and `DecisionTreeClassifier`:
- Similar API: `fit!`, `predict`, `predict_proba`
- Same splitting criteria: RSS, Gini, Entropy
- Compatible hyperparameters: `max_depth`, `min_samples_split`, etc.

### Differences

1. **Pruning**: We implement ESL's weakest link pruning exactly
2. **Cross-validation**: Integrated CV for α selection
3. **Feature importance**: ESL-based importance calculation
4. **Categorical variables**: Not yet implemented (future work)

## Limitations and Extensions

### Current Limitations

1. **Categorical variables**: Only continuous features supported
2. **Missing values**: No built-in handling
3. **Sample weights**: Not implemented
4. **Monotonicity constraints**: Not supported

### Future Extensions

From ESL Chapter 9:

1. **Multivariate Adaptive Regression Splines (MARS)**: Section 9.4
2. **Patient Rule Induction Method (PRIM)**: Section 9.3
3. **Hierarchical Mixtures of Experts (HME)**: Section 9.5
4. **Ensemble Methods**: Chapters 8, 10, 15 (Bagging, Boosting, Random Forests)

## References

1. Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.). Springer. Chapter 9.
2. Breiman, L., Friedman, J., Stone, C. J., & Olshen, R. A. (1984). *Classification and Regression Trees*. CRC press.
3. Quinlan, J. R. (1993). *C4.5: Programs for Machine Learning*. Morgan Kaufmann.

## Appendix: ESL Notation

| Symbol | Meaning |
|--------|---------|
| N | Number of observations |
| p | Number of input features |
| K | Number of classes (classification) |
| Rₘ | m-th region in partition |
| cₘ | Constant fit in region m |
| Qₘ(T) | Impurity measure for node m |
| \|T\| | Number of terminal nodes in tree T |
| α | Cost-complexity parameter |
| Tₐ | Optimal subtree for parameter α |
| p̂ₘₖ | Proportion of class k in node m |
| gₜ | Weakest link criterion for node t |
