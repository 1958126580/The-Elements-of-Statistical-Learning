# Tree-Based Methods (ESL Chapter 9)

This directory contains implementations of tree-based methods from Chapter 9 of *The Elements of Statistical Learning*.

## Files

### `cart.jl` - Classification and Regression Trees

Complete implementation of CART algorithm with:
- Regression trees (RSS splitting)
- Classification trees (Gini/Entropy splitting)
- Cost-complexity pruning
- Cross-validation for tree selection
- Variable importance measures
- Tree visualization

**Status**: ✅ Complete

### Planned Implementations

- `gam.jl` - Generalized Additive Models (Section 9.1)
- `prim.jl` - Patient Rule Induction Method (Section 9.3)
- `mars.jl` - Multivariate Adaptive Regression Splines (Section 9.4)
- `hme.jl` - Hierarchical Mixtures of Experts (Section 9.5)

## Quick Start

### Regression Tree

```julia
using ElementsOfStatisticalLearning

# Load or create data
X, y = ...  # X: n×p matrix, y: n vector

# Create and fit model
tree = RegressionTree(
    max_depth=5,              # Maximum tree depth
    min_samples_split=10,     # Min samples to split node
    min_samples_leaf=5,       # Min samples in leaf
    min_impurity_decrease=0.0 # Min impurity decrease to split
)
fit!(tree, X, y)

# Predict
ŷ = predict(tree, X_test)

# Evaluate
mse = mean((y_test .- ŷ).^2)
```

### Classification Tree

```julia
# Create classifier with Gini index
tree = ClassificationTree(
    max_depth=10,
    criterion=GiniIndex()  # or Entropy()
)
fit!(tree, X, y)

# Predict classes
ŷ = predict(tree, X_test)

# Predict probabilities
probs = predict_proba(tree, X_test)

# Evaluate
accuracy = mean(y_test .== ŷ)
```

### Pruning with Cross-Validation

```julia
# Fit a large tree
tree = RegressionTree(
    max_depth=-1,           # No depth limit
    min_samples_split=2,
    min_samples_leaf=1
)
fit!(tree, X_train, y_train)

# Select optimal size via 10-fold CV
optimal_α = prune_cv!(tree, X_train, y_train, n_folds=10)

# Tree is now pruned to optimal size
ŷ = predict(tree, X_test)
```

### Manual Pruning

```julia
# Compute full pruning sequence
pruning_path = compute_pruning_path(tree)

# Examine different tree sizes
for (α, pruned_root) in pruning_path
    n_leaves = count_leaves(pruned_root)
    println("α = $α: $n_leaves leaves")
end

# Prune with specific α
prune!(tree, α=0.01)
```

### Variable Importance

```julia
# After fitting
importance = feature_importance(tree)

# Display
for (i, imp) in enumerate(importance)
    println("Feature $i: $(round(imp, digits=4))")
end
```

### Tree Visualization

```julia
# Print tree structure
print_tree(tree,
    max_depth=3,  # Limit display depth
    feature_names=["age", "income", "score", ...]
)
```

## API Reference

### Types

#### `RegressionTree`
```julia
RegressionTree(;
    max_depth::Int = -1,                    # -1 = unlimited
    min_samples_split::Int = 2,
    min_samples_leaf::Int = 1,
    min_impurity_decrease::Float64 = 0.0,
    criterion::SplitCriterion = RSS()
)
```

#### `ClassificationTree`
```julia
ClassificationTree(;
    max_depth::Int = -1,
    min_samples_split::Int = 2,
    min_samples_leaf::Int = 1,
    min_impurity_decrease::Float64 = 0.0,
    criterion::SplitCriterion = GiniIndex()  # or Entropy()
)
```

#### `SplitCriterion`
- `RSS()` - Residual Sum of Squares (regression)
- `GiniIndex()` - Gini index (classification)
- `Entropy()` - Cross-entropy/deviance (classification)

### Core Functions

#### `fit!(tree, X, y)`
Train the tree on data.
- **Arguments**:
  - `tree`: RegressionTree or ClassificationTree
  - `X`: n×p feature matrix
  - `y`: n-vector of targets (Float64 for regression, Int for classification)
- **Returns**: Fitted tree (same object)

#### `predict(tree, X)`
Make predictions.
- **Arguments**:
  - `tree`: Fitted tree
  - `X`: n×p feature matrix
- **Returns**:
  - Regression: n-vector of predicted values
  - Classification: n-vector of predicted class labels

#### `predict_proba(tree, X)`
Predict class probabilities (classification only).
- **Arguments**:
  - `tree`: Fitted ClassificationTree
  - `X`: n×p feature matrix
- **Returns**: n×K matrix of class probabilities

### Pruning Functions

#### `prune!(tree, α)`
Prune tree using cost-complexity parameter α.
- **Arguments**:
  - `tree`: Fitted tree
  - `α`: Complexity parameter (α ≥ 0)
- **Returns**: Pruned tree (modifies in place)
- **ESL Reference**: Equation 9.19

#### `compute_pruning_path(tree)`
Compute sequence of pruned trees.
- **Arguments**:
  - `tree`: Fitted tree
- **Returns**: Vector of (α, pruned_root) pairs
- **ESL Reference**: Algorithm 9.2 (Weakest Link Pruning)

#### `prune_cv!(tree, X, y; n_folds=5, metric=nothing)`
Select optimal α using cross-validation.
- **Arguments**:
  - `tree`: Fitted tree
  - `X`, `y`: Training data
  - `n_folds`: Number of CV folds
  - `metric`: Evaluation function (default: mse for regression, misclassification for classification)
- **Returns**: Optimal α value (tree is pruned in place)
- **ESL Reference**: Section 9.2.2

### Utility Functions

#### `feature_importance(tree)`
Get variable importance scores.
- **Returns**: p-vector of importance scores (sum to 1)
- **ESL Reference**: Section 10.13.1

#### `print_tree(tree; max_depth=-1, feature_names=String[])`
Print text representation of tree.

#### `tree_depth(tree)`
Get maximum depth of tree.

#### `tree_size(tree)`
Get total number of nodes.

#### `count_leaves(root::DecisionTreeNode)`
Count terminal nodes.

### Type Checking

#### `is_fitted(tree)`
Check if tree is fitted.

#### `n_features(tree)`
Get number of features.

#### `n_classes(tree::ClassificationTree)`
Get number of classes.

## Examples

See `/examples/cart_example.jl` for comprehensive examples including:
1. Basic regression and classification
2. Overfitting analysis
3. Cost-complexity pruning
4. Cross-validation
5. Model comparison

## Testing

Run tests with:
```julia
include("test/test_cart.jl")
```

Tests cover:
- Node construction
- Splitting criteria (RSS, Gini, Entropy)
- Tree growing
- Predictions
- Pruning
- Edge cases
- Error handling

## Performance Tips

1. **Presort features**: For large datasets, consider implementing feature presorting
2. **Limit depth**: Use `max_depth` to control tree size
3. **Early stopping**: Set `min_impurity_decrease` to avoid tiny splits
4. **CV folds**: Use 5-10 folds for pruning CV (more folds = slower but more stable)

## Comparison with scikit-learn

| Feature | This Implementation | scikit-learn |
|---------|-------------------|--------------|
| Regression | ✅ RSS | ✅ MSE (same) |
| Classification | ✅ Gini, Entropy | ✅ Same |
| Pruning | ✅ Cost-complexity (ESL) | ✅ (ccp_alpha) |
| Cross-validation | ✅ Integrated | ⚠️ Separate GridSearchCV |
| Feature importance | ✅ ESL method | ✅ Similar |
| Categorical features | ❌ Not yet | ✅ Supported |
| Missing values | ❌ Not yet | ✅ Supported |
| Sample weights | ❌ Not yet | ✅ Supported |

## ESL Chapter 9 Connections

### Section 9.2: Tree-Based Methods

**Key Concepts Implemented**:
- Recursive binary partitioning (Section 9.2.1)
- Regression trees with RSS criterion (Equation 9.13)
- Classification trees with Gini/Entropy (Equations 9.16-9.17)
- Cost-complexity pruning (Section 9.2.2, Equation 9.19)
- Weakest link pruning algorithm (Algorithm 9.2)
- Cross-validation for tree selection

**Advantages of Trees (ESL p. 306)**:
- Easy to interpret
- Natural handling of mixed features
- Invariant to monotone transformations
- Can capture nonlinear relationships

**Disadvantages (ESL p. 310)**:
- High variance (unstable)
- Lack of smoothness
- Poor additive structure
- Difficulty with linear relationships

### Extensions in Later Chapters

The tree implementation serves as foundation for:
- **Chapter 8**: Bagging (Bootstrap Aggregating)
- **Chapter 10**: Boosting and Gradient Boosting
- **Chapter 15**: Random Forests
- **Chapter 16**: Ensemble Learning

## Common Issues

### Overfitting
**Symptom**: Perfect training accuracy, poor test accuracy
**Solution**:
- Reduce `max_depth`
- Increase `min_samples_split` and `min_samples_leaf`
- Use cross-validation pruning

### Underfitting
**Symptom**: Poor training and test accuracy
**Solution**:
- Increase `max_depth` or set to -1
- Decrease `min_samples_split` and `min_samples_leaf`
- Check if problem is suitable for trees

### Slow Training
**Symptom**: `fit!` takes too long
**Solution**:
- Limit `max_depth`
- Increase `min_samples_split`
- Reduce dataset size or use sampling

### Imbalanced Classes
**Symptom**: Always predicts majority class
**Solution**:
- Use `StratifiedKFold` for CV
- Consider ensemble methods (Chapter 10)
- Balance classes in training data

## References

1. Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.). Chapter 9.
2. Breiman, L., Friedman, J., Stone, C. J., & Olshen, R. A. (1984). *Classification and Regression Trees*. CRC press.

## License

Part of ElementsOfStatisticalLearning.jl package.
