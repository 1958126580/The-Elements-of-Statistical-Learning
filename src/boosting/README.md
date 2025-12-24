# Gradient Boosting Implementation

## Overview

This directory contains a comprehensive implementation of Gradient Boosting following Chapter 10 of "The Elements of Statistical Learning" by Hastie, Tibshirani, and Friedman.

## Files

### `gradient_boosting.jl`

Main implementation file containing:

1. **Loss Functions**
   - `GBSquaredLoss` - L2 loss for regression
   - `GBAbsoluteLoss` - L1 loss for robust regression
   - `GBHuberLoss` - Robust loss combining squared and absolute
   - `GBDevianceLoss` - Binomial deviance for classification
   - `GBExponentialLoss` - Exponential loss (AdaBoost-style)

2. **Tree Implementation**
   - `GBRegressionTree` - CART-style regression tree
   - `GBTreeNode` - Tree node structure
   - Greedy splitting algorithm with configurable depth and pruning

3. **Main Models**
   - `GradientBoostingRegressor` - Gradient boosting for regression
   - `GradientBoostingClassifier` - Gradient boosting for binary classification

4. **Features**
   - Algorithm 10.3: Gradient descent in function space
   - Shrinkage (learning rate) for regularization
   - Stochastic gradient boosting (subsampling)
   - Early stopping with validation monitoring
   - Feature importance computation
   - Partial dependence analysis (1D and 2D)
   - Staged predictions for learning curves

## Quick Start

### Regression

```julia
using ElementsOfStatisticalLearning

# Create and fit model
model = GradientBoostingRegressor(
    loss=GBSquaredLoss(),
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    subsample=0.8
)

fit!(model, X_train, y_train)
predictions = predict(model, X_test)
```

### Classification

```julia
model = GradientBoostingClassifier(
    loss=GBDevianceLoss(),
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3
)

fit!(model, X_train, y_train)
class_predictions = predict(model, X_test)
probabilities = predict_proba(model, X_test)
```

## Key Parameters

- `loss`: Loss function to optimize
- `n_estimators`: Number of boosting iterations (trees)
- `learning_rate`: Shrinkage parameter (0 < ν ≤ 1)
- `max_depth`: Maximum depth of each tree
- `subsample`: Fraction of samples for stochastic boosting
- `validation_fraction`: Fraction held out for early stopping
- `n_iter_no_change`: Patience for early stopping

## Algorithm Details

### ESL Algorithm 10.3: Gradient Boosting

1. Initialize f₀(x) = argmin_γ ∑ L(yᵢ, γ)

2. For m = 1 to M:
   - Compute pseudo-residuals: rᵢₘ = -∂L(yᵢ, f(xᵢ))/∂f|_{f=fₘ₋₁}
   - Fit regression tree hₘ to {(xᵢ, rᵢₘ)}
   - Update: fₘ(x) = fₘ₋₁(x) + ν·ρₘhₘ(x)

3. Output f̂(x) = fₘ(x)

### Regularization Techniques

**Shrinkage (Section 10.12.1)**
- Multiply each tree contribution by learning rate ν
- Smaller ν requires more trees but improves generalization
- Typical values: 0.01 - 0.1

**Stochastic Gradient Boosting (Section 10.12.2)**
- Subsample training data at each iteration
- Adds randomness and reduces overfitting
- Typical subsample: 0.5 - 0.8

**Early Stopping**
- Monitor validation loss during training
- Stop when no improvement for n_iter_no_change iterations
- Prevents overfitting without extensive tuning

## Model Interpretation

### Feature Importance

```julia
importances = feature_importance(model)
# Returns [(feature_idx, importance), ...] sorted by importance
```

Measures relative contribution of each feature based on split improvements across all trees.

### Partial Dependence

```julia
# 1D partial dependence
grid, pd_values = partial_dependence(model, X, feature_idx)

# 2D partial dependence
grid1, grid2, pd_surface = partial_dependence_2d(model, X, idx1, idx2)
```

Shows marginal effect of features after averaging out other variables (ESL Section 10.13.2).

## Advanced Usage

### Learning Curves

```julia
# Get predictions at each boosting stage
staged_preds = staged_predict(model, X_test)

# Compute test error at each stage
test_errors = [compute_error(y_test, staged_preds[:, i]) for i in 1:size(staged_preds, 2)]
```

### Optimal Number of Trees

```julia
# Find iteration with best validation performance
opt_n = optimal_n_estimators(model)
```

### Custom Loss Functions

Implement the `AbstractGradientBoostingLoss` interface:

```julia
struct MyCustomLoss <: AbstractGradientBoostingLoss end

loss(::MyCustomLoss, y::Real, f::Real) = # return loss value
negative_gradient(::MyCustomLoss, y::Real, f::Real) = # return -∂L/∂f
initial_value(::MyCustomLoss, y::AbstractVector) = # return initial prediction
```

## Performance Tips

1. **Start with default parameters** then tune:
   - n_estimators=100, learning_rate=0.1, max_depth=3

2. **For best accuracy**:
   - Use smaller learning rate (0.01-0.05) with more trees (500-1000)
   - Enable early stopping to find optimal number automatically

3. **For faster training**:
   - Use subsample < 1.0 (stochastic gradient boosting)
   - Limit max_depth to 3-5
   - Use larger learning_rate with fewer trees

4. **For interpretability**:
   - Use shallow trees (max_depth=2-3)
   - Examine feature_importance and partial_dependence

5. **For robustness**:
   - Use GBHuberLoss instead of GBSquaredLoss
   - Set subsample=0.5-0.8

## References

### Primary References

1. **ESL Section 10.10**: Numerical Optimization via Gradient Boosting
   - Core algorithm and theory

2. **ESL Section 10.11**: Right-Sized Trees for Boosting
   - Tree depth selection

3. **ESL Section 10.12**: Regularization
   - Shrinkage and stochastic gradient boosting

4. **ESL Section 10.13**: Interpretation
   - Feature importance and partial dependence

### Additional Reading

- Friedman, J. H. (2001). "Greedy Function Approximation: A Gradient Boosting Machine."
  Annals of Statistics, 29(5), 1189-1232.

- Friedman, J. H. (2002). "Stochastic Gradient Boosting."
  Computational Statistics & Data Analysis, 38(4), 367-378.

## Testing

Run tests with:

```julia
include("test/test_gradient_boosting.jl")
```

Tests cover:
- All loss functions
- Regression tree building
- GradientBoostingRegressor functionality
- GradientBoostingClassifier functionality
- Feature importance and partial dependence
- Early stopping
- Edge cases and hyperparameter validation

## Examples

See `examples/gradient_boosting_example.jl` for:
- Basic regression and classification
- Robust regression with Huber loss
- Partial dependence plots
- Learning curves
- Hyperparameter tuning

## Implementation Notes

### Design Decisions

1. **Tree Implementation**: Custom lightweight regression tree optimized for boosting
   - Small trees (depth 2-8) are typical in boosting
   - Full-featured tree library not needed

2. **Loss Functions**: Separate type hierarchy for flexibility
   - Easy to add custom losses
   - Type-stable dispatch for performance

3. **Early Stopping**: Built into main training loop
   - More efficient than separate validation
   - Automatic optimal tree selection

4. **Feature Importance**: Computed during training
   - No need for separate pass
   - Based on split improvements

### Numerical Stability

- Probability clipping to avoid log(0)
- Careful handling of exponentials in deviance loss
- Robust initial value estimation

### Memory Efficiency

- Trees store only split information
- Predictions computed on-the-fly
- No storage of intermediate predictions (except for staged_predict)

## Future Enhancements

Potential improvements not yet implemented:

1. **Multiclass Classification** (ESL Algorithm 10.4)
   - K separate boosting models with softmax

2. **Newton Boosting** (ESL Section 10.10.1)
   - Second-order approximation for faster convergence

3. **Terminal Node Updates**
   - Optimize leaf values for non-squared losses

4. **Parallel Training**
   - Parallelize tree building across features

5. **Categorical Feature Support**
   - Direct handling of categorical variables

6. **Missing Value Handling**
   - Default directions in tree splits

7. **Interaction Constraints**
   - Restrict feature interactions in trees

## Contributing

When extending this implementation:

1. Follow the existing code style
2. Add comprehensive tests
3. Update documentation
4. Reference relevant ESL sections
5. Ensure backward compatibility

## License

Part of the ElementsOfStatisticalLearning.jl package.
