# Gradient Boosting Implementation Guide

## Overview

This document describes the comprehensive Julia implementation of Gradient Boosting following Chapter 10 of "The Elements of Statistical Learning" (ESL).

## Theoretical Foundation

### Gradient Descent in Function Space

From ESL Section 10.10: Gradient boosting performs steepest-descent optimization in function space rather than parameter space. The algorithm minimizes a loss function by iteratively adding functions to an additive model.

**Algorithm 10.3: Gradient Boosting for Regression**

Given training data (xᵢ, yᵢ) for i = 1,...,n and a differentiable loss function L(y, f(x)):

1. Initialize with a constant:
   ```
   f₀(x) = argmin_γ ∑ᵢ L(yᵢ, γ)
   ```

2. For m = 1 to M:

   a. Compute pseudo-residuals (negative gradients):
      ```
      rᵢₘ = -[∂L(yᵢ, f(xᵢ))/∂f(xᵢ)]_{f=fₘ₋₁}    for i = 1,...,n
      ```

   b. Fit a weak learner hₘ(x) to the pseudo-residuals:
      ```
      hₘ = argmin_h ∑ᵢ (rᵢₘ - h(xᵢ))²
      ```

   c. Compute optimal step size:
      ```
      ρₘ = argmin_ρ ∑ᵢ L(yᵢ, fₘ₋₁(xᵢ) + ρhₘ(xᵢ))
      ```

   d. Update the model:
      ```
      fₘ(x) = fₘ₋₁(x) + ν·ρₘhₘ(x)
      ```
      where ν ∈ (0,1] is the learning rate (shrinkage)

3. Output: f̂(x) = fₘ(x)

## Implementation Components

### 1. Loss Functions

#### Regression Losses

**Squared Loss** (`GBSquaredLoss`)
- Formula: L(y, f) = (y - f)²/2
- Negative gradient: y - f (residuals)
- Use case: Standard L2 regression
- Initial value: mean(y)

**Absolute Loss** (`GBAbsoluteLoss`)
- Formula: L(y, f) = |y - f|
- Negative gradient: sign(y - f)
- Use case: Robust regression (median)
- Initial value: median(y)

**Huber Loss** (`GBHuberLoss`)
- Formula:
  ```
  L(r) = r²/2           if |r| ≤ δ
       = δ(|r| - δ/2)   if |r| > δ
  ```
- Negative gradient:
  ```
  r            if |r| ≤ δ
  δ·sign(r)    if |r| > δ
  ```
- Use case: Robust regression balancing efficiency and robustness
- Parameter: δ (transition threshold)
- Initial value: mean(y)

#### Classification Losses

**Deviance Loss** (`GBDevianceLoss`)
- Formula: L(y, f) = log(1 + exp(-2yf)) where y ∈ {-1, 1}
- Negative gradient: 2y/(1 + exp(2yf))
- Use case: Binomial log-likelihood (logistic regression)
- Probability: p(x) = 1/(1 + exp(-2f(x)))
- Initial value: 0.5·log(p/(1-p)) where p = proportion of positive class

**Exponential Loss** (`GBExponentialLoss`)
- Formula: L(y, f) = exp(-yf)
- Negative gradient: y·exp(-yf)
- Use case: Equivalent to AdaBoost
- Initial value: 0
- Note: More sensitive to outliers than deviance

### 2. Weak Learners: Regression Trees

The implementation uses CART-style regression trees as weak learners:

```julia
GBRegressionTree(
    max_depth=3,              # Maximum tree depth
    min_samples_split=2,      # Min samples to split node
    min_samples_leaf=1,       # Min samples in leaf
    min_impurity_decrease=0.0 # Min improvement for split
)
```

**Why trees?**
- Handle mixed variable types naturally
- Capture interactions automatically
- Robust to outliers and monotone transformations
- Fast to fit and predict

**Typical settings:**
- Small trees (depth 2-8) work best
- ESL Section 10.9: "Trees used in boosting are typically quite small"
- Depth controls interaction order (depth d allows up to d-way interactions)

### 3. Regularization Techniques

#### Shrinkage (Learning Rate)

From ESL Section 10.12.1: Multiply each tree's contribution by ν ∈ (0,1]:

```julia
fₘ(x) = fₘ₋₁(x) + ν·ρₘhₘ(x)
```

- Smaller ν requires more trees M but improves generalization
- Typical values: 0.01 to 0.1
- Trade-off between learning rate and number of iterations

#### Stochastic Gradient Boosting

From ESL Section 10.12.2: Subsample training data at each iteration:

```julia
subsample=0.5  # Use 50% of data per iteration
```

- Reduces variance and computation time
- Typical values: 0.5 to 0.8
- Introduces randomness similar to bagging
- Often improves accuracy beyond pure gradient boosting

#### Early Stopping

Monitor validation loss and stop when no improvement:

```julia
validation_fraction=0.1    # Use 10% for validation
n_iter_no_change=10       # Stop after 10 iterations without improvement
tol=1e-4                  # Minimum improvement threshold
```

### 4. Model Interpretation

#### Feature Importance

From ESL Section 10.13.1: Measures relative influence of features.

```julia
importances = feature_importance(model)
# Returns sorted list of (feature_index, importance) pairs
```

Computation:
- Sum the improvements in split criterion over all trees
- Normalize to sum to 1
- Higher values indicate more important features

Interpretation:
- Identifies which variables are most predictive
- Useful for feature selection
- Accounts for all trees in ensemble

#### Partial Dependence

From ESL Section 10.13.2: Shows marginal effect of features.

**1D Partial Dependence:**

```julia
grid, pd_values = partial_dependence(model, X, feature_idx, grid_resolution=100)
```

Formula:
```
f̄ⱼ(xⱼ) = (1/n) ∑ᵢ f(xⱼ, xᵢ,₋ⱼ)
```

Averages predictions over all samples with feature j fixed at xⱼ.

**2D Partial Dependence:**

```julia
grid1, grid2, pd_surface = partial_dependence_2d(model, X, idx1, idx2, grid_resolution=50)
```

Shows joint effect of two features, revealing interactions.

**Interpretation:**
- Visualizes marginal effect after averaging out other variables
- Reveals non-linear relationships
- Shows feature interactions (in 2D version)
- Limited to low-order interactions (curse of dimensionality)

## Usage Examples

### Basic Regression

```julia
using ElementsOfStatisticalLearning

# Create model
model = GradientBoostingRegressor(
    loss=GBSquaredLoss(),
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    subsample=0.8
)

# Fit model
fit!(model, X_train, y_train)

# Predict
y_pred = predict(model, X_test)

# Feature importance
importances = feature_importance(model)
```

### Robust Regression with Huber Loss

```julia
model = GradientBoostingRegressor(
    loss=GBHuberLoss(1.0),  # δ = 1.0
    n_estimators=150,
    learning_rate=0.05,
    max_depth=4
)

fit!(model, X_train, y_train)
```

### Binary Classification

```julia
model = GradientBoostingClassifier(
    loss=GBDevianceLoss(),
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    validation_fraction=0.2,
    n_iter_no_change=15,
    verbose=true
)

fit!(model, X_train, y_train)

# Predict classes
y_pred = predict(model, X_test)

# Predict probabilities
probs = predict_proba(model, X_test)
```

### Early Stopping

```julia
model = GradientBoostingRegressor(
    n_estimators=500,
    learning_rate=0.05,
    validation_fraction=0.2,    # Hold out 20% for validation
    n_iter_no_change=20,        # Stop if no improvement for 20 iterations
    tol=1e-4,                   # Minimum improvement threshold
    verbose=true                # Print progress
)

fit!(model, X_train, y_train)

# Find optimal number of trees
opt_n = optimal_n_estimators(model)
println("Optimal number of trees: $opt_n")
```

### Staged Predictions (Learning Curves)

```julia
# Get predictions at each boosting stage
staged_preds = staged_predict(model, X_test)

# Compute test error at each stage
n_stages = size(staged_preds, 2)
test_mse = [mean((y_test .- staged_preds[:, i]).^2) for i in 1:n_stages]

# Plot learning curve
using Plots
plot(1:n_stages, test_mse, xlabel="Number of Trees", ylabel="Test MSE")
```

### Partial Dependence Analysis

```julia
# 1D partial dependence
grid, pd_vals = partial_dependence(model, X_train, 1, grid_resolution=100)
plot(grid, pd_vals, xlabel="Feature 1", ylabel="Partial Dependence")

# 2D partial dependence
grid1, grid2, pd_surface = partial_dependence_2d(model, X_train, 1, 2)
heatmap(grid1, grid2, pd_surface', xlabel="Feature 1", ylabel="Feature 2")
```

## Hyperparameter Tuning Guidelines

### Number of Estimators (n_estimators)

- Default: 100
- Range: 50-500 (or until convergence)
- **Guideline**: Use early stopping instead of fixing
- More trees with smaller learning rate generally better

### Learning Rate (learning_rate)

- Default: 0.1
- Range: 0.01-0.3
- **Guideline**:
  - 0.1 for quick experiments
  - 0.01-0.05 for best performance (requires more trees)
  - Trade-off: smaller rate needs more iterations

### Tree Depth (max_depth)

- Default: 3
- Range: 2-8
- **Guideline**:
  - Depth 2-3: additive models, weak interactions
  - Depth 4-6: moderate interactions
  - Depth > 6: strong interactions, risk of overfitting
  - ESL recommends depth 4-8 for most problems

### Subsample Fraction (subsample)

- Default: 1.0 (no subsampling)
- Range: 0.5-1.0
- **Guideline**:
  - 0.5-0.8 often improves generalization
  - Smaller values add more randomness
  - Computational savings proportional to fraction

### Min Samples Split/Leaf

- Default: split=2, leaf=1
- **Guideline**:
  - Increase for noise reduction
  - Larger values prevent overfitting
  - Depends on dataset size

## Comparison with Other Methods

### vs. Random Forests

**Gradient Boosting Advantages:**
- Often higher accuracy
- Better handling of imbalanced data
- More interpretable (feature importance)
- Explicit regularization via learning rate

**Random Forest Advantages:**
- Faster training (parallel)
- More robust to hyperparameter choices
- Less prone to overfitting
- Natural handling of missing values

**When to use Gradient Boosting:**
- Need maximum predictive accuracy
- Have time for hyperparameter tuning
- Want feature importance/partial dependence
- Computational resources available for sequential training

### vs. AdaBoost

From ESL Section 10.4-10.5:
- AdaBoost is gradient boosting with exponential loss
- Gradient boosting generalizes AdaBoost to arbitrary loss functions
- Deviance loss (logistic) more robust than exponential loss

## Advanced Topics

### Line Search for Step Size

The implementation uses fixed learning rate ρ = learning_rate. For optimal performance, could implement line search:

```
ρₘ = argmin_ρ ∑ᵢ L(yᵢ, fₘ₋₁(xᵢ) + ρhₘ(xᵢ))
```

For squared loss, has closed form:
```
ρₘ = ∑ᵢ rᵢₘhₘ(xᵢ) / ∑ᵢ hₘ(xᵢ)²
```

### Tree Terminal Node Updates

From ESL Section 10.10.1: Instead of fitting tree to residuals, could:
1. Fit tree structure to residuals
2. For each terminal node Rⱼₘ, solve:
   ```
   γⱼₘ = argmin_γ ∑_{xᵢ∈Rⱼₘ} L(yᵢ, fₘ₋₁(xᵢ) + γ)
   ```

Improves performance for non-squared losses.

### Multiclass Classification

Extension to K > 2 classes (not implemented):
- Fit K separate boosting models
- Use softmax for probabilities
- See ESL Algorithm 10.4

## Implementation Details

### Tree Building Algorithm

Uses greedy CART algorithm:
1. For each feature and threshold:
   - Split data into left/right
   - Compute weighted impurity
2. Choose split minimizing impurity
3. Recursively split children
4. Stop at max depth or min samples

Impurity: Variance for regression trees

### Numerical Stability

- Clip probabilities away from 0 and 1
- Use numerically stable log-sum-exp for exponentials
- Careful handling of edge cases (empty nodes, etc.)

### Memory Efficiency

- Trees store only split information
- Predictions computed on-the-fly
- Feature importance accumulated during training

## References

1. Friedman, J. H. (2001). "Greedy Function Approximation: A Gradient Boosting Machine."
   Annals of Statistics, 29(5), 1189-1232.

2. Hastie, T., Tibshirani, R., & Friedman, J. (2009). "The Elements of Statistical Learning"
   (2nd ed.), Chapter 10. Springer.

3. ESL Section 10.10: Numerical Optimization via Gradient Boosting
4. ESL Section 10.11: Right-Sized Trees for Boosting
5. ESL Section 10.12: Regularization
6. ESL Section 10.13: Interpretation

## File Location

Implementation: `/home/user/The-Elements-of-Statistical-Learning/src/boosting/gradient_boosting.jl`

Examples: `/home/user/The-Elements-of-Statistical-Learning/examples/gradient_boosting_example.jl`
