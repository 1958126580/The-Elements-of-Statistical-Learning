# ==============================================================================
# Gradient Boosting Examples and Tests
# ==============================================================================
#
# This file demonstrates the usage of the GradientBoosting implementation
# following examples from ESL Chapter 10.
# ==============================================================================

using ElementsOfStatisticalLearning
using Statistics, Random, LinearAlgebra

# ==============================================================================
# Example 1: Gradient Boosting for Regression
# ==============================================================================

println("=" ^ 70)
println("Example 1: Gradient Boosting Regression with Squared Loss")
println("=" ^ 70)

# Generate synthetic regression data
Random.seed!(42)
n_train = 500
n_test = 200
n_features = 10

# True function: f(x) = 10sin(πx₁x₂) + 20(x₃ - 0.5)² + 10x₄ + 5x₅
function true_function(X)
    x1, x2, x3, x4, x5 = X[1], X[2], X[3], X[4], X[5]
    return 10 * sin(π * x1 * x2) + 20 * (x3 - 0.5)^2 + 10 * x4 + 5 * x5
end

X_train = rand(n_train, n_features)
y_train = [true_function(X_train[i, :]) + randn() * 0.5 for i in 1:n_train]

X_test = rand(n_test, n_features)
y_test = [true_function(X_test[i, :]) + randn() * 0.5 for i in 1:n_test]

# Fit gradient boosting with squared loss
gb_squared = GradientBoostingRegressor(
    loss=GBSquaredLoss(),
    n_estimators=200,
    learning_rate=0.1,
    max_depth=4,
    subsample=0.8,  # Stochastic gradient boosting
    validation_fraction=0.2,
    n_iter_no_change=20,
    verbose=true
)

fit!(gb_squared, X_train, y_train)

# Make predictions
y_pred_train = predict(gb_squared, X_train)
y_pred_test = predict(gb_squared, X_test)

# Compute errors
train_mse = mean((y_train .- y_pred_train).^2)
test_mse = mean((y_test .- y_pred_test).^2)

println("\nResults:")
println("  Training MSE: $(round(train_mse, digits=4))")
println("  Test MSE: $(round(test_mse, digits=4))")
println("  Number of trees used: $(length(gb_squared.trees))")

# Display feature importances
println("\nFeature Importances:")
importances = feature_importance(gb_squared)
for (i, (feat_idx, importance)) in enumerate(importances[1:min(5, length(importances))])
    println("  Feature $feat_idx: $(round(importance, digits=4))")
end

# ==============================================================================
# Example 2: Robust Regression with Huber Loss
# ==============================================================================

println("\n" * "=" ^ 70)
println("Example 2: Robust Regression with Huber Loss")
println("=" ^ 70)

# Add outliers to training data
y_train_outliers = copy(y_train)
outlier_idx = rand(1:n_train, 20)
y_train_outliers[outlier_idx] .+= randn(20) .* 10  # Add large noise

# Compare squared loss vs Huber loss
gb_huber = GradientBoostingRegressor(
    loss=GBHuberLoss(1.0),
    n_estimators=200,
    learning_rate=0.1,
    max_depth=4,
    subsample=0.8,
    verbose=false
)

gb_squared_outliers = GradientBoostingRegressor(
    loss=GBSquaredLoss(),
    n_estimators=200,
    learning_rate=0.1,
    max_depth=4,
    subsample=0.8,
    verbose=false
)

fit!(gb_huber, X_train, y_train_outliers)
fit!(gb_squared_outliers, X_train, y_train_outliers)

# Evaluate on clean test data
y_pred_huber = predict(gb_huber, X_test)
y_pred_squared_outliers = predict(gb_squared_outliers, X_test)

test_mse_huber = mean((y_test .- y_pred_huber).^2)
test_mse_squared_outliers = mean((y_test .- y_pred_squared_outliers).^2)

println("\nTest MSE with outliers in training data:")
println("  Squared Loss: $(round(test_mse_squared_outliers, digits=4))")
println("  Huber Loss: $(round(test_mse_huber, digits=4))")
println("  Improvement: $(round(100 * (test_mse_squared_outliers - test_mse_huber) / test_mse_squared_outliers, digits=2))%")

# ==============================================================================
# Example 3: Binary Classification with Deviance Loss
# ==============================================================================

println("\n" * "=" ^ 70)
println("Example 3: Gradient Boosting Binary Classification")
println("=" ^ 70)

# Generate classification data
function generate_class(x)
    # Decision boundary: sin(3x₁) + x₂² > 0.5
    return sin(3 * x[1]) + x[2]^2 > 0.5 ? 1 : 0
end

X_class_train = rand(n_train, 5)
y_class_train = [generate_class(X_class_train[i, :]) for i in 1:n_train]

X_class_test = rand(n_test, 5)
y_class_test = [generate_class(X_class_test[i, :]) for i in 1:n_test]

# Fit classifier with deviance loss
gb_classifier = GradientBoostingClassifier(
    loss=GBDevianceLoss(),
    n_estimators=150,
    learning_rate=0.1,
    max_depth=3,
    subsample=0.8,
    validation_fraction=0.2,
    n_iter_no_change=15,
    verbose=true
)

fit!(gb_classifier, X_class_train, y_class_train)

# Predictions
y_pred_class_train = predict(gb_classifier, X_class_train)
y_pred_class_test = predict(gb_classifier, X_class_test)

# Probabilities
probs_test = predict_proba(gb_classifier, X_class_test)

# Accuracy
train_accuracy = mean(y_pred_class_train .== y_class_train)
test_accuracy = mean(y_pred_class_test .== y_class_test)

println("\nClassification Results:")
println("  Training Accuracy: $(round(train_accuracy * 100, digits=2))%")
println("  Test Accuracy: $(round(test_accuracy * 100, digits=2))%")
println("  Number of trees: $(length(gb_classifier.trees))")

# ==============================================================================
# Example 4: Partial Dependence Plots
# ==============================================================================

println("\n" * "=" ^ 70)
println("Example 4: Partial Dependence Analysis")
println("=" ^ 70)

# Compute partial dependence for most important features
println("\nComputing partial dependence for top features...")

# Get top 3 features by importance
top_features = [feat_idx for (feat_idx, _) in feature_importance(gb_squared)[1:3]]

for feat_idx in top_features
    grid, pd_vals = partial_dependence(gb_squared, X_train, feat_idx, grid_resolution=20)
    println("\nFeature $feat_idx partial dependence:")
    println("  Range: [$(round(minimum(pd_vals), digits=3)), $(round(maximum(pd_vals), digits=3))]")
    println("  Mean effect: $(round(mean(pd_vals), digits=3))")
end

# 2D partial dependence for top 2 features
if length(top_features) >= 2
    println("\nComputing 2D partial dependence for features $(top_features[1]) and $(top_features[2])...")
    grid1, grid2, pd_surface = partial_dependence_2d(
        gb_squared, X_train, top_features[1], top_features[2], grid_resolution=10
    )
    println("  Surface shape: $(size(pd_surface))")
    println("  Value range: [$(round(minimum(pd_surface), digits=3)), $(round(maximum(pd_surface), digits=3))]")
end

# ==============================================================================
# Example 5: Learning Curves and Staged Predictions
# ==============================================================================

println("\n" * "=" ^ 70)
println("Example 5: Learning Curves and Staged Predictions")
println("=" ^ 70)

# Get staged predictions (predictions at each boosting iteration)
staged_preds_train = staged_predict(gb_squared, X_train)
staged_preds_test = staged_predict(gb_squared, X_test)

# Compute MSE at each stage
n_stages = size(staged_preds_train, 2)
stage_mse_train = [mean((y_train .- staged_preds_train[:, i]).^2) for i in 1:n_stages]
stage_mse_test = [mean((y_test .- staged_preds_test[:, i]).^2) for i in 1:n_stages]

println("\nLearning curve (MSE by number of trees):")
for i in [1, 10, 50, 100, 150, 200]
    if i <= n_stages
        println("  Trees=$i: train=$(round(stage_mse_train[i], digits=4)), " *
                "test=$(round(stage_mse_test[i], digits=4))")
    end
end

# Find optimal number of estimators
if !isempty(gb_squared.validation_scores)
    opt_n = optimal_n_estimators(gb_squared)
    println("\nOptimal number of estimators (validation-based): $opt_n")
end

# ==============================================================================
# Example 6: Comparing Different Learning Rates
# ==============================================================================

println("\n" * "=" ^ 70)
println("Example 6: Effect of Learning Rate")
println("=" ^ 70)

learning_rates = [0.01, 0.05, 0.1, 0.5]
println("\nComparing learning rates (all with 100 trees):")

for lr in learning_rates
    gb_lr = GradientBoostingRegressor(
        loss=GBSquaredLoss(),
        n_estimators=100,
        learning_rate=lr,
        max_depth=3,
        verbose=false
    )

    fit!(gb_lr, X_train, y_train)
    y_pred = predict(gb_lr, X_test)
    test_mse_lr = mean((y_test .- y_pred).^2)

    println("  lr=$lr: test_mse=$(round(test_mse_lr, digits=4))")
end

# ==============================================================================
# Example 7: Effect of Tree Depth
# ==============================================================================

println("\n" * "=" ^ 70)
println("Example 7: Effect of Tree Depth")
println("=" ^ 70)

depths = [1, 2, 3, 5, 8]
println("\nComparing tree depths (all with 100 trees):")

for depth in depths
    gb_depth = GradientBoostingRegressor(
        loss=GBSquaredLoss(),
        n_estimators=100,
        learning_rate=0.1,
        max_depth=depth,
        verbose=false
    )

    fit!(gb_depth, X_train, y_train)
    y_pred = predict(gb_depth, X_test)
    test_mse_depth = mean((y_test .- y_pred).^2)

    println("  depth=$depth: test_mse=$(round(test_mse_depth, digits=4))")
end

# ==============================================================================
# Example 8: Deviance Scoring
# ==============================================================================

println("\n" * "=" ^ 70)
println("Example 8: Deviance Scoring")
println("=" ^ 70)

train_deviance = deviance_score(gb_squared, X_train, y_train)
test_deviance = deviance_score(gb_squared, X_test, y_test)

println("\nDeviance (loss) scores:")
println("  Training deviance: $(round(train_deviance, digits=4))")
println("  Test deviance: $(round(test_deviance, digits=4))")

# For classifier
train_deviance_class = deviance_score(gb_classifier, X_class_train, y_class_train)
test_deviance_class = deviance_score(gb_classifier, X_class_test, y_class_test)

println("\nClassifier deviance scores:")
println("  Training deviance: $(round(train_deviance_class, digits=4))")
println("  Test deviance: $(round(test_deviance_class, digits=4))")

println("\n" * "=" ^ 70)
println("Examples completed successfully!")
println("=" ^ 70)
