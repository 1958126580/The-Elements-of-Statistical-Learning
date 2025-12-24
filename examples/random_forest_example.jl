# ==============================================================================
# Random Forest Examples
# ==============================================================================
#
# This file demonstrates the usage of RandomForestRegressor and
# RandomForestClassifier implementations from ESL Chapter 15.
#
# ==============================================================================

using LinearAlgebra, Statistics, Random
using ElementsOfStatisticalLearning

# ==============================================================================
# Example 1: Random Forest Regression
# ==============================================================================

println("=" ^ 70)
println("Example 1: Random Forest Regression")
println("=" ^ 70)

# Generate synthetic regression data
Random.seed!(42)
n_samples = 500
n_features = 10

X = randn(n_samples, n_features)
# True function: y = x₁² + 2x₂ + sin(3x₃) + noise
y = X[:, 1].^2 .+ 2 .* X[:, 2] .+ sin.(3 .* X[:, 3]) .+ 0.5 .* randn(n_samples)

# Split into train/test
train_idx = 1:400
test_idx = 401:500

X_train, y_train = X[train_idx, :], y[train_idx]
X_test, y_test = X[test_idx, :], y[test_idx]

# Create and fit random forest regressor
println("\nFitting Random Forest Regressor...")
rf_reg = RandomForestRegressor(
    n_trees=100,
    max_features=:sqrt,  # √p features at each split (ESL recommendation)
    max_depth=20,
    min_samples_split=2,
    min_samples_leaf=1
)

fit!(rf_reg, X_train, y_train)

# Make predictions
y_pred = predict(rf_reg, X_test)

# Evaluate
mse_test = mean((y_test .- y_pred).^2)
rmse_test = sqrt(mse_test)
r2_test = 1 - sum((y_test .- y_pred).^2) / sum((y_test .- mean(y_test)).^2)

println("\nRegression Results:")
println("  Test RMSE: $(round(rmse_test, digits=4))")
println("  Test R²: $(round(r2_test, digits=4))")
println("  OOB Error (MSE): $(round(oob_score(rf_reg), digits=4))")

# Variable importance
println("\nVariable Importance (Impurity-based):")
importances = impurity_importance(rf_reg)
for i in sortperm(importances, rev=true)[1:5]
    println("  Feature $i: $(round(importances[i], digits=4))")
end

# Permutation importance
println("\nVariable Importance (Permutation-based):")
perm_imp = permutation_importance(rf_reg, X_test, y_test, n_repeats=5)
for i in sortperm(perm_imp, rev=true)[1:5]
    println("  Feature $i: $(round(perm_imp[i], digits=4))")
end

# ==============================================================================
# Example 2: Random Forest Classification
# ==============================================================================

println("\n" * "=" ^ 70)
println("Example 2: Random Forest Classification")
println("=" ^ 70)

# Generate synthetic classification data (3 classes)
Random.seed!(123)
n_samples = 600
n_features = 8

# Create three distinct clusters
X_class = vcat(
    randn(200, n_features) .+ [2.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0],
    randn(200, n_features) .+ [0.0 2.0 0.0 0.0 0.0 0.0 0.0 0.0],
    randn(200, n_features) .+ [0.0 0.0 2.0 0.0 0.0 0.0 0.0 0.0]
)
y_class = vcat(fill(1, 200), fill(2, 200), fill(3, 200))

# Split into train/test
train_idx = vcat(1:150, 201:350, 401:550)
test_idx = vcat(151:200, 351:400, 551:600)

X_train_c, y_train_c = X_class[train_idx, :], y_class[train_idx]
X_test_c, y_test_c = X_class[test_idx, :], y_class[test_idx]

# Create and fit random forest classifier
println("\nFitting Random Forest Classifier...")
rf_clf = RandomForestClassifier(
    n_trees=100,
    max_features=:sqrt,
    max_depth=15,
    min_samples_split=2,
    min_samples_leaf=1
)

fit!(rf_clf, X_train_c, y_train_c)

# Make predictions
y_pred_c = predict(rf_clf, X_test_c)
y_proba_c = predict_proba(rf_clf, X_test_c)

# Evaluate
accuracy = mean(y_pred_c .== y_test_c)

println("\nClassification Results:")
println("  Test Accuracy: $(round(accuracy, digits=4))")
println("  OOB Error: $(round(oob_score(rf_clf), digits=4))")
println("  Number of classes: $(n_classes(rf_clf))")

# Confusion matrix
println("\nConfusion Matrix:")
for true_class in 1:3
    for pred_class in 1:3
        count = sum((y_test_c .== true_class) .& (y_pred_c .== pred_class))
        print("$count\t")
    end
    println()
end

# Variable importance
println("\nVariable Importance (Impurity-based):")
importances_c = impurity_importance(rf_clf)
for i in sortperm(importances_c, rev=true)[1:5]
    println("  Feature $i: $(round(importances_c[i], digits=4))")
end

# ==============================================================================
# Example 3: Proximity Matrix and Clustering
# ==============================================================================

println("\n" * "=" ^ 70)
println("Example 3: Proximity Matrix")
println("=" ^ 70)

# Compute proximity matrix for test set
println("\nComputing proximity matrix...")
prox = proximity_matrix(rf_clf, X_test_c[1:20, :])  # Use subset for speed

println("Proximity matrix shape: $(size(prox))")
println("Proximity values range: [$(round(minimum(prox), digits=3)), $(round(maximum(prox), digits=3))]")
println("Mean proximity within same class: $(round(mean(prox[1:10, 1:10]), digits=3))")
println("Mean proximity between different classes: $(round(mean(prox[1:10, 11:20]), digits=3))")

# ==============================================================================
# Example 4: Parallel Tree Building
# ==============================================================================

println("\n" * "=" ^ 70)
println("Example 4: Parallel vs Sequential Training")
println("=" ^ 70)

println("\nNumber of Julia threads: $(Threads.nthreads())")
println("(Set JULIA_NUM_THREADS environment variable for parallel training)")

# Sequential
println("\nTraining with parallel=false...")
rf_seq = RandomForestRegressor(n_trees=50, max_features=:sqrt)
@time fit!(rf_seq, X_train, y_train, parallel=false)

# Parallel (if multiple threads available)
println("\nTraining with parallel=true...")
rf_par = RandomForestRegressor(n_trees=50, max_features=:sqrt)
@time fit!(rf_par, X_train, y_train, parallel=true)

# ==============================================================================
# Example 5: Hyperparameter Comparison
# ==============================================================================

println("\n" * "=" ^ 70)
println("Example 5: Impact of max_features")
println("=" ^ 70)

# Test different max_features values
println("\nComparing different max_features settings:")
for mf in [:sqrt, :log2, n_features]
    rf_temp = RandomForestRegressor(n_trees=50, max_features=mf)
    fit!(rf_temp, X_train, y_train, parallel=false)
    oob_err = oob_score(rf_temp)
    test_pred = predict(rf_temp, X_test)
    test_mse = mean((y_test .- test_pred).^2)

    println("  max_features=$(mf): OOB=$(round(oob_err, digits=4)), Test MSE=$(round(test_mse, digits=4))")
end

println("\n" * "=" ^ 70)
println("Examples completed!")
println("=" ^ 70)
