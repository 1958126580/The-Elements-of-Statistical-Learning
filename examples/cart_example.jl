# ==============================================================================
# CART (Classification and Regression Trees) - Example Usage
# ==============================================================================
#
# This file demonstrates the usage of the CART implementation from ESL Chapter 9.
# It includes examples of:
# 1. Regression trees
# 2. Classification trees
# 3. Cost-complexity pruning
# 4. Cross-validation for tree selection
# 5. Feature importance
# 6. Tree visualization
# ==============================================================================

using ElementsOfStatisticalLearning
using Random
using Statistics
using LinearAlgebra

# Set random seed for reproducibility
Random.seed!(42)

println("=" ^ 80)
println("CART Example - ESL Chapter 9")
println("=" ^ 80)
println()

# ==============================================================================
# Example 1: Regression Tree
# ==============================================================================

println("Example 1: Regression Tree")
println("-" ^ 80)

# Generate synthetic regression data
# y = sin(x1) + 0.5 * x2^2 + noise
n = 200
p = 5
X_reg = randn(n, p)
y_reg = sin.(X_reg[:, 1]) .+ 0.5 .* X_reg[:, 2].^2 .+ 0.2 .* randn(n)

# Split into train and test
train_idx = 1:150
test_idx = 151:200
X_train_reg = X_reg[train_idx, :]
y_train_reg = y_reg[train_idx]
X_test_reg = X_reg[test_idx, :]
y_test_reg = y_reg[test_idx]

# Fit a regression tree
println("Fitting regression tree...")
tree_reg = RegressionTree(
    max_depth=5,
    min_samples_split=10,
    min_samples_leaf=5,
    criterion=RSS()
)
fit!(tree_reg, X_train_reg, y_train_reg)

# Make predictions
y_pred_train = predict(tree_reg, X_train_reg)
y_pred_test = predict(tree_reg, X_test_reg)

# Evaluate
train_mse = mean((y_train_reg .- y_pred_train).^2)
test_mse = mean((y_test_reg .- y_pred_test).^2)

println("Tree depth: $(tree_depth(tree_reg))")
println("Number of leaves: $(count_leaves(tree_reg.root))")
println("Training MSE: $(round(train_mse, digits=4))")
println("Test MSE: $(round(test_mse, digits=4))")
println()

# Print tree structure
println("Tree structure (first 3 levels):")
print_tree(tree_reg, max_depth=3, feature_names=["X$i" for i in 1:p])
println()

# Feature importance
println("Feature importance:")
importance = feature_importance(tree_reg)
for (i, imp) in enumerate(importance)
    if imp > 0.01  # Only show important features
        println("  X$i: $(round(imp, digits=4))")
    end
end
println()

# ==============================================================================
# Example 2: Classification Tree
# ==============================================================================

println("\n" * "=" ^ 80)
println("Example 2: Classification Tree")
println("-" ^ 80)

# Generate synthetic classification data
# 3-class problem with some nonlinear decision boundaries
n = 300
p = 4
X_class = randn(n, p)

# Create three classes based on nonlinear rules
y_class = zeros(Int, n)
for i in 1:n
    if X_class[i, 1]^2 + X_class[i, 2]^2 < 1.0
        y_class[i] = 1
    elseif X_class[i, 1] > 0
        y_class[i] = 2
    else
        y_class[i] = 3
    end
end

# Split into train and test
train_idx_c = 1:200
test_idx_c = 201:300
X_train_class = X_class[train_idx_c, :]
y_train_class = y_class[train_idx_c]
X_test_class = X_class[test_idx_c, :]
y_test_class = y_class[test_idx_c]

# Fit classification tree with Gini index
println("Fitting classification tree (Gini index)...")
tree_class_gini = ClassificationTree(
    max_depth=6,
    min_samples_split=10,
    min_samples_leaf=3,
    criterion=GiniIndex()
)
fit!(tree_class_gini, X_train_class, y_train_class)

# Predictions
y_pred_train_c = predict(tree_class_gini, X_train_class)
y_pred_test_c = predict(tree_class_gini, X_test_class)

# Predicted probabilities
y_proba_test = predict_proba(tree_class_gini, X_test_class)

# Evaluate
train_acc = mean(y_train_class .== y_pred_train_c)
test_acc = mean(y_test_class .== y_pred_test_c)

println("Tree depth: $(tree_depth(tree_class_gini))")
println("Number of leaves: $(count_leaves(tree_class_gini.root))")
println("Number of classes: $(tree_class_gini.n_classes)")
println("Training accuracy: $(round(train_acc * 100, digits=2))%")
println("Test accuracy: $(round(test_acc * 100, digits=2))%")
println()

# Print tree
println("Tree structure (first 2 levels):")
print_tree(tree_class_gini, max_depth=2, feature_names=["X$i" for i in 1:p])
println()

# Compare with Entropy criterion
println("Fitting classification tree (Entropy)...")
tree_class_entropy = ClassificationTree(
    max_depth=6,
    min_samples_split=10,
    min_samples_leaf=3,
    criterion=Entropy()
)
fit!(tree_class_entropy, X_train_class, y_train_class)

y_pred_test_entropy = predict(tree_class_entropy, X_test_class)
test_acc_entropy = mean(y_test_class .== y_pred_test_entropy)

println("Entropy criterion test accuracy: $(round(test_acc_entropy * 100, digits=2))%")
println()

# ==============================================================================
# Example 3: Overfitting and Tree Depth
# ==============================================================================

println("\n" * "=" ^ 80)
println("Example 3: Effect of Tree Depth (Overfitting)")
println("-" ^ 80)

# Fit trees with different max depths
depths = [2, 4, 6, 8, 10, -1]  # -1 means unlimited
train_errors = Float64[]
test_errors = Float64[]

for depth in depths
    tree = RegressionTree(
        max_depth=depth,
        min_samples_split=2,
        min_samples_leaf=1
    )
    fit!(tree, X_train_reg, y_train_reg)

    y_pred_train = predict(tree, X_train_reg)
    y_pred_test = predict(tree, X_test_reg)

    push!(train_errors, mean((y_train_reg .- y_pred_train).^2))
    push!(test_errors, mean((y_test_reg .- y_pred_test).^2))

    depth_str = depth == -1 ? "∞" : string(depth)
    println("Depth $depth_str: Train MSE = $(round(train_errors[end], digits=4)), " *
            "Test MSE = $(round(test_errors[end], digits=4))")
end
println()

# ==============================================================================
# Example 4: Cost-Complexity Pruning
# ==============================================================================

println("\n" * "=" ^ 80)
println("Example 4: Cost-Complexity Pruning")
println("-" ^ 80)

# Fit a large tree
println("Growing large tree...")
large_tree = RegressionTree(
    max_depth=-1,  # No depth limit
    min_samples_split=2,
    min_samples_leaf=1
)
fit!(large_tree, X_train_reg, y_train_reg)

println("Original tree:")
println("  Depth: $(tree_depth(large_tree))")
println("  Leaves: $(count_leaves(large_tree.root))")
println("  Total nodes: $(tree_size(large_tree))")

# Compute pruning path
println("\nComputing pruning path...")
pruning_path = compute_pruning_path(large_tree)
println("Number of trees in pruning sequence: $(length(pruning_path))")

# Show some pruning steps
println("\nPruning sequence:")
for (i, (α, pruned_root)) in enumerate(pruning_path[1:min(5, length(pruning_path))])
    n_leaves = count_leaves(pruned_root)
    println("  Step $i: α = $(round(α, digits=6)), leaves = $n_leaves")
end
println()

# Prune with specific alpha
α = 0.1
println("Pruning with α = $α...")
pruned_tree = deepcopy(large_tree)
prune!(pruned_tree, α)

println("Pruned tree:")
println("  Depth: $(tree_depth(pruned_tree))")
println("  Leaves: $(count_leaves(pruned_tree.root))")

# Evaluate pruned tree
y_pred_pruned = predict(pruned_tree, X_test_reg)
test_mse_pruned = mean((y_test_reg .- y_pred_pruned).^2)
println("  Test MSE: $(round(test_mse_pruned, digits=4))")
println()

# ==============================================================================
# Example 5: Cross-Validation for Optimal Pruning
# ==============================================================================

println("\n" * "=" ^ 80)
println("Example 5: Cross-Validation for Optimal Tree Size")
println("-" ^ 80)

# Fit a large tree for CV pruning
cv_tree = RegressionTree(max_depth=-1, min_samples_split=2, min_samples_leaf=1)
fit!(cv_tree, X_train_reg, y_train_reg)

println("Performing 5-fold cross-validation...")
# Note: This function modifies the tree in place
optimal_α = prune_cv!(cv_tree, X_train_reg, y_train_reg, n_folds=5)

println("Optimal α: $(round(optimal_α, digits=6))")
println("CV-pruned tree:")
println("  Depth: $(tree_depth(cv_tree))")
println("  Leaves: $(count_leaves(cv_tree.root))")

# Evaluate
y_pred_cv = predict(cv_tree, X_test_reg)
test_mse_cv = mean((y_test_reg .- y_pred_cv).^2)
println("  Test MSE: $(round(test_mse_cv, digits=4))")
println()

# ==============================================================================
# Example 6: Comparison with Linear Model
# ==============================================================================

println("\n" * "=" ^ 80)
println("Example 6: CART vs Linear Model")
println("-" ^ 80)

# Fit OLS for comparison
ols_model = OLS()
fit!(ols_model, X_train_reg, y_train_reg)
y_pred_ols = predict(ols_model, X_test_reg)
test_mse_ols = mean((y_test_reg .- y_pred_ols).^2)

# Fit regression tree
cart_model = RegressionTree(max_depth=5, min_samples_leaf=5)
fit!(cart_model, X_train_reg, y_train_reg)
y_pred_cart = predict(cart_model, X_test_reg)
test_mse_cart = mean((y_test_reg .- y_pred_cart).^2)

println("Test MSE comparison:")
println("  Linear (OLS): $(round(test_mse_ols, digits=4))")
println("  CART: $(round(test_mse_cart, digits=4))")
println()

if test_mse_cart < test_mse_ols
    improvement = (1 - test_mse_cart / test_mse_ols) * 100
    println("CART improves over linear model by $(round(improvement, digits=2))%")
else
    println("Linear model performs better on this data")
end
println()

# ==============================================================================
# Summary
# ==============================================================================

println("\n" * "=" ^ 80)
println("Summary")
println("=" ^ 80)
println("""
This example demonstrated:

1. Regression Trees (ESL Section 9.2)
   - Growing trees with RSS splitting criterion
   - Controlling tree complexity via hyperparameters

2. Classification Trees (ESL Section 9.2.4)
   - Gini index vs Entropy for splitting
   - Probability predictions

3. Overfitting Analysis
   - Trade-off between tree depth and generalization

4. Cost-Complexity Pruning (ESL Section 9.2.2)
   - Pruning path computation
   - Manual pruning with α parameter

5. Cross-Validation (ESL Section 9.2.2)
   - Optimal tree size selection via CV
   - 1-SE rule for parsimony

6. Model Comparison
   - CART vs linear models

Key Insights from ESL:
- Trees partition the feature space into rectangular regions
- Greedy splitting may not find globally optimal partition
- Pruning is essential to avoid overfitting
- Cross-validation helps select the right complexity level
- Trees are interpretable but can be unstable

Next steps:
- Ensemble methods (Bagging, Random Forests, Boosting) in Chapters 8, 10, 15
- These address the high variance problem of individual trees
""")

println("=" ^ 80)
