# ==============================================================================
# Unit Tests for CART Implementation
# ==============================================================================
#
# Basic tests to verify the CART implementation is working correctly.
# ==============================================================================

using Test
using Random
using Statistics
using LinearAlgebra

# Include the CART implementation directly for testing
include("../src/core/types.jl")
include("../src/core/metrics.jl")
include("../src/trees/cart.jl")

# Set random seed for reproducibility
Random.seed!(42)

@testset "CART Implementation Tests" begin

    # ==========================================================================
    # Test 1: DecisionTreeNode Construction
    # ==========================================================================
    @testset "DecisionTreeNode" begin
        node = DecisionTreeNode()
        @test node.is_leaf == true
        @test node.prediction == 0.0
        @test node.split_feature == 0
        @test node.depth == 0

        # Create an internal node
        left = DecisionTreeNode(is_leaf=true, prediction=1.0)
        right = DecisionTreeNode(is_leaf=true, prediction=2.0)
        parent = DecisionTreeNode(
            is_leaf=false,
            split_feature=1,
            split_value=0.5,
            left=left,
            right=right
        )
        @test parent.is_leaf == false
        @test parent.left === left
        @test parent.right === right
    end

    # ==========================================================================
    # Test 2: Splitting Criteria
    # ==========================================================================
    @testset "Splitting Criteria" begin
        # RSS for regression
        y_reg = [1.0, 2.0, 3.0, 4.0, 5.0]
        rss_impurity = compute_impurity(RSS(), y_reg)
        @test rss_impurity >= 0
        @test rss_impurity ≈ var(y_reg, corrected=false)

        # Perfect split should have zero impurity
        y_constant = [2.0, 2.0, 2.0]
        @test compute_impurity(RSS(), y_constant) ≈ 0.0 atol=1e-10

        # Gini index for classification
        y_class = [1, 1, 1, 2, 2]
        gini = compute_impurity(GiniIndex(), y_class)
        @test gini >= 0
        @test gini <= 0.5  # Maximum Gini for 2 classes is 0.5

        # Pure node should have zero Gini
        y_pure = [1, 1, 1, 1]
        @test compute_impurity(GiniIndex(), y_pure) ≈ 0.0 atol=1e-10

        # Entropy for classification
        entropy = compute_impurity(Entropy(), y_class)
        @test entropy >= 0
        @test entropy <= log2(2)  # Maximum entropy for 2 classes

        # Pure node should have zero entropy
        @test compute_impurity(Entropy(), y_pure) ≈ 0.0 atol=1e-10
    end

    # ==========================================================================
    # Test 3: RegressionTree Basic Functionality
    # ==========================================================================
    @testset "RegressionTree" begin
        # Simple 1D regression problem
        n = 100
        X = randn(n, 1)
        y = 2 .* X[:, 1] .+ randn(n) .* 0.1

        # Create and fit tree
        tree = RegressionTree(max_depth=3, min_samples_split=10)
        @test !is_fitted(tree)

        fit!(tree, X, y)
        @test is_fitted(tree)
        @test tree.n_features == 1
        @test tree.n_samples == n
        @test tree.root !== nothing

        # Predictions
        ŷ = predict(tree, X)
        @test length(ŷ) == n
        @test all(isfinite.(ŷ))

        # Tree should fit reasonably well
        mse = mean((y .- ŷ).^2)
        baseline_mse = var(y)
        @test mse < baseline_mse  # Better than predicting mean

        # Feature importance
        importance = feature_importance(tree)
        @test length(importance) == 1
        @test sum(importance) ≈ 1.0 atol=1e-10
    end

    # ==========================================================================
    # Test 4: ClassificationTree Basic Functionality
    # ==========================================================================
    @testset "ClassificationTree" begin
        # Simple 2D classification problem
        n = 100
        X = randn(n, 2)
        # Create two classes based on x1 > 0
        y = [x > 0 ? 1 : 2 for x in X[:, 1]]

        # Create and fit tree with Gini
        tree = ClassificationTree(
            max_depth=5,
            min_samples_split=5,
            criterion=GiniIndex()
        )
        @test !is_fitted(tree)

        fit!(tree, X, y)
        @test is_fitted(tree)
        @test tree.n_features == 2
        @test tree.n_classes == 2
        @test tree.classes == [1, 2]

        # Predictions
        ŷ = predict(tree, X)
        @test length(ŷ) == n
        @test all(ŷ .∈ Ref([1, 2]))

        # Accuracy should be good for this simple problem
        accuracy = mean(y .== ŷ)
        @test accuracy > 0.8

        # Probability predictions
        probs = predict_proba(tree, X)
        @test size(probs) == (n, 2)
        @test all(0 .<= probs .<= 1)
        @test all(sum(probs, dims=2) .≈ 1.0)

        # Test with Entropy criterion
        tree_entropy = ClassificationTree(
            max_depth=5,
            criterion=Entropy()
        )
        fit!(tree_entropy, X, y)
        ŷ_entropy = predict(tree_entropy, X)
        accuracy_entropy = mean(y .== ŷ_entropy)
        @test accuracy_entropy > 0.7
    end

    # ==========================================================================
    # Test 5: Tree Utilities
    # ==========================================================================
    @testset "Tree Utilities" begin
        # Create a simple tree for testing
        X = randn(50, 3)
        y = randn(50)
        tree = RegressionTree(max_depth=4, min_samples_split=5)
        fit!(tree, X, y)

        # Tree depth
        depth = tree_depth(tree)
        @test depth >= 0
        @test depth <= 4  # Respects max_depth

        # Tree size
        size = tree_size(tree)
        @test size >= 1  # At least root node

        # Count leaves
        n_leaves = count_leaves(tree.root)
        @test n_leaves >= 1
        # Number of nodes = internal + leaves
        @test size == n_leaves + count_internal_nodes(tree.root)
    end

    # ==========================================================================
    # Test 6: Pruning
    # ==========================================================================
    @testset "Pruning" begin
        # Create a tree that can be pruned
        n = 100
        X = randn(n, 2)
        y = randn(n)

        # Fit a large tree
        tree = RegressionTree(
            max_depth=-1,
            min_samples_split=2,
            min_samples_leaf=1
        )
        fit!(tree, X, y)

        initial_size = tree_size(tree)
        initial_depth = tree_depth(tree)

        # Prune with small alpha
        prune!(tree, 0.001)
        pruned_size = tree_size(tree)
        @test pruned_size <= initial_size

        # Prune with large alpha
        tree2 = RegressionTree(max_depth=-1, min_samples_split=2)
        fit!(tree2, X, y)
        prune!(tree2, 10.0)
        heavily_pruned_size = tree_size(tree2)
        @test heavily_pruned_size < initial_size

        # Compute pruning path
        tree3 = RegressionTree(max_depth=5, min_samples_split=5)
        fit!(tree3, X, y)
        pruning_path = compute_pruning_path(tree3)

        @test length(pruning_path) >= 2  # At least full tree and root
        @test pruning_path[1][1] == 0.0  # First alpha is 0

        # Alpha should be increasing
        alphas = [α for (α, _) in pruning_path]
        @test issorted(alphas)

        # Tree sizes should be decreasing
        sizes = [tree_size_from_root(root) for (_, root) in pruning_path]
        @test issorted(sizes, rev=true)
    end

    # ==========================================================================
    # Test 7: Edge Cases
    # ==========================================================================
    @testset "Edge Cases" begin
        # Single sample
        X_single = reshape([1.0, 2.0], 1, 2)
        y_single = [1.0]
        tree = RegressionTree()
        fit!(tree, X_single, y_single)
        @test tree.root.is_leaf
        @test predict(tree, X_single)[1] ≈ 1.0

        # All same target values
        X = randn(20, 2)
        y = fill(5.0, 20)
        tree = RegressionTree(max_depth=5)
        fit!(tree, X, y)
        ŷ = predict(tree, X)
        @test all(ŷ .≈ 5.0)

        # All same class (classification)
        X_class = randn(20, 2)
        y_class = fill(1, 20)
        tree_class = ClassificationTree()
        fit!(tree_class, X_class, y_class)
        @test tree_class.root.is_leaf
        @test all(predict(tree_class, X_class) .== 1)
    end

    # ==========================================================================
    # Test 8: Dimension Mismatch Errors
    # ==========================================================================
    @testset "Error Handling" begin
        X = randn(10, 3)
        y_short = randn(5)
        tree = RegressionTree()

        # Mismatched dimensions in fit
        @test_throws DimensionMismatch fit!(tree, X, y_short)

        # Prediction before fitting
        unfitted_tree = RegressionTree()
        @test_throws ErrorException predict(unfitted_tree, X)

        # Wrong number of features in predict
        fit!(tree, X, randn(10))
        X_wrong = randn(5, 2)
        @test_throws DimensionMismatch predict(tree, X_wrong)

        # Invalid hyperparameters
        @test_throws ArgumentError RegressionTree(max_depth=-2)
        @test_throws ArgumentError RegressionTree(min_samples_split=1)
        @test_throws ArgumentError RegressionTree(min_samples_leaf=0)

        # Negative alpha for pruning
        @test_throws ArgumentError prune!(tree, -0.1)
    end

    # ==========================================================================
    # Test 9: Hyperparameter Effects
    # ==========================================================================
    @testset "Hyperparameter Effects" begin
        n = 100
        X = randn(n, 3)
        y = randn(n)

        # max_depth effect
        tree_shallow = RegressionTree(max_depth=2)
        tree_deep = RegressionTree(max_depth=10)

        fit!(tree_shallow, X, y)
        fit!(tree_deep, X, y)

        @test tree_depth(tree_shallow) <= 2
        @test tree_depth(tree_deep) >= tree_depth(tree_shallow)
        @test tree_size(tree_deep) >= tree_size(tree_shallow)

        # min_samples_split effect
        tree_restrictive = RegressionTree(min_samples_split=20)
        tree_permissive = RegressionTree(min_samples_split=2)

        fit!(tree_restrictive, X, y)
        fit!(tree_permissive, X, y)

        # More restrictive should give smaller tree
        @test tree_size(tree_restrictive) <= tree_size(tree_permissive)
    end

end

# Helper function for counting internal nodes
function count_internal_nodes(node::Union{DecisionTreeNode, Nothing})
    node === nothing && return 0
    node.is_leaf && return 0
    return 1 + count_internal_nodes(node.left) + count_internal_nodes(node.right)
end

# Helper function for tree size from root
function tree_size_from_root(node::Union{DecisionTreeNode, Nothing})
    node === nothing && return 0
    node.is_leaf && return 1
    return 1 + tree_size_from_root(node.left) + tree_size_from_root(node.right)
end

println("\n" * "="^80)
println("All CART tests passed!")
println("="^80)
