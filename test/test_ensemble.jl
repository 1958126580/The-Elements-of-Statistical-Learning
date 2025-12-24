# ==============================================================================
# Tests for Ensemble Methods (Chapters 15-16)
# ==============================================================================

using Test
using Random
using Statistics
using LinearAlgebra

# Include source files
include("../src/core/types.jl")
include("../src/core/utils.jl")
include("../src/core/metrics.jl")
include("../src/trees/cart.jl")
include("../src/ensemble/random_forest.jl")
include("../src/ensemble/variable_importance.jl")
include("../src/ensemble/proximity.jl")
include("../src/ensemble/ensemble_methods.jl")
include("../src/ensemble/bumping.jl")

Random.seed!(42)

@testset "Random Forest Regressor" begin
    n, p = 100, 5
    X = randn(n, p)
    β_true = [2.0, -1.0, 0.5, 0.0, 0.0]
    y = X * β_true + 0.3 .* randn(n)

    if @isdefined(RandomForestRegressor)
        rf = RandomForestRegressor(
            n_estimators=50,
            max_depth=5,
            max_features=:sqrt
        )
        fit!(rf, X, y)

        @test is_fitted(rf)
        @test length(rf.trees) == 50

        ŷ = predict(rf, X)
        @test length(ŷ) == n
        @test mse(y, ŷ) < var(y)  # Better than baseline

        # OOB error
        if hasproperty(rf, :oob_score)
            @test rf.oob_score > 0
        end

        # Feature importance
        importance = feature_importance(rf)
        @test length(importance) == p
        @test sum(importance) ≈ 1.0 atol=0.01

        # True important features should have higher importance
        @test importance[1] > importance[4]
    end
end

@testset "Random Forest Classifier" begin
    n = 150
    X = randn(n, 4)
    y = vcat(fill(1, 50), fill(2, 50), fill(3, 50))
    # Make classes separable
    X[1:50, 1] .+= 2
    X[51:100, 2] .+= 2
    X[101:150, 3] .+= 2

    if @isdefined(RandomForestClassifier)
        rf = RandomForestClassifier(n_estimators=30, max_depth=5)
        fit!(rf, X, y)

        @test is_fitted(rf)

        ŷ = predict(rf, X)
        @test length(ŷ) == n
        @test all(ŷ .∈ Ref([1, 2, 3]))
        @test accuracy(y, ŷ) > 0.85

        # Probabilities
        probs = predict_proba(rf, X)
        @test size(probs) == (n, 3)
        @test all(sum(probs, dims=2) .≈ 1.0)
    end
end

@testset "Variable Importance" begin
    n, p = 100, 5
    X = randn(n, p)
    y = X[:, 1] .+ 0.5 .* X[:, 2] .+ 0.1 .* randn(n)

    if @isdefined(RandomForestRegressor) && @isdefined(PermutationImportance)
        rf = RandomForestRegressor(n_estimators=20)
        fit!(rf, X, y)

        # Permutation importance
        perm_imp = PermutationImportance(rf, X, y)
        @test length(perm_imp.importances) == p
        @test all(isfinite.(perm_imp.importances))

        # Most important features
        @test perm_imp.importances[1] > perm_imp.importances[5]
    end

    if @isdefined(ImpurityImportance)
        rf = RandomForestRegressor(n_estimators=20)
        fit!(rf, X, y)

        imp = ImpurityImportance(rf)
        @test length(imp.importances) == p
    end
end

@testset "Proximity Matrix" begin
    n = 50
    X = randn(n, 3)
    y = randn(n)

    if @isdefined(RandomForestRegressor) && @isdefined(compute_proximity)
        rf = RandomForestRegressor(n_estimators=20)
        fit!(rf, X, y)

        prox = compute_proximity(rf, X)

        @test size(prox.matrix) == (n, n)
        @test all(0 .<= prox.matrix .<= 1)
        @test all(diag(prox.matrix) .≈ 1.0)
        @test issymmetric(prox.matrix)

        # Proximity MDS
        if @isdefined(proximity_mds)
            result = proximity_mds(prox; n_components=2)
            @test size(result.coordinates) == (n, 2)
        end

        # Outlier detection
        if @isdefined(outlier_measure)
            y_class = rand(1:2, n)
            scores = outlier_measure(prox, y_class)
            @test length(scores) == n
        end
    end
end

@testset "Voting Classifier" begin
    n = 100
    X = randn(n, 3)
    y = [x > 0 ? 1 : 2 for x in X[:, 1]]

    if @isdefined(VotingClassifier)
        # Create base classifiers
        clf1 = () -> LDA()
        clf2 = () -> KNNClassifier(k=5)

        voter = VotingClassifier(base_learners=[clf1, clf2])
        fit!(voter, X, y)

        @test is_fitted(voter)

        ŷ = predict(voter, X)
        @test length(ŷ) == n
        @test all(ŷ .∈ Ref([1, 2]))
        @test accuracy(y, ŷ) > 0.7
    end
end

@testset "Averaging Regressor" begin
    n = 100
    X = randn(n, 3)
    y = X[:, 1] .+ 0.2 .* randn(n)

    if @isdefined(AveragingRegressor)
        # Base regressors
        reg1 = () -> OLS()
        reg2 = () -> RidgeRegression(λ=0.1)

        avg = AveragingRegressor(base_learners=[reg1, reg2])
        fit!(avg, X, y)

        @test is_fitted(avg)

        ŷ = predict(avg, X)
        @test length(ŷ) == n
        @test mse(y, ŷ) < var(y)
    end

    if @isdefined(MedianRegressor)
        reg1 = () -> OLS()
        reg2 = () -> RidgeRegression(λ=0.1)

        med = MedianRegressor(base_learners=[reg1, reg2])
        fit!(med, X, y)

        ŷ = predict(med, X)
        @test length(ŷ) == n
    end
end

@testset "Bumping" begin
    n = 50
    X = randn(n, 2)
    y = X[:, 1].^2 .+ 0.1 .* randn(n)

    if @isdefined(bumping)
        model_fn = () -> SimpleBumpingTree(max_depth=3, min_samples_leaf=5)

        result = bumping(model_fn, X, y; n_bootstrap=20, cv_folds=3)

        @test result.best_model !== nothing
        @test length(result.all_models) == 20
        @test length(result.cv_scores) == 20
        @test 1 <= result.best_idx <= 20

        # Best model should predict
        ŷ = predict(result.best_model, X)
        @test length(ŷ) == n
    end

    if @isdefined(bumping_with_comparison)
        model_fn = () -> SimpleBumpingTree(max_depth=3)

        result = bumping_with_comparison(model_fn, X, y; n_bootstrap=10)

        @test haskey(result, :bumped) || hasproperty(result, :bumped)
        @test haskey(result, :original) || hasproperty(result, :original)
    end
end

@testset "Stability Selection" begin
    n, p = 100, 10
    X = randn(n, p)
    β_true = zeros(p)
    β_true[1:3] = [2.0, -1.5, 1.0]
    y = X * β_true + 0.2 .* randn(n)

    if @isdefined(stability_selection)
        result = stability_selection(X, y; n_bootstrap=30, threshold=0.6)

        @test length(result.probabilities) == p
        @test all(0 .<= result.probabilities .<= 1)

        # True features should have high selection probability
        @test result.probabilities[1] > result.probabilities[end]
    end
end

@testset "Diversity Measures" begin
    n = 100
    X = randn(n, 3)
    y_true = rand(1:2, n)

    # Generate predictions from multiple classifiers
    predictions = hcat(
        y_true,  # Perfect
        rand(1:2, n),  # Random
        y_true .== 1 ? 2 : 1  # Opposite
    )

    if @isdefined(diversity_measures)
        div = diversity_measures(predictions, y_true)

        @test haskey(div, :disagreement) || hasproperty(div, :disagreement)
        @test haskey(div, :correlation) || hasproperty(div, :correlation)
    end
end

@testset "Mixture of Experts" begin
    n = 100
    X = randn(n, 2)
    y = sin.(X[:, 1]) .+ cos.(X[:, 2]) .+ 0.1 .* randn(n)

    if @isdefined(mixture_of_experts)
        model = mixture_of_experts(X, y; n_experts=3)

        @test is_fitted(model)

        ŷ = predict(model, X)
        @test length(ŷ) == n

        # Get expert assignments
        if @isdefined(get_expert_assignments)
            assignments = get_expert_assignments(model, X)
            @test length(assignments) == n
        end
    end
end

@testset "Ensemble Error Handling" begin
    X = randn(10, 3)
    y_wrong = randn(5)

    if @isdefined(RandomForestRegressor)
        rf = RandomForestRegressor()
        @test_throws DimensionMismatch fit!(rf, X, y_wrong)

        # Predict before fitting
        @test_throws ErrorException predict(rf, X)

        # Invalid parameters
        @test_throws ArgumentError RandomForestRegressor(n_estimators=0)
    end
end

println("Ensemble methods tests passed!")
