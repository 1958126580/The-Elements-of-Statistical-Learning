# ==============================================================================
# Unit Tests for Gradient Boosting Implementation
# ==============================================================================

using Test
using ElementsOfStatisticalLearning
using Random
using Statistics
using LinearAlgebra

@testset "Gradient Boosting Tests" begin

    # ==============================================================================
    # Test Loss Functions
    # ==============================================================================

    @testset "Loss Functions" begin
        @testset "Squared Loss" begin
            loss_fn = GBSquaredLoss()

            # Test loss computation
            @test loss(loss_fn, 1.0, 0.5) ≈ 0.5 * (1.0 - 0.5)^2
            @test loss(loss_fn, 2.0, 2.0) ≈ 0.0

            # Test negative gradient (residuals)
            @test negative_gradient(loss_fn, 1.0, 0.5) ≈ 0.5
            @test negative_gradient(loss_fn, 2.0, 2.0) ≈ 0.0

            # Test initial value
            y = [1.0, 2.0, 3.0, 4.0, 5.0]
            @test initial_value(loss_fn, y) ≈ 3.0
        end

        @testset "Absolute Loss" begin
            loss_fn = GBAbsoluteLoss()

            @test loss(loss_fn, 1.0, 0.5) ≈ 0.5
            @test negative_gradient(loss_fn, 1.0, 0.5) ≈ 1.0
            @test negative_gradient(loss_fn, 0.5, 1.0) ≈ -1.0

            y = [1.0, 2.0, 3.0, 4.0, 5.0]
            @test initial_value(loss_fn, y) ≈ 3.0  # median
        end

        @testset "Huber Loss" begin
            loss_fn = GBHuberLoss(1.0)

            # Within threshold: squared
            @test loss(loss_fn, 1.0, 0.5) ≈ 0.5 * 0.5^2
            @test negative_gradient(loss_fn, 1.0, 0.5) ≈ 0.5

            # Outside threshold: linear
            r = 2.0
            @test loss(loss_fn, 2.0, 0.0) ≈ 1.0 * (r - 0.5 * 1.0)
            @test negative_gradient(loss_fn, 2.0, 0.0) ≈ 1.0
        end

        @testset "Deviance Loss" begin
            loss_fn = GBDevianceLoss()

            # Test with y=1, f=0
            @test loss(loss_fn, 1.0, 0.0) ≈ log(1.0 + exp(-0.0))

            # Test negative gradient
            @test negative_gradient(loss_fn, 1.0, 0.0) ≈ 2.0 / (1.0 + exp(0.0))

            # Test initial value
            y = [1, 1, -1, 1, 1]  # 80% positive
            f0 = initial_value(loss_fn, y)
            @test f0 > 0.0  # Should favor positive class
        end

        @testset "Exponential Loss" begin
            loss_fn = GBExponentialLoss()

            @test loss(loss_fn, 1.0, 0.0) ≈ 1.0
            @test loss(loss_fn, 1.0, 1.0) ≈ exp(-1.0)
            @test negative_gradient(loss_fn, 1.0, 0.0) ≈ 1.0
            @test initial_value(loss_fn, [1, -1, 1]) ≈ 0.0
        end
    end

    # ==============================================================================
    # Test Regression Tree
    # ==============================================================================

    @testset "GBRegressionTree" begin
        Random.seed!(42)

        # Simple dataset
        X = [1.0 2.0; 2.0 3.0; 3.0 4.0; 4.0 5.0]
        y = [1.0, 2.0, 3.0, 4.0]

        tree = GBRegressionTree(max_depth=2, min_samples_split=2)
        fit_tree!(tree, X, y)

        @test tree.root !== nothing
        @test !isempty(predict_tree(tree, X))

        # Predictions should be reasonable
        y_pred = predict_tree(tree, X)
        @test length(y_pred) == length(y)
        @test all(isfinite.(y_pred))
    end

    # ==============================================================================
    # Test GradientBoostingRegressor
    # ==============================================================================

    @testset "GradientBoostingRegressor" begin
        Random.seed!(123)

        # Generate simple dataset
        n = 100
        X = randn(n, 5)
        y = 2.0 .* X[:, 1] .+ 3.0 .* X[:, 2] .+ randn(n) .* 0.1

        @testset "Basic Fitting and Prediction" begin
            model = GradientBoostingRegressor(
                loss=GBSquaredLoss(),
                n_estimators=50,
                learning_rate=0.1,
                max_depth=3,
                verbose=false
            )

            @test !is_fitted(model)

            fit!(model, X, y)

            @test is_fitted(model)
            @test model.fitted == true
            @test length(model.trees) <= 50
            @test model.n_features == 5

            # Test predictions
            y_pred = predict(model, X)
            @test length(y_pred) == n
            @test all(isfinite.(y_pred))

            # Should fit training data reasonably well
            mse = mean((y .- y_pred).^2)
            @test mse < 1.0  # Should be low for this simple problem
        end

        @testset "Different Loss Functions" begin
            # Squared loss
            model_sq = GradientBoostingRegressor(loss=GBSquaredLoss(), n_estimators=30, verbose=false)
            fit!(model_sq, X, y)
            pred_sq = predict(model_sq, X)

            # Absolute loss
            model_abs = GradientBoostingRegressor(loss=GBAbsoluteLoss(), n_estimators=30, verbose=false)
            fit!(model_abs, X, y)
            pred_abs = predict(model_abs, X)

            # Huber loss
            model_hub = GradientBoostingRegressor(loss=GBHuberLoss(1.0), n_estimators=30, verbose=false)
            fit!(model_hub, X, y)
            pred_hub = predict(model_hub, X)

            @test all(isfinite.(pred_sq))
            @test all(isfinite.(pred_abs))
            @test all(isfinite.(pred_hub))
        end

        @testset "Subsampling" begin
            model = GradientBoostingRegressor(
                n_estimators=30,
                subsample=0.5,
                verbose=false
            )

            fit!(model, X, y)
            y_pred = predict(model, X)

            @test all(isfinite.(y_pred))
        end

        @testset "Early Stopping" begin
            model = GradientBoostingRegressor(
                n_estimators=200,
                learning_rate=0.1,
                validation_fraction=0.2,
                n_iter_no_change=10,
                tol=1e-4,
                verbose=false
            )

            fit!(model, X, y)

            # Should stop before max iterations for this simple problem
            @test length(model.trees) < 200
            @test !isempty(model.validation_scores)

            # Optimal estimator should be found
            opt_n = optimal_n_estimators(model)
            @test opt_n !== nothing
            @test opt_n <= length(model.trees)
        end

        @testset "Staged Predictions" begin
            model = GradientBoostingRegressor(n_estimators=20, verbose=false)
            fit!(model, X, y)

            staged_preds = staged_predict(model, X)

            @test size(staged_preds) == (n, 20)
            @test all(isfinite.(staged_preds))

            # Last column should match regular predict
            @test staged_preds[:, end] ≈ predict(model, X)
        end

        @testset "Feature Importance" begin
            model = GradientBoostingRegressor(n_estimators=50, verbose=false)
            fit!(model, X, y)

            @test length(model.feature_importances) == 5
            @test all(model.feature_importances .>= 0)
            @test sum(model.feature_importances) ≈ 1.0

            # Get sorted importances
            importances = feature_importance(model)
            @test length(importances) == 5
            @test all([imp >= 0 for (_, imp) in importances])
        end

        @testset "Partial Dependence" begin
            model = GradientBoostingRegressor(n_estimators=30, verbose=false)
            fit!(model, X, y)

            # 1D partial dependence
            grid, pd_vals = partial_dependence(model, X, 1, grid_resolution=10)
            @test length(grid) == 10
            @test length(pd_vals) == 10
            @test all(isfinite.(pd_vals))

            # 2D partial dependence
            grid1, grid2, pd_surface = partial_dependence_2d(model, X, 1, 2, grid_resolution=5)
            @test length(grid1) == 5
            @test length(grid2) == 5
            @test size(pd_surface) == (5, 5)
            @test all(isfinite.(pd_surface))
        end

        @testset "Deviance Score" begin
            model = GradientBoostingRegressor(n_estimators=30, verbose=false)
            fit!(model, X, y)

            dev = deviance_score(model, X, y)
            @test isfinite(dev)
            @test dev >= 0
        end
    end

    # ==============================================================================
    # Test GradientBoostingClassifier
    # ==============================================================================

    @testset "GradientBoostingClassifier" begin
        Random.seed!(456)

        # Generate binary classification dataset
        n = 150
        X = randn(n, 5)
        # Decision boundary: linear combination
        z = 2.0 .* X[:, 1] .+ X[:, 2] .+ randn(n) .* 0.5
        y = [zi > 0 ? 1 : 0 for zi in z]

        @testset "Basic Fitting and Prediction" begin
            model = GradientBoostingClassifier(
                loss=GBDevianceLoss(),
                n_estimators=50,
                learning_rate=0.1,
                max_depth=3,
                verbose=false
            )

            @test !is_fitted(model)

            fit!(model, X, y)

            @test is_fitted(model)
            @test model.fitted == true
            @test length(model.classes) == 2
            @test model.n_features == 5

            # Test predictions
            y_pred = predict(model, X)
            @test length(y_pred) == n
            @test all(yp in model.classes for yp in y_pred)

            # Test probabilities
            probs = predict_proba(model, X)
            @test size(probs) == (n, 2)
            @test all(0 .<= probs .<= 1)
            @test all(sum(probs, dims=2) .≈ 1.0)

            # Should achieve reasonable accuracy
            accuracy = mean(y_pred .== y)
            @test accuracy > 0.7
        end

        @testset "Log-odds Predictions" begin
            model = GradientBoostingClassifier(n_estimators=30, verbose=false)
            fit!(model, X, y)

            logodds = predict_logodds(model, X)
            @test length(logodds) == n
            @test all(isfinite.(logodds))

            # Convert to probabilities manually and compare
            probs_manual = 1.0 ./ (1.0 .+ exp.(-2.0 .* logodds))
            probs_auto = predict_proba(model, X)[:, 2]

            @test probs_manual ≈ probs_auto
        end

        @testset "Exponential Loss" begin
            model = GradientBoostingClassifier(
                loss=GBExponentialLoss(),
                n_estimators=40,
                verbose=false
            )

            fit!(model, X, y)
            y_pred = predict(model, X)

            @test length(y_pred) == n
            accuracy = mean(y_pred .== y)
            @test accuracy > 0.6
        end

        @testset "Early Stopping for Classifier" begin
            model = GradientBoostingClassifier(
                n_estimators=150,
                validation_fraction=0.25,
                n_iter_no_change=15,
                verbose=false
            )

            fit!(model, X, y)

            @test !isempty(model.validation_scores)
            @test length(model.trees) <= 150
        end

        @testset "Feature Importance for Classifier" begin
            model = GradientBoostingClassifier(n_estimators=50, verbose=false)
            fit!(model, X, y)

            @test length(model.feature_importances) == 5
            @test sum(model.feature_importances) ≈ 1.0

            # Features 1 and 2 should be most important (used in decision boundary)
            importances = feature_importance(model)
            top_features = [idx for (idx, _) in importances[1:2]]
            @test 1 in top_features  # Feature 1 should be in top 2
        end

        @testset "Partial Dependence for Classifier" begin
            model = GradientBoostingClassifier(n_estimators=30, verbose=false)
            fit!(model, X, y)

            grid, pd_vals = partial_dependence(model, X, 1, grid_resolution=10)
            @test length(grid) == 10
            @test all(isfinite.(pd_vals))
        end

        @testset "Deviance Score for Classifier" begin
            model = GradientBoostingClassifier(n_estimators=30, verbose=false)
            fit!(model, X, y)

            dev = deviance_score(model, X, y)
            @test isfinite(dev)
            @test dev >= 0
        end
    end

    # ==============================================================================
    # Test Hyperparameter Validation
    # ==============================================================================

    @testset "Hyperparameter Validation" begin
        @test_throws ArgumentError GradientBoostingRegressor(learning_rate=0.0)
        @test_throws ArgumentError GradientBoostingRegressor(learning_rate=1.5)
        @test_throws ArgumentError GradientBoostingRegressor(subsample=0.0)
        @test_throws ArgumentError GradientBoostingRegressor(subsample=1.5)
        @test_throws ArgumentError GradientBoostingRegressor(validation_fraction=1.0)

        # Classification-specific validations
        @test_throws ArgumentError GradientBoostingClassifier(loss=GBSquaredLoss())
    end

    # ==============================================================================
    # Test Edge Cases
    # ==============================================================================

    @testset "Edge Cases" begin
        Random.seed!(789)

        @testset "Single Feature" begin
            X = randn(50, 1)
            y = 2.0 .* X[:, 1] .+ randn(50) .* 0.1

            model = GradientBoostingRegressor(n_estimators=20, verbose=false)
            fit!(model, X, y)
            y_pred = predict(model, X)

            @test length(y_pred) == 50
            @test mean((y .- y_pred).^2) < 1.0
        end

        @testset "Small Dataset" begin
            X = randn(10, 3)
            y = randn(10)

            model = GradientBoostingRegressor(
                n_estimators=10,
                max_depth=2,
                min_samples_split=2,
                verbose=false
            )

            fit!(model, X, y)
            y_pred = predict(model, X)
            @test length(y_pred) == 10
        end

        @testset "Perfect Separation in Classification" begin
            X = [1.0 0.0; 2.0 0.0; 0.0 1.0; 0.0 2.0]
            y = [1, 1, 0, 0]

            model = GradientBoostingClassifier(n_estimators=20, verbose=false)
            fit!(model, X, y)
            y_pred = predict(model, X)

            # Should achieve perfect classification
            @test all(y_pred .== y)
        end
    end

    # ==============================================================================
    # Test Reproducibility
    # ==============================================================================

    @testset "Reproducibility" begin
        X = randn(100, 5)
        y = randn(100)

        # Fit two models with same random seed
        rng1 = Random.MersenneTwister(42)
        model1 = GradientBoostingRegressor(n_estimators=30, subsample=0.8, verbose=false)
        fit!(model1, X, y, rng=rng1)
        pred1 = predict(model1, X)

        rng2 = Random.MersenneTwister(42)
        model2 = GradientBoostingRegressor(n_estimators=30, subsample=0.8, verbose=false)
        fit!(model2, X, y, rng=rng2)
        pred2 = predict(model2, X)

        @test pred1 ≈ pred2
    end

    # ==============================================================================
    # Test Comparison: Gradient Boosting vs Single Tree
    # ==============================================================================

    @testset "Boosting vs Single Tree" begin
        Random.seed!(999)

        n_train = 200
        n_test = 100
        X_train = randn(n_train, 5)
        y_train = sin.(X_train[:, 1]) .+ cos.(X_train[:, 2]) .+ randn(n_train) .* 0.3

        X_test = randn(n_test, 5)
        y_test = sin.(X_test[:, 1]) .+ cos.(X_test[:, 2]) .+ randn(n_test) .* 0.3

        # Single tree (just one iteration of boosting)
        model_single = GradientBoostingRegressor(n_estimators=1, max_depth=3, verbose=false)
        fit!(model_single, X_train, y_train)
        pred_single = predict(model_single, X_test)
        mse_single = mean((y_test .- pred_single).^2)

        # Boosted trees
        model_boosted = GradientBoostingRegressor(n_estimators=50, max_depth=3, verbose=false)
        fit!(model_boosted, X_train, y_train)
        pred_boosted = predict(model_boosted, X_test)
        mse_boosted = mean((y_test .- pred_boosted).^2)

        # Boosting should outperform single tree
        @test mse_boosted < mse_single
    end

end  # end main testset

println("\nAll Gradient Boosting tests passed! ✓")
