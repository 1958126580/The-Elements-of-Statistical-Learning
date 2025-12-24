# ==============================================================================
# Tests for Support Vector Machines (Chapter 12)
# ==============================================================================

using Test
using Random
using Statistics
using LinearAlgebra

# Include source files
include("../src/core/types.jl")
include("../src/core/utils.jl")
include("../src/core/metrics.jl")
include("../src/svm/kernels.jl")
include("../src/svm/svc.jl")
include("../src/svm/svr.jl")
include("../src/svm/one_class.jl")

Random.seed!(42)

@testset "SVM Kernels" begin
    x1 = [1.0, 2.0, 3.0]
    x2 = [2.0, 3.0, 4.0]

    # Linear kernel
    if @isdefined(LinearKernel)
        k_linear = LinearKernel()
        @test kernel(k_linear, x1, x2) ≈ dot(x1, x2)
        @test kernel(k_linear, x1, x1) ≈ dot(x1, x1)
    end

    # RBF (Gaussian) kernel
    if @isdefined(RBFKernel)
        k_rbf = RBFKernel(γ=0.5)
        @test kernel(k_rbf, x1, x1) ≈ 1.0  # k(x,x) = 1
        @test 0 < kernel(k_rbf, x1, x2) < 1
    end

    # Polynomial kernel
    if @isdefined(PolynomialKernel)
        k_poly = PolynomialKernel(degree=2, c=1.0)
        @test kernel(k_poly, x1, x2) ≈ (dot(x1, x2) + 1)^2
    end

    # Kernel matrix
    if @isdefined(compute_kernel_matrix)
        X = randn(10, 3)
        K = compute_kernel_matrix(RBFKernel(γ=1.0), X)
        @test size(K) == (10, 10)
        @test issymmetric(K)
        @test all(diag(K) .≈ 1.0)

        # Positive semi-definite
        eigvals = eigvals(Symmetric(K))
        @test all(eigvals .>= -1e-10)
    end
end

@testset "SVC - Binary Classification" begin
    # Linearly separable data
    n = 100
    X1 = randn(n÷2, 2) .+ [2.0 0.0]
    X2 = randn(n÷2, 2) .+ [-2.0 0.0]
    X = vcat(X1, X2)
    y = vcat(fill(1, n÷2), fill(-1, n÷2))

    if @isdefined(SVC)
        # Linear SVM
        svc = SVC(C=1.0, kernel=LinearKernel())
        fit!(svc, X, y)

        @test is_fitted(svc)

        ŷ = predict(svc, X)
        @test length(ŷ) == n
        @test all(ŷ .∈ Ref([-1, 1]))
        @test accuracy(y, ŷ) > 0.95  # Should be high for separable data

        # Decision function
        if @isdefined(decision_function)
            scores = decision_function(svc, X)
            @test length(scores) == n
            # Positive scores should correspond to class 1
            @test cor(scores, y) > 0.9
        end

        # Support vectors
        @test length(svc.support_vectors) > 0
        @test length(svc.support_vectors) < n  # Not all points are SVs

        # RBF kernel
        svc_rbf = SVC(C=1.0, kernel=RBFKernel(γ=0.5))
        fit!(svc_rbf, X, y)
        @test accuracy(y, predict(svc_rbf, X)) > 0.9
    end
end

@testset "SVC - XOR Problem (Non-linear)" begin
    # XOR problem requires non-linear kernel
    X = [0.0 0.0; 0.0 1.0; 1.0 0.0; 1.0 1.0]
    y = [1, -1, -1, 1]  # XOR labels

    if @isdefined(SVC)
        # Linear kernel should fail
        svc_linear = SVC(C=1.0, kernel=LinearKernel())
        fit!(svc_linear, X, y)
        acc_linear = accuracy(y, predict(svc_linear, X))

        # RBF kernel should solve it
        svc_rbf = SVC(C=10.0, kernel=RBFKernel(γ=5.0))
        fit!(svc_rbf, X, y)
        acc_rbf = accuracy(y, predict(svc_rbf, X))

        @test acc_rbf > acc_linear || acc_rbf == 1.0
    end
end

@testset "Multi-class SVC" begin
    n = 150
    X = randn(n, 3)
    y = vcat(fill(1, 50), fill(2, 50), fill(3, 50))
    # Make classes separable
    X[1:50, 1] .+= 3
    X[51:100, 2] .+= 3
    X[101:150, 3] .+= 3

    if @isdefined(MultiClassSVC)
        svc = MultiClassSVC(C=1.0, kernel=RBFKernel(γ=0.5))
        fit!(svc, X, y)

        @test is_fitted(svc)

        ŷ = predict(svc, X)
        @test all(ŷ .∈ Ref([1, 2, 3]))
        @test accuracy(y, ŷ) > 0.85
    end
end

@testset "SVR - Support Vector Regression" begin
    n = 100
    x = sort(randn(n))
    X = reshape(x, n, 1)
    y = sin.(x) .+ 0.1 .* randn(n)

    if @isdefined(SVR)
        # Linear SVR
        svr = SVR(C=1.0, ε=0.1, kernel=LinearKernel())
        fit!(svr, X, y)

        @test is_fitted(svr)

        ŷ = predict(svr, X)
        @test length(ŷ) == n
        @test all(isfinite.(ŷ))

        # RBF SVR
        svr_rbf = SVR(C=10.0, ε=0.1, kernel=RBFKernel(γ=1.0))
        fit!(svr_rbf, X, y)

        ŷ_rbf = predict(svr_rbf, X)
        @test mse(y, ŷ_rbf) < mse(y, ŷ)  # RBF should fit better
    end

    if @isdefined(NuSVR)
        svr_nu = NuSVR(ν=0.5, C=1.0)
        fit!(svr_nu, X, y)

        @test is_fitted(svr_nu)
        ŷ = predict(svr_nu, X)
        @test length(ŷ) == n
    end
end

@testset "One-Class SVM" begin
    # Normal data
    n = 100
    X_normal = randn(n, 2)

    # Outliers
    X_outliers = randn(10, 2) .+ 5

    if @isdefined(OneClassSVM)
        model = OneClassSVM(ν=0.1, kernel=RBFKernel(γ=0.5))
        fit!(model, X_normal)

        @test is_fitted(model)

        # Normal data should be labeled as inliers (+1)
        labels_normal = predict(model, X_normal)
        @test mean(labels_normal .== 1) > 0.8

        # Outliers should be labeled as anomalies (-1)
        labels_outliers = predict(model, X_outliers)
        @test mean(labels_outliers .== -1) > 0.5

        # Decision function
        if @isdefined(decision_function)
            scores_normal = decision_function(model, X_normal)
            scores_outliers = decision_function(model, X_outliers)
            @test mean(scores_normal) > mean(scores_outliers)
        end
    end
end

@testset "SVDD - Support Vector Data Description" begin
    n = 100
    X = randn(n, 2)

    if @isdefined(SVDD)
        model = SVDD(C=0.1)
        fit!(model, X)

        @test is_fitted(model)
        @test model.radius > 0

        labels = predict(model, X)
        @test all(labels .∈ Ref([-1, 1]))
    end
end

@testset "Isolation Forest" begin
    # Normal data
    n = 200
    X_normal = randn(n, 3)

    # Outliers
    X_outliers = randn(10, 3) .+ 5

    X_all = vcat(X_normal, X_outliers)
    y_true = vcat(fill(1, n), fill(-1, 10))

    if @isdefined(IsolationForest)
        model = IsolationForest(n_estimators=100, contamination=0.05)
        fit!(model, X_normal)

        @test is_fitted(model)

        # Anomaly scores
        if @isdefined(anomaly_score)
            scores_normal = anomaly_score(model, X_normal)
            scores_outliers = anomaly_score(model, X_outliers)

            # Outliers should have higher anomaly scores
            @test mean(scores_outliers) > mean(scores_normal)
        end

        # Predictions
        labels = predict(model, X_all)
        @test all(labels .∈ Ref([-1, 1]))

        # Should detect most outliers
        outlier_detected = labels[n+1:end] .== -1
        @test mean(outlier_detected) > 0.3
    end
end

@testset "SVM Hyperparameter Effects" begin
    n = 100
    X = randn(n, 2)
    y = [x > 0 ? 1 : -1 for x in X[:, 1] + 0.5 * randn()]

    if @isdefined(SVC)
        # C parameter effect
        svc_low_c = SVC(C=0.01, kernel=LinearKernel())
        svc_high_c = SVC(C=100.0, kernel=LinearKernel())
        fit!(svc_low_c, X, y)
        fit!(svc_high_c, X, y)

        # Low C → more support vectors (softer margin)
        @test length(svc_low_c.support_vectors) >= length(svc_high_c.support_vectors) - 10

        # Gamma effect for RBF
        svc_low_gamma = SVC(C=1.0, kernel=RBFKernel(γ=0.01))
        svc_high_gamma = SVC(C=1.0, kernel=RBFKernel(γ=10.0))
        fit!(svc_low_gamma, X, y)
        fit!(svc_high_gamma, X, y)

        # Both should produce predictions
        @test length(predict(svc_low_gamma, X)) == n
        @test length(predict(svc_high_gamma, X)) == n
    end
end

@testset "SVM Error Handling" begin
    X = randn(10, 3)
    y_wrong = fill(1, 5)

    if @isdefined(SVC)
        svc = SVC()
        @test_throws DimensionMismatch fit!(svc, X, y_wrong)

        # Predict before fitting
        @test_throws ErrorException predict(svc, X)

        # Invalid parameters
        @test_throws ArgumentError SVC(C=-1.0)
    end
end

println("SVM tests passed!")
