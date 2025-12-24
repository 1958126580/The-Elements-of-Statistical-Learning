# ==============================================================================
# Tests for Neural Networks (Chapter 11)
# ==============================================================================

using Test
using Random
using Statistics
using LinearAlgebra

# Include source files
include("../src/core/types.jl")
include("../src/core/utils.jl")
include("../src/core/metrics.jl")
include("../src/neural_networks/feedforward.jl")
include("../src/neural_networks/optimizers.jl")
include("../src/neural_networks/regularization.jl")
include("../src/neural_networks/rbf_networks.jl")
include("../src/neural_networks/projection_pursuit.jl")

Random.seed!(42)

@testset "Activation Functions" begin
    x = [-2.0, -1.0, 0.0, 1.0, 2.0]

    # Sigmoid
    if @isdefined(SigmoidActivation)
        σ = SigmoidActivation()
        y = activate(σ, x)
        @test all(0 .< y .< 1)
        @test activate(σ, [0.0])[1] ≈ 0.5

        # Derivative
        dy = derivative(σ, x, y)
        @test all(dy .> 0)
        @test maximum(dy) ≈ 0.25 atol=0.01  # Max at x=0
    end

    # Tanh
    if @isdefined(TanhActivation)
        tanh_act = TanhActivation()
        y = activate(tanh_act, x)
        @test all(-1 .< y .< 1)
        @test activate(tanh_act, [0.0])[1] ≈ 0.0 atol=1e-10
    end

    # ReLU
    if @isdefined(ReLUActivation)
        relu = ReLUActivation()
        y = activate(relu, x)
        @test y[1] == 0.0  # Negative input
        @test y[end] == 2.0  # Positive input
        @test y[3] == 0.0  # Zero input
    end

    # Softmax
    if @isdefined(SoftmaxActivation)
        softmax = SoftmaxActivation()
        logits = [1.0, 2.0, 3.0]
        probs = activate(softmax, logits)
        @test all(probs .> 0)
        @test sum(probs) ≈ 1.0

        # Numerical stability
        large_logits = [1000.0, 1001.0, 1002.0]
        probs_large = activate(softmax, large_logits)
        @test all(isfinite.(probs_large))
        @test sum(probs_large) ≈ 1.0
    end
end

@testset "Dense Layer" begin
    if @isdefined(DenseLayer)
        layer = DenseLayer(10, 5, SigmoidActivation())
        @test size(layer.weights) == (5, 10)
        @test length(layer.bias) == 5

        # Forward pass
        x = randn(3, 10)  # Batch of 3
        y = forward(layer, x)
        @test size(y) == (3, 5)
        @test all(0 .< y .< 1)  # Sigmoid output
    end
end

@testset "Neural Network - Regression" begin
    n = 100
    X = randn(n, 5)
    y = X[:, 1] .+ 0.5 .* X[:, 2] .+ 0.1 .* randn(n)

    if @isdefined(NeuralNetwork)
        # Simple network
        nn = NeuralNetwork(
            layers=[10, 5],
            activations=[:tanh, :tanh],
            task=:regression
        )
        fit!(nn, X, y; epochs=100, learning_rate=0.01)

        @test is_fitted(nn)

        ŷ = predict(nn, X)
        @test length(ŷ) == n
        @test all(isfinite.(ŷ))

        # Should fit better than baseline
        @test mse(y, ŷ) < var(y)
    end

    if @isdefined(mlp_regressor)
        model = mlp_regressor(hidden_layers=[10, 5])
        fit!(model, X, y; epochs=50)

        @test is_fitted(model)
        ŷ = predict(model, X)
        @test length(ŷ) == n
    end
end

@testset "Neural Network - Classification" begin
    n = 150
    X = randn(n, 4)
    y = [
        if X[i, 1] > 0.5 1
        elseif X[i, 2] > 0 2
        else 3
        end
        for i in 1:n
    ]

    if @isdefined(NeuralNetwork)
        nn = NeuralNetwork(
            layers=[10, 5],
            activations=[:relu, :relu],
            task=:classification
        )
        fit!(nn, X, y; epochs=100)

        @test is_fitted(nn)

        ŷ = predict(nn, X)
        @test length(ŷ) == n
        @test all(ŷ .∈ Ref([1, 2, 3]))

        # Probabilities
        probs = predict_proba(nn, X)
        @test size(probs) == (n, 3)
        @test all(sum(probs, dims=2) .≈ 1.0)
    end

    if @isdefined(mlp_classifier)
        model = mlp_classifier(hidden_layers=[8])
        fit!(model, X, y; epochs=50)

        ŷ = predict(model, X)
        @test all(ŷ .∈ Ref([1, 2, 3]))
    end
end

@testset "Optimizers" begin
    if @isdefined(SGD)
        opt = SGD(learning_rate=0.01, momentum=0.9)
        @test opt.learning_rate == 0.01
        @test opt.momentum == 0.9
    end

    if @isdefined(Adam)
        opt = Adam(learning_rate=0.001, β1=0.9, β2=0.999)
        @test opt.learning_rate == 0.001

        # Test update step
        grad = randn(10, 5)
        W = randn(10, 5)
        W_new = update!(opt, W, grad)
        @test size(W_new) == (10, 5)
        @test W_new != W  # Weights should change
    end

    if @isdefined(RMSprop)
        opt = RMSprop(learning_rate=0.01)
        @test opt.learning_rate == 0.01
    end

    if @isdefined(AdamW)
        opt = AdamW(learning_rate=0.001, weight_decay=0.01)
        @test opt.weight_decay == 0.01
    end
end

@testset "Regularization" begin
    if @isdefined(Dropout)
        dropout = Dropout(p=0.5)

        x = ones(100, 10)
        y_train = forward(dropout, x; training=true)
        y_test = forward(dropout, x; training=false)

        # During training, some values should be zero
        @test sum(y_train .== 0) > 0

        # During testing, no dropout
        @test all(y_test .== 1.0)
    end

    if @isdefined(BatchNormalization)
        bn = BatchNormalization(10)

        x = randn(32, 10)  # Batch of 32
        y = forward(bn, x; training=true)

        @test size(y) == (32, 10)
        # After batch norm, should have mean ≈ 0, std ≈ 1
        @test all(abs.(mean(y, dims=1)) .< 0.5)
    end

    if @isdefined(EarlyStopping)
        es = EarlyStopping(patience=5, min_delta=0.001)
        @test es.patience == 5

        # Simulate training
        @test !should_stop(es, 1.0)  # First call
        @test !should_stop(es, 0.9)  # Improving
        for _ in 1:6
            should_stop(es, 0.89)  # Not improving
        end
        @test should_stop(es, 0.89)  # Should stop now
    end
end

@testset "RBF Networks" begin
    n = 100
    X = randn(n, 3)
    y = sin.(X[:, 1]) .+ 0.1 .* randn(n)

    if @isdefined(RBFNetwork)
        model = RBFNetwork(n_centers=10, σ=1.0)
        fit!(model, X, y)

        @test is_fitted(model)
        @test size(model.centers) == (10, 3)

        ŷ = predict(model, X)
        @test length(ŷ) == n
        @test mse(y, ŷ) < var(y)

        # Classification
        y_class = [x > 0 ? 1 : 0 for x in X[:, 1]]

        if @isdefined(RBFNetworkClassifier)
            clf = RBFNetworkClassifier(n_centers=10)
            fit!(clf, X, y_class)

            ŷ_class = predict(clf, X)
            @test all(ŷ_class .∈ Ref([0, 1]))
        end
    end
end

@testset "Projection Pursuit Regression" begin
    n = 100
    X = randn(n, 4)
    y = sin.(X[:, 1]) .+ cos.(X[:, 2]) .+ 0.1 .* randn(n)

    if @isdefined(ProjectionPursuitRegression)
        model = ProjectionPursuitRegression(n_terms=3)
        fit!(model, X, y)

        @test is_fitted(model)
        @test length(model.directions) == 3
        @test length(model.ridge_functions) == 3

        ŷ = predict(model, X)
        @test length(ŷ) == n
        @test mse(y, ŷ) < var(y)

        # Term importance
        if @isdefined(ppr_term_importance)
            importance = ppr_term_importance(model, X, y)
            @test length(importance) == 3
            @test all(importance .>= 0)
        end
    end
end

@testset "Learning Rate Schedulers" begin
    if @isdefined(StepDecay)
        scheduler = StepDecay(initial_lr=0.1, decay_rate=0.5, step_size=10)
        @test get_lr(scheduler, 1) ≈ 0.1
        @test get_lr(scheduler, 10) ≈ 0.1
        @test get_lr(scheduler, 11) ≈ 0.05
        @test get_lr(scheduler, 21) ≈ 0.025
    end

    if @isdefined(CosineAnnealing)
        scheduler = CosineAnnealing(initial_lr=0.1, T_max=100)
        @test get_lr(scheduler, 1) ≈ 0.1
        @test get_lr(scheduler, 50) < 0.1  # Decayed
        @test get_lr(scheduler, 100) ≈ 0.0 atol=0.01  # Near minimum
    end
end

@testset "Neural Network Error Handling" begin
    if @isdefined(NeuralNetwork)
        # Mismatched dimensions
        X = randn(10, 5)
        y_wrong = randn(8)

        nn = NeuralNetwork(layers=[10], task=:regression)
        @test_throws DimensionMismatch fit!(nn, X, y_wrong)

        # Invalid architecture
        @test_throws ArgumentError NeuralNetwork(layers=[], task=:regression)
    end
end

println("Neural network tests passed!")
