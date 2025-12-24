# ==============================================================================
# Neural Network Regularization (ESL Section 11.5)
# ==============================================================================
#
# Regularization techniques for neural networks to prevent overfitting.
#
# Reference: ESL Section 11.5 - Regularization
# ==============================================================================

"""
    AbstractRegularizer

Abstract type for regularization methods.
"""
abstract type AbstractRegularizer end

"""
    L2Regularizer <: AbstractRegularizer

L2 weight regularization (weight decay).

From ESL Section 11.5: Adding penalty λ∑w² to the loss function is
equivalent to Bayesian prior N(0, 1/λ) on weights.

This keeps weights small and prevents overfitting.
"""
struct L2Regularizer <: AbstractRegularizer
    λ::Float64

    L2Regularizer(λ::Float64=0.01) = new(λ)
end

function penalty(reg::L2Regularizer, model::NeuralNetwork)
    total = 0.0
    for layer in model.layers
        total += sum(layer.W.^2)
    end
    return 0.5 * reg.λ * total
end

function gradient_penalty!(reg::L2Regularizer, layer::DenseLayer)
    layer.dW .+= reg.λ .* layer.W
end

"""
    L1Regularizer <: AbstractRegularizer

L1 weight regularization (sparsity-inducing).

Encourages sparse weights, effectively performing feature selection.
"""
struct L1Regularizer <: AbstractRegularizer
    λ::Float64

    L1Regularizer(λ::Float64=0.01) = new(λ)
end

function penalty(reg::L1Regularizer, model::NeuralNetwork)
    total = 0.0
    for layer in model.layers
        total += sum(abs.(layer.W))
    end
    return reg.λ * total
end

function gradient_penalty!(reg::L1Regularizer, layer::DenseLayer)
    layer.dW .+= reg.λ .* sign.(layer.W)
end

"""
    ElasticNetRegularizer <: AbstractRegularizer

Elastic net regularization (combination of L1 and L2).
"""
struct ElasticNetRegularizer <: AbstractRegularizer
    λ₁::Float64
    λ₂::Float64

    ElasticNetRegularizer(λ₁::Float64=0.01, λ₂::Float64=0.01) = new(λ₁, λ₂)
end

function penalty(reg::ElasticNetRegularizer, model::NeuralNetwork)
    l1 = 0.0
    l2 = 0.0
    for layer in model.layers
        l1 += sum(abs.(layer.W))
        l2 += sum(layer.W.^2)
    end
    return reg.λ₁ * l1 + 0.5 * reg.λ₂ * l2
end

function gradient_penalty!(reg::ElasticNetRegularizer, layer::DenseLayer)
    layer.dW .+= reg.λ₁ .* sign.(layer.W) .+ reg.λ₂ .* layer.W
end

"""
    DropoutRegularizer

Dropout regularization configuration.

From ESL Section 11.5.1: Dropout randomly zeros out units during training,
preventing units from co-adapting.

# Fields
- `rate`: Probability of dropping each unit (typically 0.2-0.5)
"""
struct DropoutRegularizer <: AbstractRegularizer
    rate::Float64

    function DropoutRegularizer(rate::Float64=0.5)
        0 < rate < 1 || throw(ArgumentError("rate must be in (0, 1)"))
        new(rate)
    end
end

"""
    apply_dropout(a::Matrix{Float64}, rate::Float64; training=true, rng)

Apply dropout to activations.
"""
function apply_dropout(a::Matrix{Float64}, rate::Float64;
                      training::Bool=true,
                      rng::AbstractRNG=Random.GLOBAL_RNG)
    if !training
        return a  # No dropout during inference
    end

    mask = rand(rng, size(a)...) .> rate
    return (a .* mask) ./ (1.0 - rate)  # Inverted dropout scaling
end

"""
    EarlyStopping

Early stopping regularization.

From ESL Section 11.5.2: Stop training when validation error starts
increasing. The number of iterations acts as a regularization parameter.
"""
mutable struct EarlyStopping <: AbstractRegularizer
    patience::Int
    min_delta::Float64
    best_loss::Float64
    wait::Int
    stopped::Bool
    best_weights::Any

    function EarlyStopping(; patience::Int=10, min_delta::Float64=0.0)
        new(patience, min_delta, Inf, 0, false, nothing)
    end
end

function check_early_stopping!(es::EarlyStopping, val_loss::Float64,
                               model::NeuralNetwork)
    if val_loss < es.best_loss - es.min_delta
        es.best_loss = val_loss
        es.wait = 0
        # Save best weights
        es.best_weights = deepcopy([(copy(l.W), copy(l.b)) for l in model.layers])
    else
        es.wait += 1
        if es.wait >= es.patience
            es.stopped = true
            # Restore best weights
            if es.best_weights !== nothing
                for (i, layer) in enumerate(model.layers)
                    layer.W = es.best_weights[i][1]
                    layer.b = es.best_weights[i][2]
                end
            end
        end
    end
    return es.stopped
end

"""
    BatchNormalization

Batch normalization layer.

Normalizes layer inputs to have zero mean and unit variance,
then applies learnable scale (γ) and shift (β).

Benefits:
- Faster training
- Acts as regularizer
- Reduces internal covariate shift
"""
mutable struct BatchNormalization
    γ::Vector{Float64}
    β::Vector{Float64}
    running_mean::Vector{Float64}
    running_var::Vector{Float64}
    momentum::Float64
    ε::Float64
    n_features::Int

    function BatchNormalization(n_features::Int; momentum::Float64=0.1,
                                ε::Float64=1e-5)
        new(ones(n_features), zeros(n_features),
            zeros(n_features), ones(n_features),
            momentum, ε, n_features)
    end
end

function forward(bn::BatchNormalization, X::Matrix{Float64};
                training::Bool=true)
    if training
        μ = vec(mean(X, dims=1))
        σ² = vec(var(X, dims=1))

        # Update running statistics
        bn.running_mean = (1 - bn.momentum) .* bn.running_mean .+ bn.momentum .* μ
        bn.running_var = (1 - bn.momentum) .* bn.running_var .+ bn.momentum .* σ²

        X_norm = (X .- μ') ./ sqrt.(σ²' .+ bn.ε)
    else
        X_norm = (X .- bn.running_mean') ./ sqrt.(bn.running_var' .+ bn.ε)
    end

    return X_norm .* bn.γ' .+ bn.β'
end

"""
    LayerNormalization

Layer normalization (Ba et al., 2016).

Normalizes across features instead of batch dimension.
Better for small batches and RNNs.
"""
mutable struct LayerNormalization
    γ::Vector{Float64}
    β::Vector{Float64}
    ε::Float64
    n_features::Int

    function LayerNormalization(n_features::Int; ε::Float64=1e-5)
        new(ones(n_features), zeros(n_features), ε, n_features)
    end
end

function forward(ln::LayerNormalization, X::Matrix{Float64})
    μ = mean(X, dims=2)
    σ² = var(X, dims=2)
    X_norm = (X .- μ) ./ sqrt.(σ² .+ ln.ε)
    return X_norm .* ln.γ' .+ ln.β'
end

"""
    GradientClipping

Gradient clipping for training stability.
"""
struct GradientClipping
    max_norm::Float64

    GradientClipping(max_norm::Float64=1.0) = new(max_norm)
end

function clip_gradients!(gc::GradientClipping, model::NeuralNetwork)
    # Compute global norm
    total_norm = 0.0
    for layer in model.layers
        total_norm += sum(layer.dW.^2) + sum(layer.db.^2)
    end
    total_norm = sqrt(total_norm)

    # Clip if necessary
    if total_norm > gc.max_norm
        scale = gc.max_norm / total_norm
        for layer in model.layers
            layer.dW .*= scale
            layer.db .*= scale
        end
    end

    return total_norm
end

"""
    train_with_regularization!(model::NeuralNetwork, X, y, X_val, y_val;
                              regularizer, early_stopping, ...)

Train neural network with comprehensive regularization.
"""
function train_with_regularization!(model::NeuralNetwork,
                                    X::AbstractMatrix{<:Real},
                                    y::AbstractVector,
                                    X_val::AbstractMatrix{<:Real},
                                    y_val::AbstractVector;
                                    regularizer::Union{Nothing, AbstractRegularizer}=nothing,
                                    early_stopping::Union{Nothing, EarlyStopping}=nothing,
                                    dropout_rate::Float64=0.0,
                                    gradient_clip::Union{Nothing, GradientClipping}=nothing,
                                    epochs::Int=100, learning_rate::Float64=0.01,
                                    batch_size::Int=32, verbose::Bool=false,
                                    rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    X_f = Float64.(X)
    X_val_f = Float64.(X_val)

    # Format targets
    if model.task == :classification
        model.classes = sort(unique(y))
        n_classes = length(model.classes)
        y_mat = zeros(n, n_classes)
        y_val_mat = zeros(length(y_val), n_classes)
        for (i, yi) in enumerate(y)
            class_idx = findfirst(model.classes .== yi)
            y_mat[i, class_idx] = 1.0
        end
        for (i, yi) in enumerate(y_val)
            class_idx = findfirst(model.classes .== yi)
            y_val_mat[i, class_idx] = 1.0
        end
    else
        y_mat = reshape(Float64.(y), n, 1)
        y_val_mat = reshape(Float64.(y_val), length(y_val), 1)
    end

    model.training_loss = Float64[]
    val_losses = Float64[]

    for epoch in 1:epochs
        perm = randperm(rng, n)
        epoch_loss = 0.0
        n_batches = 0

        for batch_start in 1:batch_size:n
            batch_end = min(batch_start + batch_size - 1, n)
            batch_idx = perm[batch_start:batch_end]

            X_batch = X_f[batch_idx, :]
            y_batch = y_mat[batch_idx, :]

            # Forward pass with dropout
            a = X_batch
            for (i, layer) in enumerate(model.layers)
                a = forward!(layer, a)
                if dropout_rate > 0 && i < length(model.layers)
                    layer.a = apply_dropout(layer.a, dropout_rate; rng=rng)
                end
            end

            loss = compute_loss(model, a, y_batch)
            if regularizer !== nothing
                loss += penalty(regularizer, model)
            end
            epoch_loss += loss
            n_batches += 1

            # Backward pass
            backward!(model, X_batch, y_batch)

            # Add regularization gradients
            if regularizer !== nothing
                for layer in model.layers
                    gradient_penalty!(regularizer, layer)
                end
            end

            # Gradient clipping
            if gradient_clip !== nothing
                clip_gradients!(gradient_clip, model)
            end

            # Update weights
            for layer in model.layers
                layer.W .-= learning_rate .* layer.dW
                layer.b .-= learning_rate .* layer.db
            end
        end

        push!(model.training_loss, epoch_loss / n_batches)

        # Validation loss
        val_output = forward(model, X_val_f)
        val_loss = compute_loss(model, val_output, y_val_mat)
        push!(val_losses, val_loss)

        if verbose && epoch % 10 == 0
            println("Epoch $epoch: train=$(round(model.training_loss[end], digits=4)), " *
                    "val=$(round(val_loss, digits=4))")
        end

        # Early stopping check
        if early_stopping !== nothing
            if check_early_stopping!(early_stopping, val_loss, model)
                if verbose
                    println("Early stopping at epoch $epoch")
                end
                break
            end
        end
    end

    model.fitted = true
    return (training_loss=model.training_loss, validation_loss=val_losses)
end

"""
    weight_initialization(n_in, n_out; method=:xavier)

Initialize weights for a layer.

# Methods
- `:xavier` (Glorot): Uniform from [-√(6/(n_in+n_out)), √(6/(n_in+n_out))]
- `:he`: Normal with std = √(2/n_in) (good for ReLU)
- `:lecun`: Normal with std = √(1/n_in)
"""
function weight_initialization(n_in::Int, n_out::Int;
                              method::Symbol=:xavier,
                              rng::AbstractRNG=Random.GLOBAL_RNG)
    if method == :xavier
        limit = sqrt(6.0 / (n_in + n_out))
        return (rand(rng, n_out, n_in) .- 0.5) .* 2 .* limit
    elseif method == :he
        std = sqrt(2.0 / n_in)
        return randn(rng, n_out, n_in) .* std
    elseif method == :lecun
        std = sqrt(1.0 / n_in)
        return randn(rng, n_out, n_in) .* std
    else
        throw(ArgumentError("Unknown initialization method: $method"))
    end
end

export AbstractRegularizer, L2Regularizer, L1Regularizer, ElasticNetRegularizer
export DropoutRegularizer, apply_dropout
export EarlyStopping, check_early_stopping!
export BatchNormalization, LayerNormalization
export GradientClipping, clip_gradients!
export train_with_regularization!, weight_initialization
