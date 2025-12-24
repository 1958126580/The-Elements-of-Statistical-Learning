# ==============================================================================
# Neural Network Optimizers (ESL Section 11.7)
# ==============================================================================
#
# Optimization algorithms for training neural networks.
#
# Reference: ESL Section 11.7 - Issues in Training Neural Networks
# ==============================================================================

"""
    AbstractOptimizer

Abstract type for optimization algorithms.
"""
abstract type AbstractOptimizer end

"""
    SGD <: AbstractOptimizer

Stochastic Gradient Descent.

From ESL Section 11.4: Basic gradient descent with optional momentum:
    v_t = μ * v_{t-1} - η * ∇L(θ)
    θ_t = θ_{t-1} + v_t

# Fields
- `learning_rate`: Step size (η)
- `momentum`: Momentum coefficient (μ)
- `nesterov`: Use Nesterov momentum
"""
mutable struct SGD <: AbstractOptimizer
    learning_rate::Float64
    momentum::Float64
    nesterov::Bool
    velocity::Dict{Symbol, Array{Float64}}

    function SGD(; learning_rate::Float64=0.01, momentum::Float64=0.0,
                nesterov::Bool=false)
        new(learning_rate, momentum, nesterov, Dict{Symbol, Array{Float64}}())
    end
end

function step!(opt::SGD, param::Symbol, θ::Array{Float64}, ∇::Array{Float64})
    if !haskey(opt.velocity, param)
        opt.velocity[param] = zeros(size(θ))
    end

    v = opt.velocity[param]

    if opt.nesterov
        # Nesterov momentum: look ahead before computing gradient
        v_prev = copy(v)
        v .= opt.momentum .* v .- opt.learning_rate .* ∇
        θ .+= -opt.momentum .* v_prev .+ (1 + opt.momentum) .* v
    else
        v .= opt.momentum .* v .- opt.learning_rate .* ∇
        θ .+= v
    end

    return θ
end

"""
    AdaGrad <: AbstractOptimizer

AdaGrad optimizer (Duchi et al., 2011).

Adapts learning rate for each parameter based on historical gradients:
    G_t = G_{t-1} + ∇²
    θ_t = θ_{t-1} - η/√(G_t + ε) * ∇

Good for sparse features but learning rate can become too small.
"""
mutable struct AdaGrad <: AbstractOptimizer
    learning_rate::Float64
    ε::Float64
    G::Dict{Symbol, Array{Float64}}

    function AdaGrad(; learning_rate::Float64=0.01, ε::Float64=1e-8)
        new(learning_rate, ε, Dict{Symbol, Array{Float64}}())
    end
end

function step!(opt::AdaGrad, param::Symbol, θ::Array{Float64}, ∇::Array{Float64})
    if !haskey(opt.G, param)
        opt.G[param] = zeros(size(θ))
    end

    G = opt.G[param]
    G .+= ∇.^2

    θ .-= opt.learning_rate .* ∇ ./ (sqrt.(G) .+ opt.ε)

    return θ
end

"""
    RMSprop <: AbstractOptimizer

RMSprop optimizer (Hinton, 2012).

Uses exponential moving average of squared gradients:
    E[∇²]_t = ρ * E[∇²]_{t-1} + (1-ρ) * ∇²
    θ_t = θ_{t-1} - η/√(E[∇²]_t + ε) * ∇

Fixes AdaGrad's diminishing learning rate problem.
"""
mutable struct RMSprop <: AbstractOptimizer
    learning_rate::Float64
    ρ::Float64
    ε::Float64
    E_g2::Dict{Symbol, Array{Float64}}

    function RMSprop(; learning_rate::Float64=0.001, ρ::Float64=0.9,
                    ε::Float64=1e-8)
        new(learning_rate, ρ, ε, Dict{Symbol, Array{Float64}}())
    end
end

function step!(opt::RMSprop, param::Symbol, θ::Array{Float64}, ∇::Array{Float64})
    if !haskey(opt.E_g2, param)
        opt.E_g2[param] = zeros(size(θ))
    end

    E_g2 = opt.E_g2[param]
    E_g2 .= opt.ρ .* E_g2 .+ (1 - opt.ρ) .* ∇.^2

    θ .-= opt.learning_rate .* ∇ ./ (sqrt.(E_g2) .+ opt.ε)

    return θ
end

"""
    Adam <: AbstractOptimizer

Adam optimizer (Kingma & Ba, 2015).

Combines momentum with adaptive learning rates:
    m_t = β₁ * m_{t-1} + (1-β₁) * ∇
    v_t = β₂ * v_{t-1} + (1-β₂) * ∇²
    m̂_t = m_t / (1 - β₁^t)
    v̂_t = v_t / (1 - β₂^t)
    θ_t = θ_{t-1} - η * m̂_t / (√v̂_t + ε)

The de facto standard optimizer for deep learning.
"""
mutable struct Adam <: AbstractOptimizer
    learning_rate::Float64
    β₁::Float64
    β₂::Float64
    ε::Float64
    t::Int
    m::Dict{Symbol, Array{Float64}}
    v::Dict{Symbol, Array{Float64}}

    function Adam(; learning_rate::Float64=0.001, β₁::Float64=0.9,
                 β₂::Float64=0.999, ε::Float64=1e-8)
        new(learning_rate, β₁, β₂, ε, 0,
            Dict{Symbol, Array{Float64}}(),
            Dict{Symbol, Array{Float64}}())
    end
end

function step!(opt::Adam, param::Symbol, θ::Array{Float64}, ∇::Array{Float64})
    if !haskey(opt.m, param)
        opt.m[param] = zeros(size(θ))
        opt.v[param] = zeros(size(θ))
    end

    opt.t += 1

    m = opt.m[param]
    v = opt.v[param]

    m .= opt.β₁ .* m .+ (1 - opt.β₁) .* ∇
    v .= opt.β₂ .* v .+ (1 - opt.β₂) .* ∇.^2

    # Bias correction
    m_hat = m ./ (1 - opt.β₁^opt.t)
    v_hat = v ./ (1 - opt.β₂^opt.t)

    θ .-= opt.learning_rate .* m_hat ./ (sqrt.(v_hat) .+ opt.ε)

    return θ
end

"""
    AdamW <: AbstractOptimizer

AdamW optimizer (Loshchilov & Hutter, 2019).

Adam with decoupled weight decay:
    θ_t = θ_{t-1} - η * (m̂_t / (√v̂_t + ε) + λ * θ_{t-1})

Proper weight decay rather than L2 regularization.
"""
mutable struct AdamW <: AbstractOptimizer
    learning_rate::Float64
    β₁::Float64
    β₂::Float64
    ε::Float64
    weight_decay::Float64
    t::Int
    m::Dict{Symbol, Array{Float64}}
    v::Dict{Symbol, Array{Float64}}

    function AdamW(; learning_rate::Float64=0.001, β₁::Float64=0.9,
                  β₂::Float64=0.999, ε::Float64=1e-8, weight_decay::Float64=0.01)
        new(learning_rate, β₁, β₂, ε, weight_decay, 0,
            Dict{Symbol, Array{Float64}}(),
            Dict{Symbol, Array{Float64}}())
    end
end

function step!(opt::AdamW, param::Symbol, θ::Array{Float64}, ∇::Array{Float64})
    if !haskey(opt.m, param)
        opt.m[param] = zeros(size(θ))
        opt.v[param] = zeros(size(θ))
    end

    opt.t += 1

    m = opt.m[param]
    v = opt.v[param]

    m .= opt.β₁ .* m .+ (1 - opt.β₁) .* ∇
    v .= opt.β₂ .* v .+ (1 - opt.β₂) .* ∇.^2

    m_hat = m ./ (1 - opt.β₁^opt.t)
    v_hat = v ./ (1 - opt.β₂^opt.t)

    # Adam update + decoupled weight decay
    θ .-= opt.learning_rate .* (m_hat ./ (sqrt.(v_hat) .+ opt.ε) .+
                                opt.weight_decay .* θ)

    return θ
end

"""
    LBFGS <: AbstractOptimizer

Limited-memory BFGS optimizer.

A quasi-Newton method that approximates the inverse Hessian.
More efficient for small to medium networks when memory allows.

From ESL Section 11.7: Second-order methods can converge faster
but require more computation per step.
"""
mutable struct LBFGS <: AbstractOptimizer
    m::Int  # History size
    history::Vector{Tuple{Vector{Float64}, Vector{Float64}}}
    prev_θ::Union{Nothing, Vector{Float64}}
    prev_∇::Union{Nothing, Vector{Float64}}

    function LBFGS(; m::Int=10)
        new(m, Tuple{Vector{Float64}, Vector{Float64}}[], nothing, nothing)
    end
end

function step!(opt::LBFGS, θ::Vector{Float64}, ∇::Vector{Float64})
    if opt.prev_θ !== nothing && opt.prev_∇ !== nothing
        s = θ .- opt.prev_θ
        y = ∇ .- opt.prev_∇

        if dot(s, y) > 1e-10
            push!(opt.history, (s, y))
            if length(opt.history) > opt.m
                popfirst!(opt.history)
            end
        end
    end

    # Two-loop recursion to compute search direction
    q = copy(∇)
    α = zeros(length(opt.history))
    ρ = zeros(length(opt.history))

    for i in length(opt.history):-1:1
        s, y = opt.history[i]
        ρ[i] = 1.0 / dot(y, s)
        α[i] = ρ[i] * dot(s, q)
        q .-= α[i] .* y
    end

    # Initial Hessian approximation
    if !isempty(opt.history)
        s, y = opt.history[end]
        γ = dot(s, y) / dot(y, y)
        r = γ .* q
    else
        r = copy(q)
    end

    for i in 1:length(opt.history)
        s, y = opt.history[i]
        β = ρ[i] * dot(y, r)
        r .+= (α[i] - β) .* s
    end

    # Line search (simple backtracking)
    α_step = 1.0
    θ .-= α_step .* r

    opt.prev_θ = copy(θ)
    opt.prev_∇ = copy(∇)

    return θ
end

"""
    LearningRateScheduler

Learning rate scheduling strategies.
"""
abstract type LearningRateScheduler end

"""
    StepDecay <: LearningRateScheduler

Step decay: reduce learning rate by factor every N epochs.
"""
struct StepDecay <: LearningRateScheduler
    initial_lr::Float64
    drop_factor::Float64
    drop_every::Int
end

function get_lr(sched::StepDecay, epoch::Int)
    return sched.initial_lr * sched.drop_factor^floor(epoch / sched.drop_every)
end

"""
    ExponentialDecay <: LearningRateScheduler

Exponential decay: lr_t = lr_0 * exp(-k*t)
"""
struct ExponentialDecay <: LearningRateScheduler
    initial_lr::Float64
    decay_rate::Float64
end

function get_lr(sched::ExponentialDecay, epoch::Int)
    return sched.initial_lr * exp(-sched.decay_rate * epoch)
end

"""
    CosineAnnealing <: LearningRateScheduler

Cosine annealing: warm restarts with cosine schedule.
"""
struct CosineAnnealing <: LearningRateScheduler
    initial_lr::Float64
    T_max::Int
    eta_min::Float64

    CosineAnnealing(initial_lr, T_max; eta_min=0.0) =
        new(initial_lr, T_max, eta_min)
end

function get_lr(sched::CosineAnnealing, epoch::Int)
    return sched.eta_min + (sched.initial_lr - sched.eta_min) *
           (1 + cos(π * (epoch % sched.T_max) / sched.T_max)) / 2
end

"""
    OneCycleLR <: LearningRateScheduler

One-cycle learning rate policy (Smith, 2018).

Increases LR, then decreases in a single cycle for fast convergence.
"""
struct OneCycleLR <: LearningRateScheduler
    max_lr::Float64
    total_epochs::Int
    pct_start::Float64
    div_factor::Float64
    final_div_factor::Float64

    function OneCycleLR(max_lr, total_epochs;
                       pct_start=0.3, div_factor=25.0, final_div_factor=10000.0)
        new(max_lr, total_epochs, pct_start, div_factor, final_div_factor)
    end
end

function get_lr(sched::OneCycleLR, epoch::Int)
    initial_lr = sched.max_lr / sched.div_factor
    final_lr = sched.max_lr / sched.final_div_factor
    peak_epoch = floor(Int, sched.pct_start * sched.total_epochs)

    if epoch <= peak_epoch
        # Increase phase
        return initial_lr + (sched.max_lr - initial_lr) * epoch / peak_epoch
    else
        # Decrease phase
        progress = (epoch - peak_epoch) / (sched.total_epochs - peak_epoch)
        return sched.max_lr - (sched.max_lr - final_lr) * progress
    end
end

"""
    WarmupScheduler <: LearningRateScheduler

Learning rate warmup followed by another scheduler.
"""
struct WarmupScheduler <: LearningRateScheduler
    warmup_epochs::Int
    warmup_start_lr::Float64
    base_scheduler::LearningRateScheduler
end

function get_lr(sched::WarmupScheduler, epoch::Int)
    if epoch <= sched.warmup_epochs
        base_lr = get_lr(sched.base_scheduler, 1)
        return sched.warmup_start_lr +
               (base_lr - sched.warmup_start_lr) * epoch / sched.warmup_epochs
    else
        return get_lr(sched.base_scheduler, epoch - sched.warmup_epochs)
    end
end

"""
    train_with_optimizer!(model::NeuralNetwork, X, y; optimizer, scheduler, ...)

Train neural network with specified optimizer and learning rate scheduler.
"""
function train_with_optimizer!(model::NeuralNetwork,
                              X::AbstractMatrix{<:Real}, y::AbstractVector;
                              optimizer::AbstractOptimizer=Adam(),
                              scheduler::Union{Nothing, LearningRateScheduler}=nothing,
                              epochs::Int=100, batch_size::Int=32,
                              verbose::Bool=false,
                              rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    X_f = Float64.(X)

    # Format target
    if model.task == :classification
        model.classes = sort(unique(y))
        n_classes = length(model.classes)
        y_mat = zeros(n, n_classes)
        for (i, yi) in enumerate(y)
            class_idx = findfirst(model.classes .== yi)
            y_mat[i, class_idx] = 1.0
        end
    else
        y_mat = reshape(Float64.(y), n, 1)
    end

    model.training_loss = Float64[]

    for epoch in 1:epochs
        # Get current learning rate
        if scheduler !== nothing
            current_lr = get_lr(scheduler, epoch)
            if isa(optimizer, SGD)
                optimizer.learning_rate = current_lr
            elseif isa(optimizer, Adam) || isa(optimizer, AdamW)
                optimizer.learning_rate = current_lr
            elseif isa(optimizer, RMSprop)
                optimizer.learning_rate = current_lr
            end
        end

        perm = randperm(rng, n)
        epoch_loss = 0.0
        n_batches = 0

        for batch_start in 1:batch_size:n
            batch_end = min(batch_start + batch_size - 1, n)
            batch_idx = perm[batch_start:batch_end]

            X_batch = X_f[batch_idx, :]
            y_batch = y_mat[batch_idx, :]

            # Forward and backward
            output = forward(model, X_batch)
            epoch_loss += compute_loss(model, output, y_batch)
            n_batches += 1

            backward!(model, X_batch, y_batch)

            # Update weights using optimizer
            for (i, layer) in enumerate(model.layers)
                W_sym = Symbol("W_$i")
                b_sym = Symbol("b_$i")

                step!(optimizer, W_sym, layer.W, layer.dW)
                step!(optimizer, b_sym, layer.b, layer.db)
            end
        end

        push!(model.training_loss, epoch_loss / n_batches)

        if verbose && epoch % 10 == 0
            lr_str = scheduler !== nothing ? ", lr=$(round(current_lr, digits=6))" : ""
            println("Epoch $epoch: loss=$(round(model.training_loss[end], digits=6))$lr_str")
        end
    end

    model.fitted = true
    return model
end

export AbstractOptimizer, SGD, AdaGrad, RMSprop, Adam, AdamW, LBFGS
export LearningRateScheduler, StepDecay, ExponentialDecay
export CosineAnnealing, OneCycleLR, WarmupScheduler
export get_lr, step!, train_with_optimizer!
