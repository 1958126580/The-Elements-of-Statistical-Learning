# ==============================================================================
# Independent Component Analysis (ESL Section 14.7)
# ==============================================================================
#
# ICA for blind source separation and feature extraction.
#
# Reference: ESL Section 14.7 - Independent Component Analysis
# ==============================================================================

"""
    FastICA

FastICA algorithm for Independent Component Analysis.

From ESL Section 14.7: ICA finds a linear transformation W such that
the components s = Wx are maximally independent.

# Model
    x = As  where  s = independent sources

ICA recovers the mixing matrix A (up to scaling and permutation).

# Algorithm (FastICA)
Uses fixed-point iteration to maximize non-Gaussianity:
    w ← E{xg(w'x)} - E{g'(w'x)}w
    w ← w / ||w||

where g is a nonlinear function (e.g., tanh).
"""
mutable struct FastICA
    n_components::Int
    algorithm::Symbol  # :parallel or :deflation
    whiten::Bool
    fun::Symbol  # :logcosh, :exp, :cube
    max_iter::Int
    tol::Float64

    components::Matrix{Float64}
    mixing::Matrix{Float64}
    mean::Vector{Float64}
    whitening_matrix::Matrix{Float64}
    fitted::Bool

    function FastICA(; n_components::Int=2, algorithm::Symbol=:parallel,
                    whiten::Bool=true, fun::Symbol=:logcosh,
                    max_iter::Int=200, tol::Float64=1e-4)
        algorithm ∈ [:parallel, :deflation] ||
            throw(ArgumentError("algorithm must be :parallel or :deflation"))
        fun ∈ [:logcosh, :exp, :cube] ||
            throw(ArgumentError("fun must be :logcosh, :exp, or :cube"))
        new(n_components, algorithm, whiten, fun, max_iter, tol,
            zeros(0, 0), zeros(0, 0), Float64[], zeros(0, 0), false)
    end
end

function fit!(model::FastICA, X::AbstractMatrix{<:Real};
             rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    X_f = Float64.(X)
    k = model.n_components

    # Center
    model.mean = vec(mean(X_f, dims=1))
    X_centered = X_f .- model.mean'

    # Whiten
    if model.whiten
        U, S, V = svd(X_centered)
        X_white = U[:, 1:k] * Diagonal(sqrt(n - 1) .* ones(k))
        model.whitening_matrix = Diagonal(1.0 ./ S[1:k]) * V[:, 1:k]' * sqrt(n - 1)
    else
        X_white = X_centered
        model.whitening_matrix = I(p)
    end

    # Initialize W randomly
    W = randn(rng, k, size(X_white, 2))

    # Orthogonalize
    W = _sym_decorrelation(W)

    if model.algorithm == :parallel
        W = _ica_parallel(X_white, W, model.fun, model.max_iter, model.tol)
    else
        W = _ica_deflation(X_white, W, model.fun, model.max_iter, model.tol)
    end

    model.components = W * model.whitening_matrix
    model.mixing = pinv(model.components)

    model.fitted = true
    return model
end

function _ica_parallel(X::Matrix{Float64}, W::Matrix{Float64},
                      fun::Symbol, max_iter::Int, tol::Float64)
    n = size(X, 1)

    for iter in 1:max_iter
        W_old = copy(W)

        # Compute G and g
        WX = W * X'  # k × n
        g, g_prime = _ica_g(WX, fun)

        # Update
        W_new = g * X / n - Diagonal(vec(mean(g_prime, dims=2))) * W

        # Decorrelate
        W = _sym_decorrelation(W_new)

        # Check convergence
        if maximum(abs.(abs.(diag(W * W_old')) .- 1)) < tol
            break
        end
    end

    return W
end

function _ica_deflation(X::Matrix{Float64}, W::Matrix{Float64},
                       fun::Symbol, max_iter::Int, tol::Float64)
    n = size(X, 1)
    k = size(W, 1)

    for p in 1:k
        wp = W[p, :]

        for iter in 1:max_iter
            wp_old = copy(wp)

            # Compute update
            wx = X * wp  # n vector
            g, g_prime = _ica_g(reshape(wx, 1, n), fun)

            wp_new = vec(mean(X .* g', dims=1)) - mean(g_prime) * wp

            # Orthogonalize with previous components
            if p > 1
                for j in 1:p-1
                    wp_new .-= dot(wp_new, W[j, :]) * W[j, :]
                end
            end

            # Normalize
            wp = wp_new / norm(wp_new)

            if abs(abs(dot(wp, wp_old)) - 1) < tol
                break
            end
        end

        W[p, :] = wp
    end

    return W
end

function _ica_g(u::AbstractMatrix, fun::Symbol)
    if fun == :logcosh
        g = tanh.(u)
        g_prime = 1.0 .- g.^2
    elseif fun == :exp
        exp_u = exp.(-u.^2 / 2)
        g = u .* exp_u
        g_prime = (1.0 .- u.^2) .* exp_u
    else  # :cube
        g = u.^3
        g_prime = 3 .* u.^2
    end
    return g, g_prime
end

function _sym_decorrelation(W::Matrix{Float64})
    # Symmetric decorrelation: W ← (WW')^(-1/2) W
    eigen_result = eigen(Symmetric(W * W'))
    D = Diagonal(1.0 ./ sqrt.(eigen_result.values))
    return eigen_result.vectors * D * eigen_result.vectors' * W
end

function transform(model::FastICA, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    X_f = Float64.(X_new)
    X_centered = X_f .- model.mean'
    return X_centered * model.components'
end

function inverse_transform(model::FastICA, S::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))
    return S * model.mixing' .+ model.mean'
end

"""
    NonlinearICA

Nonlinear ICA using neural network (simplified).

Extends ICA to nonlinear mixtures using invertible neural networks.
"""
mutable struct NonlinearICA
    n_components::Int
    hidden_dim::Int
    n_layers::Int
    max_iter::Int

    fitted::Bool

    function NonlinearICA(; n_components::Int=2, hidden_dim::Int=50,
                         n_layers::Int=3, max_iter::Int=100)
        new(n_components, hidden_dim, n_layers, max_iter, false)
    end
end

# Note: Full nonlinear ICA implementation requires normalizing flows
# This is a placeholder for the concept

"""
    MultidimensionalScaling

Classical Multidimensional Scaling (MDS).

From ESL Section 14.8: MDS finds low-dimensional representation
that preserves pairwise distances.

# Algorithm
1. Construct distance matrix D
2. Double-center: B = -½ H D² H where H = I - 11'/n
3. Eigendecompose B = VΛV'
4. Coordinates: X = V_k √Λ_k
"""
mutable struct MDS
    n_components::Int
    metric::Bool  # Classical (true) or non-metric (false)
    max_iter::Int

    embedding::Matrix{Float64}
    stress::Float64
    fitted::Bool

    function MDS(; n_components::Int=2, metric::Bool=true, max_iter::Int=300)
        new(n_components, metric, max_iter, zeros(0, 0), 0.0, false)
    end
end

function fit!(model::MDS, X::AbstractMatrix{<:Real})
    n, p = size(X)
    X_f = Float64.(X)

    # Compute distance matrix
    D = zeros(n, n)
    for i in 1:n
        for j in i+1:n
            D[i, j] = sqrt(sum((X_f[i, :] .- X_f[j, :]).^2))
            D[j, i] = D[i, j]
        end
    end

    model.embedding = _classical_mds(D, model.n_components)

    # Compute stress
    D_embed = zeros(n, n)
    for i in 1:n
        for j in i+1:n
            D_embed[i, j] = sqrt(sum((model.embedding[i, :] .- model.embedding[j, :]).^2))
            D_embed[j, i] = D_embed[i, j]
        end
    end
    model.stress = sqrt(sum((D .- D_embed).^2) / sum(D.^2))

    model.fitted = true
    return model
end

function fit!(model::MDS, D::AbstractMatrix{<:Real}; precomputed::Bool=true)
    if precomputed
        n = size(D, 1)
        model.embedding = _classical_mds(Float64.(D), model.n_components)
        model.fitted = true
        return model
    else
        return fit!(model, D)
    end
end

function _classical_mds(D::Matrix{Float64}, k::Int)
    n = size(D, 1)

    # Double centering
    D_sq = D.^2
    H = I(n) - ones(n, n) / n
    B = -0.5 * H * D_sq * H

    # Eigendecomposition
    B_sym = Symmetric(B)
    eigen_result = eigen(B_sym)

    # Sort by eigenvalue (descending)
    idx = sortperm(eigen_result.values, rev=true)
    eigenvalues = eigen_result.values[idx]
    eigenvectors = eigen_result.vectors[:, idx]

    # Take top k
    Λ = Diagonal(sqrt.(max.(eigenvalues[1:k], 0.0)))
    V = eigenvectors[:, 1:k]

    return V * Λ
end

"""
    TSNE

t-Distributed Stochastic Neighbor Embedding.

From ESL Section 14.9: t-SNE is a nonlinear dimensionality reduction
technique particularly well-suited for visualization.

# Algorithm
1. Convert distances to probabilities (Gaussian in high-D)
2. Initialize low-D representation
3. Minimize KL divergence using gradient descent
4. Low-D uses Student-t distribution (heavier tails)
"""
mutable struct TSNE
    n_components::Int
    perplexity::Float64
    learning_rate::Float64
    n_iter::Int
    early_exaggeration::Float64

    embedding::Matrix{Float64}
    kl_divergence::Float64
    fitted::Bool

    function TSNE(; n_components::Int=2, perplexity::Float64=30.0,
                 learning_rate::Float64=200.0, n_iter::Int=1000,
                 early_exaggeration::Float64=12.0)
        new(n_components, perplexity, learning_rate, n_iter,
            early_exaggeration, zeros(0, 0), 0.0, false)
    end
end

function fit!(model::TSNE, X::AbstractMatrix{<:Real};
             rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    X_f = Float64.(X)

    # Compute pairwise distances
    D = zeros(n, n)
    for i in 1:n
        for j in i+1:n
            D[i, j] = sum((X_f[i, :] .- X_f[j, :]).^2)
            D[j, i] = D[i, j]
        end
    end

    # Compute P (joint probabilities in high-D)
    P = _compute_joint_probabilities(D, model.perplexity)

    # Initialize Y randomly
    Y = 0.01 * randn(rng, n, model.n_components)

    # Gradient descent
    momentum = zeros(n, model.n_components)
    gains = ones(n, model.n_components)

    for iter in 1:model.n_iter
        # Compute Q (joint probabilities in low-D using t-distribution)
        Q = _compute_q_distribution(Y)

        # Early exaggeration
        if iter <= 250
            P_use = P * model.early_exaggeration
        else
            P_use = P
        end

        # Gradient
        grad = zeros(n, model.n_components)
        for i in 1:n
            for j in 1:n
                if i != j
                    factor = (P_use[i, j] - Q[i, j]) *
                            (1.0 / (1.0 + sum((Y[i, :] .- Y[j, :]).^2)))
                    grad[i, :] .+= 4 .* factor .* (Y[i, :] .- Y[j, :])
                end
            end
        end

        # Update with momentum
        for i in 1:n
            for d in 1:model.n_components
                if sign(grad[i, d]) != sign(momentum[i, d])
                    gains[i, d] = min(gains[i, d] + 0.2, 4.0)
                else
                    gains[i, d] = max(gains[i, d] * 0.8, 0.01)
                end
            end
        end

        mom = iter < 250 ? 0.5 : 0.8
        momentum = mom .* momentum .- model.learning_rate .* gains .* grad
        Y .+= momentum

        # Center
        Y .-= mean(Y, dims=1)
    end

    model.embedding = Y
    model.kl_divergence = sum(P .* log.(P ./ (_compute_q_distribution(Y) .+ 1e-12) .+ 1e-12))

    model.fitted = true
    return model
end

function _compute_joint_probabilities(D::Matrix{Float64}, perplexity::Float64)
    n = size(D, 1)
    P = zeros(n, n)
    target_entropy = log(perplexity)

    for i in 1:n
        # Binary search for σ
        σ_low, σ_high = 1e-20, 1e20
        σ = 1.0

        for iter in 1:50
            # Compute conditional probabilities
            p_i = exp.(-D[i, :] ./ (2 * σ^2))
            p_i[i] = 0
            sum_p = sum(p_i)
            if sum_p > 0
                p_i ./= sum_p
            end

            # Compute entropy
            H = -sum(p_i[p_i .> 0] .* log.(p_i[p_i .> 0]))

            if abs(H - target_entropy) < 1e-5
                break
            end

            if H > target_entropy
                σ_high = σ
            else
                σ_low = σ
            end
            σ = (σ_low + σ_high) / 2
        end

        P[i, :] = p_i
    end

    # Symmetrize
    P = (P + P') / (2 * n)
    P = max.(P, 1e-12)

    return P
end

function _compute_q_distribution(Y::Matrix{Float64})
    n = size(Y, 1)
    Q = zeros(n, n)

    for i in 1:n
        for j in i+1:n
            d = 1.0 / (1.0 + sum((Y[i, :] .- Y[j, :]).^2))
            Q[i, j] = d
            Q[j, i] = d
        end
    end

    Q ./= sum(Q)
    Q = max.(Q, 1e-12)

    return Q
end

is_fitted(model::FastICA) = model.fitted
is_fitted(model::MDS) = model.fitted
is_fitted(model::TSNE) = model.fitted

export FastICA, NonlinearICA, MDS, TSNE
export transform, inverse_transform
