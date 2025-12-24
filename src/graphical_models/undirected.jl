# ==============================================================================
# Undirected Graphical Models (ESL Chapter 17)
# ==============================================================================
#
# Gaussian graphical models and related methods.
#
# Reference: ESL Chapter 17 - Undirected Graphical Models
# ==============================================================================

"""
    GraphicalLasso

Graphical LASSO for sparse precision matrix estimation.

From ESL Section 17.3.2: Estimates sparse inverse covariance matrix
Ω = Σ⁻¹ which encodes conditional independence structure.

# Optimization Problem
maximize    log det(Ω) - tr(SΩ) - λ||Ω||₁
subject to  Ω ≻ 0

where S is the sample covariance matrix.

# Interpretation
Ωᵢⱼ = 0 ⟺ Xᵢ ⊥ Xⱼ | X₋ᵢⱼ (conditional independence)
"""
mutable struct GraphicalLasso
    λ::Float64
    max_iter::Int
    tol::Float64

    precision_matrix::Matrix{Float64}
    covariance_matrix::Matrix{Float64}
    n_features::Int
    fitted::Bool

    function GraphicalLasso(; λ::Float64=0.1, max_iter::Int=100,
                           tol::Float64=1e-4)
        λ >= 0 || throw(ArgumentError("λ must be non-negative"))
        new(λ, max_iter, tol, zeros(0, 0), zeros(0, 0), 0, false)
    end
end

function fit!(model::GraphicalLasso, X::AbstractMatrix{<:Real})
    n, p = size(X)
    model.n_features = p
    X_f = Float64.(X)

    # Sample covariance
    S = cov(X_f)

    # Initialize with diagonal
    W = S + model.λ * I(p)  # Covariance estimate
    Ω = inv(W)  # Precision estimate

    for iter in 1:model.max_iter
        W_old = copy(W)

        # Cycle through each column/row
        for j in 1:p
            # Partition
            idx_minus_j = setdiff(1:p, [j])

            W_11 = W[idx_minus_j, idx_minus_j]
            s_12 = S[idx_minus_j, j]
            s_22 = S[j, j]

            # Solve LASSO for w_12
            # minimize (1/2) w_12' W_11⁻¹ w_12 - s_12' w_12 + λ||w_12||₁
            β = _graphical_lasso_subproblem(W_11, s_12, model.λ)

            # Update W
            W[idx_minus_j, j] = β
            W[j, idx_minus_j] = β
            W[j, j] = s_22 + model.λ
        end

        # Check convergence
        if maximum(abs.(W .- W_old)) < model.tol
            break
        end
    end

    model.covariance_matrix = W
    model.precision_matrix = _compute_precision(W)

    model.fitted = true
    return model
end

function _graphical_lasso_subproblem(W_11::Matrix{Float64}, s::Vector{Float64},
                                    λ::Float64; max_iter::Int=100)
    p = length(s)
    β = zeros(p)

    # Coordinate descent
    for iter in 1:max_iter
        β_old = copy(β)

        for j in 1:p
            # Compute partial residual
            r = s[j] - sum(W_11[j, k] * β[k] for k in 1:p if k != j)

            # Soft threshold
            if r > λ
                β[j] = (r - λ) / W_11[j, j]
            elseif r < -λ
                β[j] = (r + λ) / W_11[j, j]
            else
                β[j] = 0.0
            end
        end

        if maximum(abs.(β .- β_old)) < 1e-6
            break
        end
    end

    return β
end

function _compute_precision(W::Matrix{Float64})
    p = size(W, 1)
    Ω = zeros(p, p)

    for j in 1:p
        idx_minus_j = setdiff(1:p, [j])

        W_11 = W[idx_minus_j, idx_minus_j]
        w_12 = W[idx_minus_j, j]
        w_22 = W[j, j]

        # Block inversion
        W_11_inv_w_12 = W_11 \ w_12
        θ_22 = 1 / (w_22 - dot(w_12, W_11_inv_w_12))

        Ω[j, j] = θ_22
        Ω[idx_minus_j, j] = -θ_22 * W_11_inv_w_12
        Ω[j, idx_minus_j] = Ω[idx_minus_j, j]
    end

    return Symmetric(Ω)
end

function get_adjacency_matrix(model::GraphicalLasso; threshold::Float64=1e-6)
    model.fitted || throw(ErrorException("Model must be fitted first"))

    adj = abs.(model.precision_matrix) .> threshold
    for i in 1:model.n_features
        adj[i, i] = false
    end
    return adj
end

function get_partial_correlations(model::GraphicalLasso)
    model.fitted || throw(ErrorException("Model must be fitted first"))

    Ω = model.precision_matrix
    p = model.n_features
    partial_corr = zeros(p, p)

    for i in 1:p
        for j in 1:p
            if i != j && Ω[i, i] > 0 && Ω[j, j] > 0
                partial_corr[i, j] = -Ω[i, j] / sqrt(Ω[i, i] * Ω[j, j])
            end
        end
    end

    return partial_corr
end

"""
    NeighborhoodSelection

Neighborhood selection for graphical model structure learning.

From ESL Section 17.3.3: Estimate graph structure by running
LASSO regression of each variable on all others.

Node i and j are connected if either LASSO regression has
non-zero coefficient.
"""
mutable struct NeighborhoodSelection
    λ::Float64
    combine::Symbol  # :or or :and

    adjacency_matrix::Matrix{Bool}
    coefficients::Matrix{Float64}
    n_features::Int
    fitted::Bool

    function NeighborhoodSelection(; λ::Float64=0.1, combine::Symbol=:or)
        combine ∈ [:or, :and] ||
            throw(ArgumentError("combine must be :or or :and"))
        new(λ, combine, zeros(Bool, 0, 0), zeros(0, 0), 0, false)
    end
end

function fit!(model::NeighborhoodSelection, X::AbstractMatrix{<:Real})
    n, p = size(X)
    model.n_features = p
    X_f = Float64.(X)

    # Standardize
    X_scaled = (X_f .- mean(X_f, dims=1)) ./ (std(X_f, dims=1) .+ 1e-8)

    model.coefficients = zeros(p, p)
    adj_or = zeros(Bool, p, p)
    adj_and = ones(Bool, p, p)

    for j in 1:p
        # Regress Xⱼ on X₋ⱼ
        y = X_scaled[:, j]
        X_minus_j = X_scaled[:, setdiff(1:p, [j])]

        β = _lasso_fit(X_minus_j, y, model.λ)

        # Map back to full coefficient vector
        idx = setdiff(1:p, [j])
        for (k, i) in enumerate(idx)
            model.coefficients[j, i] = β[k]
            if abs(β[k]) > 1e-8
                adj_or[j, i] = true
                adj_or[i, j] = true
            else
                adj_and[j, i] = false
                adj_and[i, j] = false
            end
        end
    end

    # Combine
    if model.combine == :or
        model.adjacency_matrix = adj_or
    else
        model.adjacency_matrix = adj_and
    end

    # Remove diagonal
    for i in 1:p
        model.adjacency_matrix[i, i] = false
    end

    model.fitted = true
    return model
end

"""
    GaussianGraphicalModel

Full Gaussian graphical model with inference.

Represents a multivariate Gaussian with structure encoded in
the precision matrix.
"""
mutable struct GaussianGraphicalModel
    mean::Vector{Float64}
    precision::Matrix{Float64}
    covariance::Matrix{Float64}
    n_features::Int
    fitted::Bool

    function GaussianGraphicalModel()
        new(Float64[], zeros(0, 0), zeros(0, 0), 0, false)
    end
end

function fit!(model::GaussianGraphicalModel, X::AbstractMatrix{<:Real};
             method::Symbol=:graphical_lasso, λ::Float64=0.1)
    n, p = size(X)
    X_f = Float64.(X)

    model.mean = vec(mean(X_f, dims=1))
    model.n_features = p

    if method == :graphical_lasso
        glasso = GraphicalLasso(λ=λ)
        fit!(glasso, X_f)
        model.precision = glasso.precision_matrix
        model.covariance = glasso.covariance_matrix
    elseif method == :mle
        model.covariance = cov(X_f)
        model.precision = inv(model.covariance + 1e-6 * I(p))
    else
        throw(ArgumentError("Unknown method: $method"))
    end

    model.fitted = true
    return model
end

function conditional_distribution(model::GaussianGraphicalModel,
                                 observed_idx::Vector{Int},
                                 observed_values::Vector{Float64})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    p = model.n_features
    unobserved_idx = setdiff(1:p, observed_idx)

    if isempty(unobserved_idx)
        return (mean=Float64[], covariance=zeros(0, 0))
    end

    # Partition
    μ_1 = model.mean[unobserved_idx]
    μ_2 = model.mean[observed_idx]
    Σ_11 = model.covariance[unobserved_idx, unobserved_idx]
    Σ_12 = model.covariance[unobserved_idx, observed_idx]
    Σ_22 = model.covariance[observed_idx, observed_idx]

    # Conditional distribution
    Σ_22_inv = inv(Σ_22 + 1e-8 * I(length(observed_idx)))
    cond_mean = μ_1 + Σ_12 * Σ_22_inv * (observed_values .- μ_2)
    cond_cov = Σ_11 - Σ_12 * Σ_22_inv * Σ_12'

    return (mean=cond_mean, covariance=cond_cov, indices=unobserved_idx)
end

function log_likelihood(model::GaussianGraphicalModel, X::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    n = size(X, 1)
    X_f = Float64.(X)
    p = model.n_features

    ll = 0.0
    for i in 1:n
        x = X_f[i, :] .- model.mean
        ll += -0.5 * (p * log(2π) - logdet(model.precision) +
                      dot(x, model.precision * x))
    end

    return ll
end

"""
    bic_select_lambda(X; lambdas)

Select regularization parameter λ using BIC.
"""
function bic_select_lambda(X::AbstractMatrix{<:Real};
                          lambdas::Vector{Float64}=10.0 .^ range(-3, 0, length=20))
    n, p = size(X)
    X_f = Float64.(X)

    bic_values = Float64[]

    for λ in lambdas
        glasso = GraphicalLasso(λ=λ)
        fit!(glasso, X_f)

        # Log-likelihood
        S = cov(X_f)
        ll = n / 2 * (logdet(glasso.precision_matrix) -
                      tr(S * glasso.precision_matrix))

        # Number of edges
        adj = get_adjacency_matrix(glasso)
        n_edges = sum(adj) / 2  # Undirected

        bic = -2 * ll + log(n) * (p + n_edges)
        push!(bic_values, bic)
    end

    best_idx = argmin(bic_values)
    return (λ=lambdas[best_idx], bic_values=bic_values, lambdas=lambdas)
end

"""
    StabilitySelection

Stability selection for graphical model edges.

Run graphical LASSO on subsamples and keep edges that appear
in a majority of subsamples.
"""
function stability_selection_graph(X::AbstractMatrix{<:Real};
                                  λ::Float64=0.1, n_subsamples::Int=100,
                                  threshold::Float64=0.6,
                                  subsample_fraction::Float64=0.5,
                                  rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    X_f = Float64.(X)
    sub_n = floor(Int, subsample_fraction * n)

    edge_counts = zeros(p, p)

    for b in 1:n_subsamples
        idx = randperm(rng, n)[1:sub_n]
        X_sub = X_f[idx, :]

        glasso = GraphicalLasso(λ=λ)
        fit!(glasso, X_sub)
        adj = get_adjacency_matrix(glasso)

        edge_counts .+= adj
    end

    # Selection probabilities
    edge_probs = edge_counts ./ n_subsamples

    # Stable edges
    stable_adj = edge_probs .>= threshold

    return (adjacency=stable_adj, probabilities=edge_probs, threshold=threshold)
end

"""
    IsingSampler

Sampling from Ising (binary) graphical models.

The Ising model is a pairwise Markov random field for binary variables:
    P(x) ∝ exp(∑ᵢ θᵢxᵢ + ∑ᵢⱼ θᵢⱼxᵢxⱼ)
"""
struct IsingSampler
    θ_node::Vector{Float64}  # Node potentials
    θ_edge::Matrix{Float64}  # Edge potentials
    n_variables::Int
end

function sample(sampler::IsingSampler, n_samples::Int;
               n_burn::Int=1000, rng::AbstractRNG=Random.GLOBAL_RNG)
    p = sampler.n_variables
    samples = zeros(Bool, n_samples, p)

    # Gibbs sampling
    x = rand(rng, Bool, p)

    for iter in 1:n_burn + n_samples
        for i in 1:p
            # Conditional probability
            log_odds = sampler.θ_node[i] +
                       sum(sampler.θ_edge[i, j] * (2x[j] - 1) for j in 1:p if j != i)
            prob = 1 / (1 + exp(-2 * log_odds))
            x[i] = rand(rng) < prob
        end

        if iter > n_burn
            samples[iter - n_burn, :] = x
        end
    end

    return samples
end

is_fitted(model::GraphicalLasso) = model.fitted
is_fitted(model::NeighborhoodSelection) = model.fitted
is_fitted(model::GaussianGraphicalModel) = model.fitted

function Base.show(io::IO, model::GraphicalLasso)
    if model.fitted
        adj = get_adjacency_matrix(model)
        n_edges = sum(adj) ÷ 2
        print(io, "GraphicalLasso(λ=$(model.λ), $(model.n_features) nodes, $n_edges edges)")
    else
        print(io, "GraphicalLasso(λ=$(model.λ))")
    end
end

export GraphicalLasso, NeighborhoodSelection, GaussianGraphicalModel
export get_adjacency_matrix, get_partial_correlations
export conditional_distribution, log_likelihood
export bic_select_lambda, stability_selection_graph
export IsingSampler, sample
