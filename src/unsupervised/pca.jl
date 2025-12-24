# ==============================================================================
# Principal Component Analysis (ESL Section 14.5)
# ==============================================================================
#
# PCA and related dimensionality reduction methods.
#
# Reference: ESL Section 14.5 - Principal Components
# ==============================================================================

"""
    PCA

Principal Component Analysis.

From ESL Section 14.5.1: PCA finds orthogonal directions of maximum
variance in the data. The first k principal components provide the
best rank-k approximation in terms of reconstruction error.

# Properties
- First PC: direction of maximum variance
- Each subsequent PC: orthogonal, maximum remaining variance
- PCs are eigenvectors of covariance matrix

# Fields
- `n_components`: Number of components to keep
- `whiten`: Whether to whiten the components
"""
mutable struct PCA
    n_components::Int
    whiten::Bool

    components::Matrix{Float64}  # (n_components × n_features)
    explained_variance::Vector{Float64}
    explained_variance_ratio::Vector{Float64}
    mean::Vector{Float64}
    singular_values::Vector{Float64}
    n_features::Int
    fitted::Bool

    function PCA(; n_components::Int=2, whiten::Bool=false)
        new(n_components, whiten,
            zeros(0, 0), Float64[], Float64[], Float64[], Float64[], 0, false)
    end
end

function fit!(model::PCA, X::AbstractMatrix{<:Real})
    n, p = size(X)
    model.n_features = p
    X_f = Float64.(X)

    # Center data
    model.mean = vec(mean(X_f, dims=1))
    X_centered = X_f .- model.mean'

    # SVD
    U, S, V = svd(X_centered)

    # Keep top k components
    k = min(model.n_components, p, n)

    model.components = V[:, 1:k]'  # k × p
    model.singular_values = S[1:k]
    model.explained_variance = S[1:k].^2 / (n - 1)
    total_var = sum(S.^2) / (n - 1)
    model.explained_variance_ratio = model.explained_variance / total_var

    model.n_components = k
    model.fitted = true
    return model
end

function transform(model::PCA, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    X_f = Float64.(X_new)
    X_centered = X_f .- model.mean'

    # Project onto principal components
    X_transformed = X_centered * model.components'

    if model.whiten
        X_transformed ./= model.singular_values'
    end

    return X_transformed
end

function fit_transform(model::PCA, X::AbstractMatrix{<:Real})
    fit!(model, X)
    return transform(model, X)
end

function inverse_transform(model::PCA, X_transformed::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    if model.whiten
        X_unwhitened = X_transformed .* model.singular_values'
        return X_unwhitened * model.components .+ model.mean'
    else
        return X_transformed * model.components .+ model.mean'
    end
end

"""
    reconstruction_error(model::PCA, X::AbstractMatrix)

Compute reconstruction error for each sample.
"""
function reconstruction_error(model::PCA, X::AbstractMatrix{<:Real})
    X_f = Float64.(X)
    X_transformed = transform(model, X_f)
    X_reconstructed = inverse_transform(model, X_transformed)
    return vec(sum((X_f .- X_reconstructed).^2, dims=2))
end

"""
    KernelPCA

Kernel PCA for nonlinear dimensionality reduction.

From ESL Section 14.5.4: Kernel PCA performs PCA in feature space
implicitly defined by a kernel function.
"""
mutable struct KernelPCA
    n_components::Int
    kernel::AbstractSVMKernel
    center::Bool

    alphas::Matrix{Float64}
    lambdas::Vector{Float64}
    X_fit::Matrix{Float64}
    K_fit::Matrix{Float64}
    fitted::Bool

    function KernelPCA(; n_components::Int=2,
                      kernel::AbstractSVMKernel=RBFKernel(γ=1.0),
                      center::Bool=true)
        new(n_components, kernel, center,
            zeros(0, 0), Float64[], zeros(0, 0), zeros(0, 0), false)
    end
end

function fit!(model::KernelPCA, X::AbstractMatrix{<:Real})
    n, p = size(X)
    model.X_fit = Float64.(X)

    # Compute kernel matrix
    K = compute_kernel_matrix(model.kernel, model.X_fit)

    # Center in feature space
    if model.center
        one_n = ones(n, n) / n
        K = K - one_n * K - K * one_n + one_n * K * one_n
    end

    model.K_fit = K

    # Eigendecomposition
    eigen_result = eigen(Symmetric(K))
    idx = sortperm(eigen_result.values, rev=true)

    k = min(model.n_components, n)
    model.lambdas = eigen_result.values[idx[1:k]]
    model.alphas = eigen_result.vectors[:, idx[1:k]]

    # Normalize
    for i in 1:k
        if model.lambdas[i] > 1e-10
            model.alphas[:, i] ./= sqrt(model.lambdas[i])
        end
    end

    model.n_components = k
    model.fitted = true
    return model
end

function transform(model::KernelPCA, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    X_f = Float64.(X_new)
    n_train = size(model.X_fit, 1)
    m = size(X_f, 1)

    # Compute kernel between new and training points
    K_new = compute_kernel_matrix(model.kernel, X_f, model.X_fit)

    # Center
    if model.center
        one_n = ones(n_train) / n_train
        K_row_mean = model.K_fit * one_n
        K_mean = mean(model.K_fit)

        K_new_centered = K_new .- mean(K_new, dims=2)' .-
                         K_row_mean' .+ K_mean
    else
        K_new_centered = K_new
    end

    return K_new_centered * model.alphas
end

"""
    SparsePCA

Sparse PCA using elastic net regularization.

Trades off variance explained for interpretability through
sparse loadings.
"""
mutable struct SparsePCA
    n_components::Int
    α::Float64  # L1 penalty
    max_iter::Int

    components::Matrix{Float64}
    mean::Vector{Float64}
    fitted::Bool

    function SparsePCA(; n_components::Int=2, α::Float64=1.0, max_iter::Int=500)
        new(n_components, α, max_iter, zeros(0, 0), Float64[], false)
    end
end

function fit!(model::SparsePCA, X::AbstractMatrix{<:Real})
    n, p = size(X)
    X_f = Float64.(X)

    model.mean = vec(mean(X_f, dims=1))
    X_centered = X_f .- model.mean'

    model.components = zeros(model.n_components, p)

    # Initialize with PCA
    pca = PCA(n_components=model.n_components)
    fit!(pca, X_centered)
    A = pca.components'  # p × k

    for iter in 1:model.max_iter
        # Update B (scores)
        B = X_centered * A  # n × k

        # Update A (loadings) with elastic net
        for k in 1:model.n_components
            for j in 1:p
                target = X_centered[:, j]
                residual = target .- B * A[j, :] .+ B[:, k] * A[j, k]
                rho = dot(B[:, k], residual)
                z = dot(B[:, k], B[:, k])

                # Soft thresholding
                if rho > model.α
                    A[j, k] = (rho - model.α) / z
                elseif rho < -model.α
                    A[j, k] = (rho + model.α) / z
                else
                    A[j, k] = 0.0
                end
            end
        end

        # Normalize columns of A
        for k in 1:model.n_components
            norm_k = norm(A[:, k])
            if norm_k > 0
                A[:, k] ./= norm_k
            end
        end
    end

    model.components = A'
    model.fitted = true
    return model
end

function transform(model::SparsePCA, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    X_f = Float64.(X_new)
    X_centered = X_f .- model.mean'
    return X_centered * model.components'
end

"""
    ProbabilisticPCA

Probabilistic PCA (PPCA).

From ESL Section 14.7: Latent variable model:
    x = Wz + μ + ε
where z ~ N(0, I) and ε ~ N(0, σ²I).

Allows handling of missing data and provides uncertainty estimates.
"""
mutable struct ProbabilisticPCA
    n_components::Int
    max_iter::Int
    tol::Float64

    W::Matrix{Float64}
    mean::Vector{Float64}
    σ²::Float64
    fitted::Bool

    function ProbabilisticPCA(; n_components::Int=2, max_iter::Int=100,
                             tol::Float64=1e-4)
        new(n_components, max_iter, tol, zeros(0, 0), Float64[], 0.0, false)
    end
end

function fit!(model::ProbabilisticPCA, X::AbstractMatrix{<:Real})
    n, p = size(X)
    k = model.n_components
    X_f = Float64.(X)

    model.mean = vec(mean(X_f, dims=1))
    X_centered = X_f .- model.mean'

    # Initialize with PCA
    pca = PCA(n_components=k)
    fit!(pca, X_centered)

    model.W = pca.components' * Diagonal(sqrt.(pca.explained_variance))
    model.σ² = mean(pca.explained_variance[k+1:min(k+1, length(pca.explained_variance))])

    prev_ll = -Inf

    for iter in 1:model.max_iter
        # E-step
        M = model.W' * model.W + model.σ² * I(k)
        M_inv = inv(M)

        # Expected z
        Ez = X_centered * model.W * M_inv'  # n × k
        Ezz = model.σ² * M_inv .+ Ez' * Ez / n

        # M-step
        model.W = X_centered' * Ez * inv(Ezz)
        model.σ² = (sum(X_centered.^2) - 2 * sum(Ez' * X_centered' * model.W) +
                   sum(Ezz .* (model.W' * model.W))) / (n * p)

        # Log-likelihood
        C = model.W * model.W' + model.σ² * I(p)
        ll = -n/2 * (p * log(2π) + logdet(C) + tr(inv(C) * cov(X_centered)))

        if abs(ll - prev_ll) < model.tol
            break
        end
        prev_ll = ll
    end

    model.fitted = true
    return model
end

function transform(model::ProbabilisticPCA, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    k = model.n_components
    X_f = Float64.(X_new)
    X_centered = X_f .- model.mean'

    M = model.W' * model.W + model.σ² * I(k)
    return X_centered * model.W * inv(M)
end

"""
    FactorAnalysis

Factor Analysis.

From ESL Section 14.7: Similar to PPCA but with diagonal noise:
    x = Wz + μ + ε
where ε ~ N(0, Ψ) with Ψ diagonal.

The diagonal noise allows each feature to have different noise levels.
"""
mutable struct FactorAnalysis
    n_components::Int
    max_iter::Int
    tol::Float64

    W::Matrix{Float64}
    mean::Vector{Float64}
    Ψ::Vector{Float64}  # Diagonal noise variances
    fitted::Bool

    function FactorAnalysis(; n_components::Int=2, max_iter::Int=100,
                           tol::Float64=1e-4)
        new(n_components, max_iter, tol, zeros(0, 0), Float64[], Float64[], false)
    end
end

function fit!(model::FactorAnalysis, X::AbstractMatrix{<:Real})
    n, p = size(X)
    k = model.n_components
    X_f = Float64.(X)

    model.mean = vec(mean(X_f, dims=1))
    X_centered = X_f .- model.mean'
    S = cov(X_centered)

    # Initialize with PCA
    pca = PCA(n_components=k)
    fit!(pca, X_centered)

    model.W = pca.components' * Diagonal(sqrt.(pca.explained_variance))
    model.Ψ = diag(S) .- diag(model.W * model.W')
    model.Ψ = max.(model.Ψ, 1e-6)

    for iter in 1:model.max_iter
        # E-step
        Ψ_inv = Diagonal(1.0 ./ model.Ψ)
        M = I(k) + model.W' * Ψ_inv * model.W

        M_inv = inv(M)
        β = M_inv * model.W' * Ψ_inv  # k × p

        # Expected sufficient statistics
        Ez = X_centered * β'  # n × k
        Ezz = model.n * M_inv + Ez' * Ez

        # M-step
        model.W = S * β' * inv(Ezz / n)
        model.Ψ = diag(S .- model.W * β * S)
        model.Ψ = max.(model.Ψ, 1e-6)
    end

    model.fitted = true
    return model
end

function transform(model::FactorAnalysis, X_new::AbstractMatrix{<:Real})
    model.fitted || throw(ErrorException("Model must be fitted first"))

    k = model.n_components
    X_f = Float64.(X_new)
    X_centered = X_f .- model.mean'

    Ψ_inv = Diagonal(1.0 ./ model.Ψ)
    M = I(k) + model.W' * Ψ_inv * model.W

    return X_centered * Ψ_inv * model.W * inv(M)
end

is_fitted(model::PCA) = model.fitted
is_fitted(model::KernelPCA) = model.fitted
is_fitted(model::SparsePCA) = model.fitted
is_fitted(model::ProbabilisticPCA) = model.fitted
is_fitted(model::FactorAnalysis) = model.fitted

function Base.show(io::IO, model::PCA)
    if model.fitted
        var_explained = sum(model.explained_variance_ratio) * 100
        print(io, "PCA($(model.n_components) components, $(round(var_explained, digits=1))% variance)")
    else
        print(io, "PCA($(model.n_components) components)")
    end
end

export PCA, KernelPCA, SparsePCA, ProbabilisticPCA, FactorAnalysis
export fit_transform, transform, inverse_transform, reconstruction_error
