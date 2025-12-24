# ==============================================================================
# EM Algorithm (ESL Section 8.5)
# ==============================================================================
#
# Expectation-Maximization algorithm for maximum likelihood estimation
# with missing data or latent variables.
#
# Reference: ESL Section 8.5 - The EM Algorithm
# ==============================================================================

"""
    EMResult

Result of EM algorithm execution.
"""
struct EMResult
    converged::Bool
    n_iterations::Int
    log_likelihood::Float64
    log_likelihood_history::Vector{Float64}
    parameters::Dict{Symbol, Any}
end

"""
    em_gaussian_mixture(X::AbstractMatrix; n_components=2, max_iter=100,
                       tol=1e-6, rng=Random.GLOBAL_RNG)

EM algorithm for Gaussian mixture models.

From ESL Section 8.5.1: The EM algorithm iterates:

E-step: Compute responsibilities
    γ̂ᵢₖ = πₖ φ(xᵢ; μₖ, Σₖ) / ∑ⱼ πⱼ φ(xᵢ; μⱼ, Σⱼ)

M-step: Update parameters
    π̂ₖ = ∑ᵢ γ̂ᵢₖ / n
    μ̂ₖ = ∑ᵢ γ̂ᵢₖ xᵢ / ∑ᵢ γ̂ᵢₖ
    Σ̂ₖ = ∑ᵢ γ̂ᵢₖ (xᵢ - μ̂ₖ)(xᵢ - μ̂ₖ)' / ∑ᵢ γ̂ᵢₖ
"""
function em_gaussian_mixture(X::AbstractMatrix{<:Real};
                            n_components::Int=2, max_iter::Int=100,
                            tol::Float64=1e-6, rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    K = n_components
    X_f = Float64.(X)

    # Initialize with k-means++
    means = _kmeans_pp_init(X_f, K, rng)
    covariances = [Matrix{Float64}(I(p)) for _ in 1:K]
    weights = fill(1/K, K)

    log_lik_history = Float64[]
    prev_log_lik = -Inf

    for iter in 1:max_iter
        # E-step: compute responsibilities
        responsibilities = zeros(n, K)

        for i in 1:n
            for k in 1:K
                diff = X_f[i, :] .- means[:, k]
                Σ_k = covariances[k] + 1e-6 * I(p)

                try
                    Σ_chol = cholesky(Hermitian(Σ_k))
                    log_det = 2 * sum(log.(diag(Σ_chol.L)))
                    mahal = dot(diff, Σ_chol \ diff)
                    responsibilities[i, k] = log(weights[k]) - 0.5 * p * log(2π) -
                                            0.5 * log_det - 0.5 * mahal
                catch
                    responsibilities[i, k] = -Inf
                end
            end

            # Normalize (log-sum-exp)
            max_log = maximum(responsibilities[i, :])
            responsibilities[i, :] = exp.(responsibilities[i, :] .- max_log)
            responsibilities[i, :] ./= sum(responsibilities[i, :])
        end

        # M-step: update parameters
        Nk = sum(responsibilities, dims=1)[:]

        for k in 1:K
            # Weights
            weights[k] = Nk[k] / n

            # Means
            means[:, k] = X_f' * responsibilities[:, k] / max(Nk[k], 1e-10)

            # Covariances
            X_centered = X_f .- means[:, k]'
            cov_k = zeros(p, p)
            for i in 1:n
                cov_k .+= responsibilities[i, k] .* (X_centered[i, :] * X_centered[i, :]')
            end
            covariances[k] = cov_k / max(Nk[k], 1e-10) + 1e-6 * I(p)
        end

        # Compute log-likelihood
        log_lik = 0.0
        for i in 1:n
            lik_i = 0.0
            for k in 1:K
                diff = X_f[i, :] .- means[:, k]
                Σ_k = covariances[k]
                try
                    Σ_chol = cholesky(Hermitian(Σ_k))
                    log_det = 2 * sum(log.(diag(Σ_chol.L)))
                    mahal = dot(diff, Σ_chol \ diff)
                    lik_i += weights[k] * exp(-0.5 * p * log(2π) - 0.5 * log_det - 0.5 * mahal)
                catch
                    continue
                end
            end
            log_lik += log(max(lik_i, 1e-300))
        end

        push!(log_lik_history, log_lik)

        # Check convergence
        if abs(log_lik - prev_log_lik) < tol
            return EMResult(true, iter, log_lik, log_lik_history,
                          Dict(:means => means, :covariances => covariances,
                               :weights => weights, :responsibilities => responsibilities))
        end

        prev_log_lik = log_lik
    end

    return EMResult(false, max_iter, log_lik_history[end], log_lik_history,
                   Dict(:means => means, :covariances => covariances,
                        :weights => weights))
end

function _kmeans_pp_init(X::Matrix{Float64}, K::Int, rng::AbstractRNG)
    n, p = size(X)
    centers = zeros(p, K)

    # First center: random
    centers[:, 1] = X[rand(rng, 1:n), :]

    for k in 2:K
        # Distance to nearest center
        min_dist = fill(Inf, n)
        for i in 1:n
            for j in 1:k-1
                d = sum((X[i, :] .- centers[:, j]).^2)
                min_dist[i] = min(min_dist[i], d)
            end
        end

        # Select with probability proportional to distance²
        probs = min_dist ./ sum(min_dist)
        cumprobs = cumsum(probs)
        r = rand(rng)
        idx = findfirst(cumprobs .≥ r)
        centers[:, k] = X[idx, :]
    end

    return centers
end

"""
    em_missing_data(X::AbstractMatrix, y::AbstractVector;
                   missing_mask=nothing, max_iter=100, tol=1e-6)

EM algorithm for regression with missing data.

Treats missing values as latent variables and iterates:
- E-step: Impute missing values given current parameters
- M-step: Estimate parameters given imputed data
"""
function em_missing_data(X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real};
                        missing_mask::Union{Nothing, AbstractMatrix{Bool}}=nothing,
                        max_iter::Int=100, tol::Float64=1e-6)
    n, p = size(X)
    X_imputed = Float64.(X)

    # Default missing mask (NaN values)
    if missing_mask === nothing
        missing_mask = isnan.(X_imputed)
    end

    # Initial imputation: column means
    for j in 1:p
        col = X_imputed[:, j]
        valid = .!missing_mask[:, j]
        if any(valid)
            col_mean = mean(col[valid])
            col[missing_mask[:, j]] .= col_mean
            X_imputed[:, j] = col
        end
    end

    prev_X = copy(X_imputed)
    log_lik_history = Float64[]

    for iter in 1:max_iter
        # M-step: Estimate regression parameters
        β = X_imputed \ y
        ŷ = X_imputed * β
        σ² = sum((y .- ŷ).^2) / (n - p)

        # E-step: Impute missing values
        for i in 1:n
            miss_j = findall(missing_mask[i, :])
            if isempty(miss_j)
                continue
            end

            obs_j = findall(.!missing_mask[i, :])

            if isempty(obs_j)
                # All missing: use unconditional expectation
                X_imputed[i, miss_j] .= mean(X_imputed[:, miss_j], dims=1)
            else
                # Conditional expectation based on observed values
                # Simplified: use regression-based imputation
                for j in miss_j
                    # Regress column j on other columns
                    X_train = X_imputed[.!missing_mask[:, j], setdiff(1:p, [j])]
                    y_train = X_imputed[.!missing_mask[:, j], j]

                    if size(X_train, 1) > size(X_train, 2)
                        β_j = X_train \ y_train
                        X_imputed[i, j] = dot(β_j, X_imputed[i, setdiff(1:p, [j])])
                    end
                end
            end
        end

        # Log-likelihood (observed data likelihood)
        log_lik = -n/2 * log(2π * σ²) - sum((y .- ŷ).^2) / (2 * σ²)
        push!(log_lik_history, log_lik)

        # Check convergence
        change = maximum(abs.(X_imputed .- prev_X))
        if change < tol
            return EMResult(true, iter, log_lik, log_lik_history,
                          Dict(:X_imputed => X_imputed, :β => β, :σ² => σ²))
        end

        prev_X = copy(X_imputed)
    end

    β = X_imputed \ y
    σ² = sum((y .- X_imputed * β).^2) / (n - p)

    return EMResult(false, max_iter, log_lik_history[end], log_lik_history,
                   Dict(:X_imputed => X_imputed, :β => β, :σ² => σ²))
end

"""
    em_factor_analysis(X::AbstractMatrix; n_factors=2, max_iter=100, tol=1e-6)

EM algorithm for factor analysis.

Model: X = Λ F + ε
where F ~ N(0, I) and ε ~ N(0, Ψ) with Ψ diagonal.

E-step: E[F|X] = (Λ'Ψ⁻¹Λ + I)⁻¹Λ'Ψ⁻¹X
M-step: Update Λ and Ψ
"""
function em_factor_analysis(X::AbstractMatrix{<:Real};
                           n_factors::Int=2, max_iter::Int=100,
                           tol::Float64=1e-6, rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    k = n_factors
    X_f = Float64.(X)

    # Center data
    X_mean = vec(mean(X_f, dims=1))
    X_centered = X_f .- X_mean'

    # Initialize
    # Use PCA for initial loadings
    F = svd(X_centered)
    Λ = F.Vt[1:k, :]' .* sqrt.(F.S[1:k])'

    Ψ = ones(p)  # Diagonal noise variances

    log_lik_history = Float64[]
    prev_log_lik = -Inf

    for iter in 1:max_iter
        # E-step
        # E[f|x] = β x where β = (Λ'Ψ⁻¹Λ + I)⁻¹Λ'Ψ⁻¹
        Ψ_inv = 1 ./ Ψ
        ΛtΨ_invΛ = Λ' * (Ψ_inv .* Λ)
        β = (ΛtΨ_invΛ + I(k)) \ (Λ' .* Ψ_inv')

        # Expected sufficient statistics
        E_f = (β * X_centered')'  # n × k
        E_ff = zeros(k, k)
        cov_f = inv(ΛtΨ_invΛ + I(k))

        for i in 1:n
            E_ff .+= cov_f + E_f[i, :] * E_f[i, :]'
        end

        # M-step
        # Update Λ
        Λ_new = (X_centered' * E_f) * inv(E_ff)

        # Update Ψ
        for j in 1:p
            Ψ[j] = mean(X_centered[:, j].^2) -
                   2 * dot(Λ_new[j, :], X_centered[:, j]' * E_f) / n +
                   dot(Λ_new[j, :], E_ff * Λ_new[j, :]) / n
            Ψ[j] = max(Ψ[j], 1e-6)
        end

        Λ = Λ_new

        # Log-likelihood
        Σ = Λ * Λ' + diagm(Ψ)
        log_lik = -n/2 * (p * log(2π) + logdet(Σ)) -
                  0.5 * sum(diag(X_centered * inv(Σ) * X_centered'))

        push!(log_lik_history, log_lik)

        if abs(log_lik - prev_log_lik) < tol
            return EMResult(true, iter, log_lik, log_lik_history,
                          Dict(:loadings => Λ, :uniquenesses => Ψ,
                               :factors => E_f, :mean => X_mean))
        end

        prev_log_lik = log_lik
    end

    return EMResult(false, max_iter, log_lik_history[end], log_lik_history,
                   Dict(:loadings => Λ, :uniquenesses => Ψ, :mean => X_mean))
end

"""
    em_censored_regression(X::AbstractMatrix, y::AbstractVector, censored::AbstractVector;
                          censoring_type=:right, max_iter=100, tol=1e-6)

EM algorithm for regression with censored observations.

Handles right-censored (Tobit) or left-censored data.
"""
function em_censored_regression(X::AbstractMatrix{<:Real},
                               y::AbstractVector{<:Real},
                               censored::AbstractVector{Bool};
                               censoring_type::Symbol=:right,
                               max_iter::Int=100, tol::Float64=1e-6)
    n, p = size(X)
    X_f = Float64.(X)
    y_f = Float64.(y)

    # Initialize from uncensored observations
    uncensored = .!censored
    if sum(uncensored) > p
        β = X_f[uncensored, :] \ y_f[uncensored]
    else
        β = zeros(p)
    end

    σ = std(y_f[uncensored] .- X_f[uncensored, :] * β)

    log_lik_history = Float64[]
    prev_log_lik = -Inf

    for iter in 1:max_iter
        # E-step: Compute expected values for censored observations
        y_imputed = copy(y_f)
        linear_pred = X_f * β

        for i in 1:n
            if censored[i]
                μ = linear_pred[i]
                c = y_f[i]  # Censoring threshold

                if censoring_type == :right
                    # E[Y|Y > c] = μ + σ × φ(α)/(1-Φ(α)) where α = (c-μ)/σ
                    α = (c - μ) / σ
                    λ = pdf(Normal(), α) / (1 - cdf(Normal(), α))
                    y_imputed[i] = μ + σ * λ
                else  # :left
                    α = (c - μ) / σ
                    λ = pdf(Normal(), α) / cdf(Normal(), α)
                    y_imputed[i] = μ - σ * λ
                end
            end
        end

        # M-step: Regression with imputed values
        β_new = X_f \ y_imputed
        residuals = y_imputed .- X_f * β_new
        σ_new = sqrt(mean(residuals.^2))

        # Log-likelihood (observed data)
        log_lik = 0.0
        for i in 1:n
            μ = linear_pred[i]
            if censored[i]
                if censoring_type == :right
                    log_lik += log(1 - cdf(Normal(μ, σ), y_f[i]))
                else
                    log_lik += log(cdf(Normal(μ, σ), y_f[i]))
                end
            else
                log_lik += logpdf(Normal(μ, σ), y_f[i])
            end
        end

        push!(log_lik_history, log_lik)

        if maximum(abs.(β_new .- β)) < tol && abs(σ_new - σ) < tol
            return EMResult(true, iter, log_lik, log_lik_history,
                          Dict(:β => β_new, :σ => σ_new))
        end

        β = β_new
        σ = σ_new
    end

    return EMResult(false, max_iter, log_lik_history[end], log_lik_history,
                   Dict(:β => β, :σ => σ))
end

export EMResult
export em_gaussian_mixture, em_missing_data, em_factor_analysis, em_censored_regression
