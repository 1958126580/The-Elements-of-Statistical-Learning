# ==============================================================================
# MCMC Methods (ESL Section 8.6)
# ==============================================================================
#
# Markov Chain Monte Carlo methods for Bayesian inference when
# analytical posterior computation is intractable.
#
# Reference: ESL Section 8.6 - MCMC for Sampling from the Posterior
# ==============================================================================

"""
    MCMCResult

Result of MCMC sampling.
"""
struct MCMCResult
    samples::Matrix{Float64}  # n_samples × n_params
    acceptance_rate::Float64
    log_posterior::Vector{Float64}
    param_names::Vector{String}
    n_warmup::Int
end

"""
    metropolis_hastings(log_posterior::Function, initial::AbstractVector;
                       proposal_cov=nothing, n_samples=10000, n_warmup=1000,
                       rng=Random.GLOBAL_RNG)

Metropolis-Hastings MCMC sampler.

From ESL Section 8.6: MH generates samples from a target distribution π(θ)
using a proposal distribution q(θ'|θ):

1. Propose θ' ~ q(θ'|θ)
2. Accept with probability min(1, [π(θ')q(θ|θ')] / [π(θ)q(θ'|θ)])

With symmetric proposals (e.g., Gaussian), this simplifies to:
    α = min(1, π(θ')/π(θ))

# Arguments
- `log_posterior`: Function θ → log p(θ|data)
- `initial`: Starting values
- `proposal_cov`: Covariance matrix for Gaussian proposals
- `n_samples`: Number of samples after warmup
- `n_warmup`: Number of warmup/burnin samples to discard
"""
function metropolis_hastings(log_posterior::Function,
                            initial::AbstractVector{<:Real};
                            proposal_cov::Union{Nothing, AbstractMatrix}=nothing,
                            n_samples::Int=10000, n_warmup::Int=1000,
                            rng::AbstractRNG=Random.GLOBAL_RNG)
    p = length(initial)
    total_samples = n_samples + n_warmup

    # Default proposal covariance
    if proposal_cov === nothing
        proposal_cov = 0.01 * I(p)
    end

    proposal_chol = cholesky(Hermitian(proposal_cov)).L

    # Initialize
    samples = zeros(total_samples, p)
    log_posts = zeros(total_samples)
    current = Float64.(initial)
    current_log_post = log_posterior(current)

    n_accept = 0

    for t in 1:total_samples
        # Propose
        proposal = current + proposal_chol * randn(rng, p)

        # Compute acceptance probability
        proposal_log_post = log_posterior(proposal)
        log_α = proposal_log_post - current_log_post

        # Accept/reject
        if log(rand(rng)) < log_α
            current = proposal
            current_log_post = proposal_log_post
            n_accept += 1
        end

        samples[t, :] = current
        log_posts[t] = current_log_post
    end

    # Remove warmup
    post_warmup = samples[n_warmup+1:end, :]
    log_posts_post = log_posts[n_warmup+1:end]

    acceptance_rate = n_accept / total_samples

    return MCMCResult(post_warmup, acceptance_rate, log_posts_post,
                     ["param_$i" for i in 1:p], n_warmup)
end

"""
    adaptive_metropolis(log_posterior::Function, initial::AbstractVector;
                       n_samples=10000, n_warmup=2000, adapt_every=100,
                       rng=Random.GLOBAL_RNG)

Adaptive Metropolis with automatic proposal tuning.

Adapts the proposal covariance based on the sample covariance of
accepted samples, aiming for ~23% acceptance rate (optimal for
high-dimensional targets).
"""
function adaptive_metropolis(log_posterior::Function,
                            initial::AbstractVector{<:Real};
                            n_samples::Int=10000, n_warmup::Int=2000,
                            adapt_every::Int=100, target_accept::Float64=0.234,
                            rng::AbstractRNG=Random.GLOBAL_RNG)
    p = length(initial)
    total_samples = n_samples + n_warmup

    # Initialize with identity proposal
    scale = 2.38^2 / p  # Optimal scaling for Gaussian targets
    proposal_cov = scale * I(p)

    samples = zeros(total_samples, p)
    log_posts = zeros(total_samples)
    current = Float64.(initial)
    current_log_post = log_posterior(current)

    n_accept = 0
    accept_window = 0

    for t in 1:total_samples
        # Proposal
        proposal_chol = cholesky(Hermitian(proposal_cov + 1e-8 * I(p))).L
        proposal = current + proposal_chol * randn(rng, p)

        # Accept/reject
        proposal_log_post = log_posterior(proposal)
        log_α = proposal_log_post - current_log_post

        if log(rand(rng)) < log_α
            current = proposal
            current_log_post = proposal_log_post
            n_accept += 1
            accept_window += 1
        end

        samples[t, :] = current
        log_posts[t] = current_log_post

        # Adapt proposal covariance
        if t > 100 && t % adapt_every == 0 && t < n_warmup
            # Compute sample covariance
            recent = samples[max(1, t-500):t, :]
            sample_cov = cov(recent)

            # Adjust scale based on acceptance rate
            window_accept = accept_window / adapt_every
            if window_accept > target_accept + 0.05
                scale *= 1.1
            elseif window_accept < target_accept - 0.05
                scale *= 0.9
            end

            proposal_cov = scale * sample_cov + 1e-6 * I(p)
            accept_window = 0
        end
    end

    post_warmup = samples[n_warmup+1:end, :]
    acceptance_rate = n_accept / total_samples

    return MCMCResult(post_warmup, acceptance_rate, log_posts[n_warmup+1:end],
                     ["param_$i" for i in 1:p], n_warmup)
end

"""
    gibbs_sampler(conditionals::AbstractVector{<:Function}, initial::AbstractVector;
                 n_samples=10000, n_warmup=1000, rng=Random.GLOBAL_RNG)

Gibbs sampling.

From ESL: Gibbs sampling samples each parameter from its full conditional
distribution, cycling through all parameters:
    θⱼ^(t+1) ~ p(θⱼ | θ₁^(t+1), ..., θⱼ₋₁^(t+1), θⱼ₊₁^(t), ..., θₚ^(t), data)

# Arguments
- `conditionals`: Vector of functions, each taking (current_params, j, rng) →
                 sample from conditional of parameter j
"""
function gibbs_sampler(conditionals::AbstractVector{<:Function},
                      initial::AbstractVector{<:Real};
                      n_samples::Int=10000, n_warmup::Int=1000,
                      rng::AbstractRNG=Random.GLOBAL_RNG)
    p = length(initial)
    total_samples = n_samples + n_warmup

    samples = zeros(total_samples, p)
    current = Float64.(initial)

    for t in 1:total_samples
        for j in 1:p
            current[j] = conditionals[j](current, j, rng)
        end
        samples[t, :] = current
    end

    post_warmup = samples[n_warmup+1:end, :]

    return MCMCResult(post_warmup, 1.0, Float64[],  # No rejection in Gibbs
                     ["param_$i" for i in 1:p], n_warmup)
end

"""
    slice_sampler(log_posterior::Function, initial::AbstractVector;
                 n_samples=10000, n_warmup=1000, width=1.0,
                 rng=Random.GLOBAL_RNG)

Slice sampling.

A rejection-free alternative to Metropolis-Hastings that works well
for unimodal targets.

Algorithm:
1. Draw y ~ Uniform(0, π(θ))
2. Find the "slice" S = {θ : π(θ) > y}
3. Sample uniformly from S using stepping-out/shrinking
"""
function slice_sampler(log_posterior::Function,
                      initial::AbstractVector{<:Real};
                      n_samples::Int=10000, n_warmup::Int=1000,
                      width::Float64=1.0, rng::AbstractRNG=Random.GLOBAL_RNG)
    p = length(initial)
    total_samples = n_samples + n_warmup

    samples = zeros(total_samples, p)
    log_posts = zeros(total_samples)
    current = Float64.(initial)

    for t in 1:total_samples
        # Update each dimension
        for j in 1:p
            # Slice level
            y = log_posterior(current) + log(rand(rng))

            # Stepping out to find interval
            L = current[j] - width * rand(rng)
            R = L + width

            θ_L = copy(current)
            θ_R = copy(current)

            # Step out left
            θ_L[j] = L
            while log_posterior(θ_L) > y
                L -= width
                θ_L[j] = L
            end

            # Step out right
            θ_R[j] = R
            while log_posterior(θ_R) > y
                R += width
                θ_R[j] = R
            end

            # Shrink and sample
            while true
                proposal = current[j] + (R - L) * rand(rng) - (current[j] - L)
                θ_new = copy(current)
                θ_new[j] = L + (R - L) * rand(rng)

                if log_posterior(θ_new) > y
                    current = θ_new
                    break
                else
                    if θ_new[j] < current[j]
                        L = θ_new[j]
                    else
                        R = θ_new[j]
                    end
                end
            end
        end

        samples[t, :] = current
        log_posts[t] = log_posterior(current)
    end

    post_warmup = samples[n_warmup+1:end, :]

    return MCMCResult(post_warmup, 1.0, log_posts[n_warmup+1:end],
                     ["param_$i" for i in 1:p], n_warmup)
end

"""
    hamiltonian_monte_carlo(log_posterior::Function, grad_log_posterior::Function,
                           initial::AbstractVector; n_samples=10000, n_warmup=1000,
                           step_size=0.1, n_leapfrog=10, rng=Random.GLOBAL_RNG)

Hamiltonian Monte Carlo (HMC).

Uses Hamiltonian dynamics to propose distant points with high acceptance
probability. Particularly effective for high-dimensional targets.

# Algorithm
1. Sample momentum p ~ N(0, M)
2. Simulate Hamiltonian dynamics for L steps with step size ε
3. Accept/reject based on Hamiltonian

Requires gradient of log posterior.
"""
function hamiltonian_monte_carlo(log_posterior::Function,
                                grad_log_posterior::Function,
                                initial::AbstractVector{<:Real};
                                n_samples::Int=10000, n_warmup::Int=1000,
                                step_size::Float64=0.1, n_leapfrog::Int=10,
                                mass_matrix::Union{Nothing, AbstractMatrix}=nothing,
                                rng::AbstractRNG=Random.GLOBAL_RNG)
    p = length(initial)
    total_samples = n_samples + n_warmup

    if mass_matrix === nothing
        mass_matrix = I(p)
        mass_chol = I(p)
    else
        mass_chol = cholesky(Hermitian(mass_matrix)).L
    end

    samples = zeros(total_samples, p)
    log_posts = zeros(total_samples)
    current = Float64.(initial)
    current_log_post = log_posterior(current)

    n_accept = 0

    for t in 1:total_samples
        # Sample momentum
        momentum = mass_chol * randn(rng, p)

        # Initial Hamiltonian
        current_H = -current_log_post + 0.5 * dot(momentum, mass_matrix \ momentum)

        # Leapfrog integration
        θ = copy(current)
        mom = copy(momentum)

        # Half step for momentum
        mom .+= 0.5 * step_size * grad_log_posterior(θ)

        for l in 1:n_leapfrog-1
            # Full step for position
            θ .+= step_size * (mass_matrix \ mom)
            # Full step for momentum
            mom .+= step_size * grad_log_posterior(θ)
        end

        # Final half step
        θ .+= step_size * (mass_matrix \ mom)
        mom .+= 0.5 * step_size * grad_log_posterior(θ)

        # Negate momentum (for reversibility)
        mom .*= -1

        # Proposed Hamiltonian
        proposal_log_post = log_posterior(θ)
        proposal_H = -proposal_log_post + 0.5 * dot(mom, mass_matrix \ mom)

        # Accept/reject
        log_α = current_H - proposal_H  # Note: H = -log p + kinetic

        if log(rand(rng)) < log_α
            current = θ
            current_log_post = proposal_log_post
            n_accept += 1
        end

        samples[t, :] = current
        log_posts[t] = current_log_post
    end

    post_warmup = samples[n_warmup+1:end, :]
    acceptance_rate = n_accept / total_samples

    return MCMCResult(post_warmup, acceptance_rate, log_posts[n_warmup+1:end],
                     ["param_$i" for i in 1:p], n_warmup)
end

"""
    mcmc_diagnostics(result::MCMCResult)

Compute MCMC diagnostics.

Returns:
- Effective sample size (ESS)
- R-hat convergence diagnostic (requires multiple chains)
- Autocorrelation
"""
function mcmc_diagnostics(result::MCMCResult)
    n, p = size(result.samples)

    # Autocorrelation at lag 1
    acf1 = zeros(p)
    for j in 1:p
        x = result.samples[:, j]
        μ = mean(x)
        acf1[j] = dot(x[1:end-1] .- μ, x[2:end] .- μ) / ((n-1) * var(x))
    end

    # Effective sample size (approximation)
    ess = zeros(p)
    for j in 1:p
        # Simple ESS estimate
        ρ = acf1[j]
        if ρ < 1
            ess[j] = n * (1 - ρ) / (1 + ρ)
        else
            ess[j] = n
        end
    end

    # Parameter summaries
    summaries = []
    for j in 1:p
        x = result.samples[:, j]
        push!(summaries, (
            param=result.param_names[j],
            mean=mean(x),
            std=std(x),
            median=median(x),
            q2_5=quantile(x, 0.025),
            q97_5=quantile(x, 0.975),
            ess=ess[j],
            acf1=acf1[j]
        ))
    end

    return (summaries=summaries, ess=ess, acf1=acf1,
            acceptance_rate=result.acceptance_rate)
end

export MCMCResult
export metropolis_hastings, adaptive_metropolis, gibbs_sampler
export slice_sampler, hamiltonian_monte_carlo
export mcmc_diagnostics
