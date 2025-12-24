# ==============================================================================
# Boosting Interpretation Methods (ESL Section 10.13)
# ==============================================================================
#
# Methods for interpreting gradient boosting models.
#
# Reference: ESL Section 10.13 - Interpretation
# ==============================================================================

"""
    relative_influence(model; normalize=true)

Compute relative influence (variable importance) for boosting.

From ESL Section 10.13.1: For tree-based boosting, the relative influence
of variable xⱼ is:

    Î²ⱼ = (1/M) ∑ₘ Îⱼ(Tₘ)

where Îⱼ(T) is the improvement squared error from splits on variable j in tree T.
"""
function relative_influence(model; normalize::Bool=true)
    if hasmethod(feature_importance, (typeof(model),))
        importance = feature_importance(model)
    else
        throw(ArgumentError("Model does not support feature importance"))
    end

    if normalize && sum(importance) > 0
        importance ./= sum(importance)
    end

    return importance
end

"""
    partial_dependence(model, X::AbstractMatrix, feature_idx::Int;
                      grid_resolution=50, percentile_range=(0.05, 0.95))

Compute partial dependence function for a single feature.

From ESL Section 10.13.2: The partial dependence of f on xⱼ is:

    f̄ⱼ(xⱼ) = (1/N) ∑ᵢ f(xⱼ, xᵢ,₋ⱼ)

This marginalizes out all other variables, showing the effect of xⱼ.
"""
function partial_dependence(model, X::AbstractMatrix{<:Real}, feature_idx::Int;
                           grid_resolution::Int=50,
                           percentile_range::Tuple{Float64,Float64}=(0.05, 0.95))
    n, p = size(X)
    X_f = Float64.(X)

    # Create grid of feature values
    feature_values = X_f[:, feature_idx]
    lower = quantile(feature_values, percentile_range[1])
    upper = quantile(feature_values, percentile_range[2])
    grid = collect(range(lower, upper, length=grid_resolution))

    # Compute partial dependence
    pd_values = zeros(grid_resolution)

    for (i, val) in enumerate(grid)
        # Set all instances to have this value for the feature
        X_modified = copy(X_f)
        X_modified[:, feature_idx] .= val

        # Average prediction
        pd_values[i] = mean(predict(model, X_modified))
    end

    return (grid=grid, pd_values=pd_values, feature_idx=feature_idx)
end

"""
    partial_dependence_2d(model, X::AbstractMatrix, idx1::Int, idx2::Int;
                         grid_resolution=30)

Compute 2D partial dependence for feature interactions.

f̄ⱼₖ(xⱼ, xₖ) shows the joint effect of two features, revealing interactions.
"""
function partial_dependence_2d(model, X::AbstractMatrix{<:Real},
                              idx1::Int, idx2::Int;
                              grid_resolution::Int=30)
    n = size(X, 1)
    X_f = Float64.(X)

    # Create grids
    grid1 = range(minimum(X_f[:, idx1]), maximum(X_f[:, idx1]), length=grid_resolution)
    grid2 = range(minimum(X_f[:, idx2]), maximum(X_f[:, idx2]), length=grid_resolution)

    pd_surface = zeros(grid_resolution, grid_resolution)

    for (i, v1) in enumerate(grid1)
        for (j, v2) in enumerate(grid2)
            X_modified = copy(X_f)
            X_modified[:, idx1] .= v1
            X_modified[:, idx2] .= v2

            pd_surface[i, j] = mean(predict(model, X_modified))
        end
    end

    return (grid1=collect(grid1), grid2=collect(grid2), pd_surface=pd_surface,
            feature1=idx1, feature2=idx2)
end

"""
    individual_conditional_expectation(model, X::AbstractMatrix, feature_idx::Int;
                                      n_samples=50, grid_resolution=50)

Compute Individual Conditional Expectation (ICE) curves.

ICE plots show the prediction for each instance as the feature varies,
revealing heterogeneous effects that are averaged out in PDP.
"""
function individual_conditional_expectation(model, X::AbstractMatrix{<:Real},
                                           feature_idx::Int;
                                           n_samples::Int=50,
                                           grid_resolution::Int=50,
                                           rng::AbstractRNG=Random.GLOBAL_RNG)
    n, p = size(X)
    X_f = Float64.(X)

    # Sample instances
    sample_idx = randperm(rng, n)[1:min(n_samples, n)]

    # Create grid
    feature_values = X_f[:, feature_idx]
    grid = range(minimum(feature_values), maximum(feature_values), length=grid_resolution)

    # Compute ICE curves
    ice_curves = zeros(length(sample_idx), grid_resolution)

    for (i, idx) in enumerate(sample_idx)
        for (j, val) in enumerate(grid)
            X_single = reshape(X_f[idx, :], 1, p)
            X_single[1, feature_idx] = val
            ice_curves[i, j] = predict(model, X_single)[1]
        end
    end

    # PDP is the mean of ICE curves
    pd_curve = vec(mean(ice_curves, dims=1))

    return (grid=collect(grid), ice_curves=ice_curves, pd_curve=pd_curve,
            sample_indices=sample_idx, feature_idx=feature_idx)
end

"""
    friedman_h_statistic(model, X::AbstractMatrix, idx1::Int, idx2::Int;
                        grid_resolution=20)

Compute Friedman's H-statistic for interaction strength.

The H-statistic measures the proportion of variance explained by the
interaction between two features.

H²ⱼₖ = ∑[f̄ⱼₖ(xⱼ, xₖ) - f̄ⱼ(xⱼ) - f̄ₖ(xₖ)]² / ∑f̄ⱼₖ(xⱼ, xₖ)²
"""
function friedman_h_statistic(model, X::AbstractMatrix{<:Real},
                             idx1::Int, idx2::Int;
                             grid_resolution::Int=20)
    # Get 2D partial dependence
    pd2d = partial_dependence_2d(model, X, idx1, idx2; grid_resolution=grid_resolution)

    # Get 1D partial dependences
    pd1 = partial_dependence(model, X, idx1; grid_resolution=grid_resolution)
    pd2 = partial_dependence(model, X, idx2; grid_resolution=grid_resolution)

    # Compute interaction effect
    interaction = zeros(grid_resolution, grid_resolution)
    total_ss = 0.0
    interaction_ss = 0.0

    mean_f = mean(pd2d.pd_surface)

    for i in 1:grid_resolution
        for j in 1:grid_resolution
            # Additive prediction
            additive = pd1.pd_values[i] + pd2.pd_values[j] - 2 * mean_f
            interaction[i, j] = pd2d.pd_surface[i, j] - additive

            interaction_ss += interaction[i, j]^2
            total_ss += (pd2d.pd_surface[i, j] - mean_f)^2
        end
    end

    H² = total_ss > 0 ? interaction_ss / total_ss : 0.0
    H = sqrt(max(H², 0.0))

    return (H=H, H_squared=H², interaction_surface=interaction,
            feature1=idx1, feature2=idx2)
end

"""
    all_interactions(model, X::AbstractMatrix; top_k=10)

Compute H-statistics for all pairs of features.

Returns the top-k interacting pairs.
"""
function all_interactions(model, X::AbstractMatrix{<:Real}; top_k::Int=10)
    p = size(X, 2)
    interactions = []

    for i in 1:p-1
        for j in i+1:p
            result = friedman_h_statistic(model, X, i, j; grid_resolution=10)
            push!(interactions, (feature1=i, feature2=j, H=result.H))
        end
    end

    # Sort by H-statistic
    sort!(interactions, by=x -> x.H, rev=true)

    return interactions[1:min(top_k, length(interactions))]
end

"""
    accumulated_local_effects(model, X::AbstractMatrix, feature_idx::Int;
                             n_bins=20)

Compute Accumulated Local Effects (ALE) plot.

ALE is an alternative to partial dependence that avoids extrapolation
and is more reliable when features are correlated.
"""
function accumulated_local_effects(model, X::AbstractMatrix{<:Real},
                                  feature_idx::Int; n_bins::Int=20)
    n, p = size(X)
    X_f = Float64.(X)

    # Create bins based on quantiles
    feature_values = X_f[:, feature_idx]
    bin_edges = quantile(feature_values, range(0, 1, length=n_bins + 1))
    bin_edges = unique(bin_edges)
    n_bins_actual = length(bin_edges) - 1

    # Compute local effects
    local_effects = zeros(n_bins_actual)
    bin_counts = zeros(Int, n_bins_actual)

    for i in 1:n
        val = feature_values[i]
        bin_idx = searchsortedlast(bin_edges[1:end-1], val)
        bin_idx = clamp(bin_idx, 1, n_bins_actual)

        # Compute difference in prediction at bin edges
        X_low = copy(X_f[i:i, :])
        X_high = copy(X_f[i:i, :])
        X_low[1, feature_idx] = bin_edges[bin_idx]
        X_high[1, feature_idx] = bin_edges[bin_idx + 1]

        local_effects[bin_idx] += predict(model, X_high)[1] - predict(model, X_low)[1]
        bin_counts[bin_idx] += 1
    end

    # Average local effects
    for i in 1:n_bins_actual
        if bin_counts[i] > 0
            local_effects[i] /= bin_counts[i]
        end
    end

    # Accumulate
    ale_values = cumsum(local_effects)

    # Center
    ale_values .-= mean(ale_values)

    # Grid points (bin centers)
    grid = [(bin_edges[i] + bin_edges[i+1]) / 2 for i in 1:n_bins_actual]

    return (grid=grid, ale_values=ale_values, bin_edges=bin_edges,
            feature_idx=feature_idx)
end

export relative_influence, partial_dependence, partial_dependence_2d
export individual_conditional_expectation, friedman_h_statistic
export all_interactions, accumulated_local_effects
