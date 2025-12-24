# ==============================================================================
# Cross-Validation Methods (ESL Section 7.10)
# ==============================================================================
#
# Comprehensive cross-validation techniques for model assessment and selection.
#
# Reference: ESL Section 7.10 - Cross-Validation
# ==============================================================================

"""
    CrossValidationResult

Result of cross-validation analysis.

Contains error estimates, standard errors, and fold-by-fold results
for detailed analysis.
"""
struct CrossValidationResult
    mean_error::Float64
    std_error::Float64
    fold_errors::Vector{Float64}
    best_param::Any
    param_errors::Dict{Any, Float64}
    param_std_errors::Dict{Any, Float64}
end

"""
    kfold_cv(model_constructor, X::AbstractMatrix, y::AbstractVector;
            k=10, params=nothing, metric=mse, stratified=false, rng=Random.GLOBAL_RNG)

K-fold cross-validation for model selection.

From ESL Section 7.10.1: K-fold CV partitions data into K roughly equal parts.
For each k = 1,...,K:
1. Fit model to all data except part k
2. Compute prediction error on part k
3. CV error = average of K error estimates

# Arguments
- `model_constructor`: Function that takes parameters and returns unfitted model
- `X`, `y`: Training data
- `k`: Number of folds (default 10)
- `params`: Dictionary or NamedTuple of parameter grids to search
- `metric`: Error metric function (default MSE)
- `stratified`: Use stratified sampling for classification
"""
function kfold_cv(model_constructor::Function,
                 X::AbstractMatrix, y::AbstractVector;
                 k::Int=10, params::Union{Nothing, AbstractVector}=nothing,
                 metric::Function=mse, stratified::Bool=false,
                 rng::AbstractRNG=Random.GLOBAL_RNG)
    n = size(X, 1)

    # Create folds
    if stratified && eltype(y) <: Integer
        folds = stratified_partition(y, k; rng=rng)
    else
        folds = partition_indices(n, k; rng=rng)
    end

    if params === nothing
        # Single model evaluation
        fold_errors = Float64[]

        for (fold, test_idx) in enumerate(folds)
            train_idx = vcat([folds[j] for j in 1:k if j != fold]...)

            model = model_constructor()
            fit!(model, X[train_idx, :], y[train_idx])
            ŷ = predict(model, X[test_idx, :])

            push!(fold_errors, metric(y[test_idx], ŷ))
        end

        return CrossValidationResult(
            mean(fold_errors), std(fold_errors) / sqrt(k),
            fold_errors, nothing, Dict(), Dict()
        )
    else
        # Grid search over parameters
        param_errors = Dict{Any, Float64}()
        param_std_errors = Dict{Any, Float64}()

        for param in params
            fold_errors = Float64[]

            for (fold, test_idx) in enumerate(folds)
                train_idx = vcat([folds[j] for j in 1:k if j != fold]...)

                model = model_constructor(param)
                fit!(model, X[train_idx, :], y[train_idx])
                ŷ = predict(model, X[test_idx, :])

                push!(fold_errors, metric(y[test_idx], ŷ))
            end

            param_errors[param] = mean(fold_errors)
            param_std_errors[param] = std(fold_errors) / sqrt(k)
        end

        # Find best parameter
        best_param = argmin(param_errors)
        best_error = param_errors[best_param]
        best_std = param_std_errors[best_param]

        return CrossValidationResult(
            best_error, best_std, Float64[],
            best_param, param_errors, param_std_errors
        )
    end
end

"""
    loocv(model_constructor, X::AbstractMatrix, y::AbstractVector;
         params=nothing, metric=mse)

Leave-one-out cross-validation.

From ESL Section 7.10.1: LOOCV uses n folds where each fold contains
exactly one observation. Provides nearly unbiased estimate of test error
but can have high variance.

# Computational Note
For linear models with hat matrix H:
    LOOCV = (1/n)∑(yᵢ - ŷᵢ)²/(1 - hᵢᵢ)²

where hᵢᵢ is the i-th diagonal of H, avoiding n model fits.
"""
function loocv(model_constructor::Function,
              X::AbstractMatrix, y::AbstractVector;
              params::Union{Nothing, AbstractVector}=nothing,
              metric::Function=mse)
    n = size(X, 1)
    return kfold_cv(model_constructor, X, y; k=n, params=params, metric=metric)
end

"""
    loocv_linear(X::AbstractMatrix, y::AbstractVector, H::AbstractMatrix)

Efficient LOOCV for linear models using the hat matrix.

Uses the shortcut formula:
    LOOCV = (1/n)∑[(yᵢ - ŷᵢ)/(1 - hᵢᵢ)]²

Avoids fitting n separate models.
"""
function loocv_linear(X::AbstractMatrix, y::AbstractVector, H::AbstractMatrix)
    n = length(y)
    ŷ = H * y
    residuals = y .- ŷ
    leverage = diag(H)

    # Adjusted residuals
    cv_residuals = residuals ./ (1 .- leverage)

    return mean(cv_residuals.^2)
end

"""
    gcv(X::AbstractMatrix, y::AbstractVector, H::AbstractMatrix)

Generalized Cross-Validation.

From ESL Section 7.10.2: GCV approximates LOOCV by replacing hᵢᵢ with
the average tr(H)/n:

    GCV = (1/n)∑(yᵢ - ŷᵢ)² / (1 - tr(H)/n)²

# Advantages
- Same computational cost as computing training error
- Convenient for model selection
- Asymptotically equivalent to LOOCV
"""
function gcv(X::AbstractMatrix, y::AbstractVector, H::AbstractMatrix)
    n = length(y)
    ŷ = H * y
    rss = sum((y .- ŷ).^2)
    df = tr(H)

    return (rss / n) / (1 - df/n)^2
end

"""
    repeated_cv(model_constructor, X::AbstractMatrix, y::AbstractVector;
               k=10, n_repeats=10, params=nothing, metric=mse,
               rng=Random.GLOBAL_RNG)

Repeated K-fold cross-validation for reduced variance.

Performs K-fold CV multiple times with different random partitions
and averages the results.
"""
function repeated_cv(model_constructor::Function,
                    X::AbstractMatrix, y::AbstractVector;
                    k::Int=10, n_repeats::Int=10,
                    params::Union{Nothing, AbstractVector}=nothing,
                    metric::Function=mse,
                    rng::AbstractRNG=Random.GLOBAL_RNG)
    all_errors = Float64[]
    all_results = CrossValidationResult[]

    for rep in 1:n_repeats
        result = kfold_cv(model_constructor, X, y;
                         k=k, params=params, metric=metric, rng=rng)
        push!(all_results, result)

        if params === nothing
            append!(all_errors, result.fold_errors)
        else
            push!(all_errors, result.mean_error)
        end
    end

    mean_error = mean(all_errors)
    std_error = std(all_errors) / sqrt(length(all_errors))

    if params !== nothing
        # Aggregate param results
        param_errors = Dict{Any, Float64}()
        param_std = Dict{Any, Float64}()

        for param in params
            errors = [r.param_errors[param] for r in all_results]
            param_errors[param] = mean(errors)
            param_std[param] = std(errors) / sqrt(n_repeats)
        end

        best_param = argmin(param_errors)

        return CrossValidationResult(
            param_errors[best_param], param_std[best_param],
            all_errors, best_param, param_errors, param_std
        )
    end

    return CrossValidationResult(
        mean_error, std_error, all_errors, nothing, Dict(), Dict()
    )
end

"""
    one_se_rule(cv_result::CrossValidationResult)

Apply the one-standard-error rule for model selection.

From ESL Section 7.10: The one-SE rule selects the most parsimonious model
whose error is within one standard error of the minimum error.

This tends to select simpler models, providing regularization.
"""
function one_se_rule(cv_result::CrossValidationResult, params_ordered::AbstractVector)
    min_error = minimum(values(cv_result.param_errors))
    min_param = argmin(cv_result.param_errors)
    threshold = min_error + cv_result.param_std_errors[min_param]

    # Find simplest model within threshold
    # Assumes params_ordered goes from simple to complex
    for param in params_ordered
        if cv_result.param_errors[param] ≤ threshold
            return param
        end
    end

    return min_param
end

"""
    nested_cv(model_constructor, X::AbstractMatrix, y::AbstractVector;
             outer_k=5, inner_k=10, params, metric=mse, rng=Random.GLOBAL_RNG)

Nested cross-validation for unbiased performance estimation.

From ESL: When using CV for both model selection and performance estimation,
nested CV is needed to avoid optimistic bias:
- Outer loop: estimates generalization performance
- Inner loop: selects best hyperparameters

Returns unbiased estimate of expected test error.
"""
function nested_cv(model_constructor::Function,
                  X::AbstractMatrix, y::AbstractVector;
                  outer_k::Int=5, inner_k::Int=10,
                  params::AbstractVector,
                  metric::Function=mse,
                  rng::AbstractRNG=Random.GLOBAL_RNG)
    n = size(X, 1)
    outer_folds = partition_indices(n, outer_k; rng=rng)

    outer_errors = Float64[]
    selected_params = Any[]

    for (fold, test_idx) in enumerate(outer_folds)
        train_idx = vcat([outer_folds[j] for j in 1:outer_k if j != fold]...)

        X_train = X[train_idx, :]
        y_train = y[train_idx]
        X_test = X[test_idx, :]
        y_test = y[test_idx]

        # Inner CV for parameter selection
        inner_result = kfold_cv(model_constructor, X_train, y_train;
                               k=inner_k, params=params, metric=metric, rng=rng)

        best_param = inner_result.best_param
        push!(selected_params, best_param)

        # Fit on full training data with best parameter
        model = model_constructor(best_param)
        fit!(model, X_train, y_train)
        ŷ = predict(model, X_test)

        push!(outer_errors, metric(y_test, ŷ))
    end

    return (mean_error=mean(outer_errors),
            std_error=std(outer_errors) / sqrt(outer_k),
            fold_errors=outer_errors,
            selected_params=selected_params)
end

"""
    time_series_cv(model_constructor, X::AbstractMatrix, y::AbstractVector;
                  initial_window=nothing, horizon=1, step=1, fixed_window=false)

Cross-validation for time series data.

Uses forward-chaining: training on past, testing on future.
Never uses future data to predict the past.

# Arguments
- `initial_window`: Size of first training set
- `horizon`: Number of steps ahead to forecast
- `step`: How many observations to add between folds
- `fixed_window`: If true, training window stays fixed size
"""
function time_series_cv(model_constructor::Function,
                       X::AbstractMatrix, y::AbstractVector;
                       initial_window::Union{Nothing, Int}=nothing,
                       horizon::Int=1, step::Int=1,
                       fixed_window::Bool=false,
                       params::Union{Nothing, AbstractVector}=nothing,
                       metric::Function=mse)
    n = size(X, 1)
    init = initial_window === nothing ? n ÷ 3 : initial_window

    if params === nothing
        fold_errors = Float64[]
        t = init

        while t + horizon ≤ n
            if fixed_window
                train_idx = (t - init + 1):t
            else
                train_idx = 1:t
            end
            test_idx = (t + 1):(t + horizon)

            model = model_constructor()
            fit!(model, X[train_idx, :], y[train_idx])
            ŷ = predict(model, X[test_idx, :])

            push!(fold_errors, metric(y[test_idx], ŷ))
            t += step
        end

        return CrossValidationResult(
            mean(fold_errors), std(fold_errors) / sqrt(length(fold_errors)),
            fold_errors, nothing, Dict(), Dict()
        )
    else
        # Parameter search
        param_errors = Dict{Any, Vector{Float64}}()
        for param in params
            param_errors[param] = Float64[]
        end

        t = init
        while t + horizon ≤ n
            if fixed_window
                train_idx = (t - init + 1):t
            else
                train_idx = 1:t
            end
            test_idx = (t + 1):(t + horizon)

            for param in params
                model = model_constructor(param)
                fit!(model, X[train_idx, :], y[train_idx])
                ŷ = predict(model, X[test_idx, :])
                push!(param_errors[param], metric(y[test_idx], ŷ))
            end

            t += step
        end

        mean_errors = Dict(p => mean(e) for (p, e) in param_errors)
        std_errors = Dict(p => std(e) / sqrt(length(e)) for (p, e) in param_errors)

        best_param = argmin(mean_errors)

        return CrossValidationResult(
            mean_errors[best_param], std_errors[best_param],
            param_errors[best_param], best_param, mean_errors, std_errors
        )
    end
end

"""
    stratified_partition(y::AbstractVector, k::Int; rng=Random.GLOBAL_RNG)

Create stratified folds maintaining class proportions.
"""
function stratified_partition(y::AbstractVector{<:Integer}, k::Int;
                             rng::AbstractRNG=Random.GLOBAL_RNG)
    n = length(y)
    classes = unique(y)

    # Indices per class
    class_indices = Dict(c => findall(==(c), y) for c in classes)

    # Shuffle within each class
    for c in classes
        class_indices[c] = class_indices[c][randperm(rng, length(class_indices[c]))]
    end

    # Distribute to folds
    folds = [Int[] for _ in 1:k]

    for c in classes
        indices = class_indices[c]
        for (i, idx) in enumerate(indices)
            fold = mod1(i, k)
            push!(folds[fold], idx)
        end
    end

    return folds
end

export CrossValidationResult, kfold_cv, loocv, loocv_linear, gcv
export repeated_cv, one_se_rule, nested_cv, time_series_cv
export stratified_partition
