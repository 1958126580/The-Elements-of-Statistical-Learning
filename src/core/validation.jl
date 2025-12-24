# ==============================================================================
# Model Validation and Cross-Validation
# ==============================================================================
#
# This file provides comprehensive cross-validation utilities for model
# selection and evaluation.
#
# Reference: ESL Chapter 7 covers model assessment and selection, with
# extensive discussion of cross-validation and bootstrap methods.
# ==============================================================================

"""
    AbstractValidator

Abstract type for validation strategies.
"""
abstract type AbstractValidator end

# ==============================================================================
# K-Fold Cross-Validation
# ==============================================================================

"""
    KFold <: AbstractValidator

K-Fold cross-validation iterator.

From ESL Section 7.10: K-fold cross-validation divides the data into K
roughly equal-sized parts. For k = 1, ..., K, the model is trained on
all parts except part k, and prediction error is computed on part k.

Common choices:
- K = 5 or K = 10: Good balance of bias and variance
- K = n (LOOCV): Leave-one-out, low bias but high variance

# Fields
- `n_folds::Int`: Number of folds
- `shuffle::Bool`: Whether to shuffle data before splitting
- `rng::AbstractRNG`: Random number generator

# Example
```julia
cv = KFold(n_folds=5)
for (train_idx, test_idx) in cv(n_samples=100)
    # Train on train_idx, evaluate on test_idx
end
```
"""
struct KFold <: AbstractValidator
    n_folds::Int
    shuffle::Bool
    rng::AbstractRNG

    function KFold(; n_folds=5, shuffle=true, rng=Random.GLOBAL_RNG)
        n_folds ≥ 2 || throw(ArgumentError("n_folds must be ≥ 2"))
        new(n_folds, shuffle, rng)
    end
end

"""
    split(cv::KFold, n::Int)

Generate train/test indices for K-fold cross-validation.

# Arguments
- `cv`: KFold validator
- `n`: Number of samples

# Returns
- Vector of (train_indices, test_indices) tuples
"""
function split(cv::KFold, n::Int)
    cv.n_folds ≤ n || throw(ArgumentError(
        "Cannot have more folds than samples"))

    indices = cv.shuffle ? shuffle(cv.rng, 1:n) : collect(1:n)
    folds = partition_indices(n, cv.n_folds; shuffle_data=false)

    splits = Tuple{Vector{Int}, Vector{Int}}[]
    for k in 1:cv.n_folds
        test_idx = folds[k]
        train_idx = vcat(folds[1:k-1]..., folds[k+1:end]...)
        push!(splits, (sort(train_idx), sort(test_idx)))
    end

    return splits
end

# Make KFold callable
(cv::KFold)(; n_samples::Int) = split(cv, n_samples)

"""
    LeaveOneOut <: AbstractValidator

Leave-One-Out Cross-Validation (LOOCV).

From ESL Section 7.10.1: LOOCV uses n-1 samples for training and 1 for
testing, repeated n times. It has low bias but can have high variance.

LOOCV is a special case of K-fold with K = n.
"""
struct LeaveOneOut <: AbstractValidator end

function split(::LeaveOneOut, n::Int)
    splits = Tuple{Vector{Int}, Vector{Int}}[]
    for i in 1:n
        test_idx = [i]
        train_idx = [j for j in 1:n if j != i]
        push!(splits, (train_idx, test_idx))
    end
    return splits
end

(cv::LeaveOneOut)(; n_samples::Int) = split(cv, n_samples)

"""
    loocv(X::AbstractMatrix, y::AbstractVector, model_fn::Function;
         metric=mse)

Perform Leave-One-Out Cross-Validation.

# Arguments
- `X`: Feature matrix
- `y`: Target vector
- `model_fn`: Function that returns a fitted model given (X_train, y_train)
- `metric`: Evaluation metric (default: MSE for regression)

# Returns
- Vector of predictions and average error
"""
function loocv(X::AbstractMatrix, y::AbstractVector, model_fn::Function;
              metric=mse)
    n = size(X, 1)
    predictions = similar(y, Float64)

    for i in 1:n
        train_idx = [j for j in 1:n if j != i]
        X_train = X[train_idx, :]
        y_train = y[train_idx]

        model = model_fn(X_train, y_train)
        predictions[i] = predict(model, X[i:i, :])[1]
    end

    error = metric(y, predictions)
    return predictions, error
end

# ==============================================================================
# Stratified K-Fold
# ==============================================================================

"""
    StratifiedKFold <: AbstractValidator

Stratified K-Fold cross-validation for classification.

Ensures that each fold has approximately the same proportion of each
class as the complete dataset. This is important for imbalanced classes.

# Fields
- `n_folds::Int`: Number of folds
- `shuffle::Bool`: Whether to shuffle data before splitting
- `rng::AbstractRNG`: Random number generator
"""
struct StratifiedKFold <: AbstractValidator
    n_folds::Int
    shuffle::Bool
    rng::AbstractRNG

    function StratifiedKFold(; n_folds=5, shuffle=true, rng=Random.GLOBAL_RNG)
        n_folds ≥ 2 || throw(ArgumentError("n_folds must be ≥ 2"))
        new(n_folds, shuffle, rng)
    end
end

"""
    split(cv::StratifiedKFold, y::AbstractVector)

Generate stratified train/test indices.

# Arguments
- `cv`: StratifiedKFold validator
- `y`: Class labels for stratification

# Returns
- Vector of (train_indices, test_indices) tuples
"""
function split(cv::StratifiedKFold, y::AbstractVector)
    n = length(y)
    classes = unique(y)

    # Create per-class indices
    class_indices = Dict(c => findall(==(c), y) for c in classes)

    if cv.shuffle
        for c in classes
            shuffle!(cv.rng, class_indices[c])
        end
    end

    # Initialize folds
    folds = [Int[] for _ in 1:cv.n_folds]

    # Distribute each class across folds
    for c in classes
        idx = class_indices[c]
        for (i, sample_idx) in enumerate(idx)
            fold_idx = mod1(i, cv.n_folds)
            push!(folds[fold_idx], sample_idx)
        end
    end

    # Generate train/test splits
    splits = Tuple{Vector{Int}, Vector{Int}}[]
    for k in 1:cv.n_folds
        test_idx = sort(folds[k])
        train_idx = sort(vcat(folds[1:k-1]..., folds[k+1:end]...))
        push!(splits, (train_idx, test_idx))
    end

    return splits
end

(cv::StratifiedKFold)(y::AbstractVector) = split(cv, y)

# ==============================================================================
# Repeated Cross-Validation
# ==============================================================================

"""
    RepeatedKFold <: AbstractValidator

Repeated K-Fold cross-validation.

Repeats K-fold cross-validation multiple times with different
randomization in each repetition.

# Fields
- `n_folds::Int`: Number of folds
- `n_repeats::Int`: Number of times to repeat
- `rng::AbstractRNG`: Random number generator
"""
struct RepeatedKFold <: AbstractValidator
    n_folds::Int
    n_repeats::Int
    rng::AbstractRNG

    function RepeatedKFold(; n_folds=5, n_repeats=10, rng=Random.GLOBAL_RNG)
        new(n_folds, n_repeats, rng)
    end
end

function split(cv::RepeatedKFold, n::Int)
    all_splits = Tuple{Vector{Int}, Vector{Int}}[]
    for _ in 1:cv.n_repeats
        kfold = KFold(n_folds=cv.n_folds, shuffle=true, rng=cv.rng)
        append!(all_splits, split(kfold, n))
    end
    return all_splits
end

(cv::RepeatedKFold)(; n_samples::Int) = split(cv, n_samples)

# ==============================================================================
# Time Series Cross-Validation
# ==============================================================================

"""
    TimeSeriesSplit <: AbstractValidator

Time series cross-validation with expanding training window.

For time series data, we can only train on past data and validate
on future data. This validator creates expanding training windows.

# Fields
- `n_splits::Int`: Number of splits
- `max_train_size::Union{Int, Nothing}`: Maximum training set size
- `gap::Int`: Gap between train and test sets
"""
struct TimeSeriesSplit <: AbstractValidator
    n_splits::Int
    max_train_size::Union{Int, Nothing}
    gap::Int

    function TimeSeriesSplit(; n_splits=5, max_train_size=nothing, gap=0)
        new(n_splits, max_train_size, gap)
    end
end

function split(cv::TimeSeriesSplit, n::Int)
    splits = Tuple{Vector{Int}, Vector{Int}}[]

    n_folds = cv.n_splits + 1
    fold_size = n ÷ n_folds

    for k in 1:cv.n_splits
        # Training set: first k folds
        if cv.max_train_size === nothing
            train_end = k * fold_size
            train_start = 1
        else
            train_end = k * fold_size
            train_start = max(1, train_end - cv.max_train_size + 1)
        end

        # Test set: fold k+1 (with gap)
        test_start = train_end + cv.gap + 1
        test_end = (k + 1) * fold_size

        if test_start > n || test_end > n
            break
        end

        push!(splits, (collect(train_start:train_end),
                      collect(test_start:test_end)))
    end

    return splits
end

(cv::TimeSeriesSplit)(; n_samples::Int) = split(cv, n_samples)

# ==============================================================================
# Cross-Validation Functions
# ==============================================================================

"""
    cross_validate(model_type::Type, X::AbstractMatrix, y::AbstractVector;
                  cv=KFold(n_folds=5), metric=mse, model_params...)

Perform cross-validation for a model type.

From ESL Section 7.10: Cross-validation is the simplest and most widely
used method for estimating prediction error.

# Arguments
- `model_type`: Type of model to instantiate
- `X`: Feature matrix
- `y`: Target vector
- `cv`: Cross-validation strategy
- `metric`: Evaluation metric function
- `model_params`: Parameters to pass to model constructor

# Returns
- `CVResult` with scores, mean, std, and fitted models
"""
struct CVResult{T}
    scores::Vector{T}
    mean_score::T
    std_score::T
    models::Vector
end

function cross_validate(model_type::Type, X::AbstractMatrix, y::AbstractVector;
                       cv::AbstractValidator=KFold(n_folds=5),
                       metric::Function=mse, model_params...)
    n = size(X, 1)

    # Get splits
    if cv isa StratifiedKFold
        splits = split(cv, y)
    else
        splits = split(cv, n)
    end

    scores = Float64[]
    models = []

    for (train_idx, test_idx) in splits
        X_train, X_test = X[train_idx, :], X[test_idx, :]
        y_train, y_test = y[train_idx], y[test_idx]

        # Create and fit model
        model = model_type(; model_params...)
        fit!(model, X_train, y_train)

        # Evaluate
        y_pred = predict(model, X_test)
        score = metric(y_test, y_pred)

        push!(scores, score)
        push!(models, model)
    end

    return CVResult(scores, mean(scores), std(scores), models)
end

"""
    kfold_cv(X::AbstractMatrix, y::AbstractVector, model_fn::Function;
            k=5, metric=mse, shuffle=true, rng=Random.GLOBAL_RNG)

Simple K-fold cross-validation with a model-building function.

# Arguments
- `X`: Feature matrix
- `y`: Target vector
- `model_fn`: Function (X_train, y_train) -> fitted_model
- `k`: Number of folds
- `metric`: Evaluation metric
- `shuffle`: Whether to shuffle before splitting
- `rng`: Random number generator

# Returns
- `(scores, mean_score, std_score)`
"""
function kfold_cv(X::AbstractMatrix, y::AbstractVector, model_fn::Function;
                 k=5, metric=mse, shuffle=true, rng::AbstractRNG=Random.GLOBAL_RNG)
    n = size(X, 1)
    cv = KFold(n_folds=k, shuffle=shuffle, rng=rng)
    splits = split(cv, n)

    scores = Float64[]

    for (train_idx, test_idx) in splits
        X_train, X_test = X[train_idx, :], X[test_idx, :]
        y_train, y_test = y[train_idx], y[test_idx]

        model = model_fn(X_train, y_train)
        y_pred = predict(model, X_test)
        push!(scores, metric(y_test, y_pred))
    end

    return scores, mean(scores), std(scores)
end

"""
    cross_val_score(model, X::AbstractMatrix, y::AbstractVector;
                   cv=5, metric=mse)

Evaluate a model using cross-validation.

# Arguments
- `model`: Model instance (will be copied for each fold)
- `X`: Feature matrix
- `y`: Target vector
- `cv`: Number of folds or cross-validation iterator
- `metric`: Evaluation metric

# Returns
- Vector of scores, one per fold
"""
function cross_val_score(model::AbstractModel, X::AbstractMatrix, y::AbstractVector;
                        cv::Union{Int, AbstractValidator}=5, metric::Function=mse)
    if cv isa Int
        cv = KFold(n_folds=cv)
    end

    n = size(X, 1)
    splits = split(cv, n)
    scores = Float64[]

    for (train_idx, test_idx) in splits
        X_train, X_test = X[train_idx, :], X[test_idx, :]
        y_train, y_test = y[train_idx], y[test_idx]

        # Create a fresh copy of the model
        model_copy = deepcopy(model)
        fit!(model_copy, X_train, y_train)

        y_pred = predict(model_copy, X_test)
        push!(scores, metric(y_test, y_pred))
    end

    return scores
end

# ==============================================================================
# Hyperparameter Tuning
# ==============================================================================

"""
    GridSearchCV

Grid search over specified parameter values with cross-validation.

# Fields
- `param_grid::Dict`: Dictionary mapping parameter names to values
- `cv::AbstractValidator`: Cross-validation strategy
- `metric::Function`: Evaluation metric (lower is better)
- `refit::Bool`: Whether to refit on full data with best params

# Example
```julia
grid = GridSearchCV(
    param_grid = Dict(:λ => [0.1, 1.0, 10.0]),
    cv = KFold(n_folds=5),
    metric = mse
)
best_model = fit!(grid, ModelType, X, y)
```
"""
mutable struct GridSearchCV
    param_grid::Dict{Symbol, Vector}
    cv::AbstractValidator
    metric::Function
    refit::Bool
    best_params::Dict{Symbol, Any}
    best_score::Float64
    cv_results::Dict

    function GridSearchCV(; param_grid::Dict, cv=KFold(n_folds=5),
                         metric=mse, refit=true)
        new(param_grid, cv, metric, refit,
            Dict{Symbol, Any}(), Inf,
            Dict())
    end
end

"""
    fit!(grid::GridSearchCV, model_type::Type,
         X::AbstractMatrix, y::AbstractVector)

Perform grid search over parameters.

# Arguments
- `grid`: GridSearchCV instance
- `model_type`: Type of model to search
- `X`: Feature matrix
- `y`: Target vector

# Returns
- Best model fitted on full data (if refit=true)
"""
function fit!(grid::GridSearchCV, model_type::Type,
             X::AbstractMatrix, y::AbstractVector)
    # Generate all parameter combinations
    param_names = collect(keys(grid.param_grid))
    param_values = [grid.param_grid[k] for k in param_names]

    # Initialize results storage
    grid.cv_results = Dict(
        :params => Dict{Symbol, Any}[],
        :mean_scores => Float64[],
        :std_scores => Float64[],
        :all_scores => Vector{Float64}[]
    )

    best_score = Inf
    best_params = Dict{Symbol, Any}()

    # Iterate over all combinations
    for combo in Iterators.product(param_values...)
        params = Dict(zip(param_names, combo))

        # Cross-validate
        result = cross_validate(model_type, X, y;
                               cv=grid.cv, metric=grid.metric, params...)

        # Store results
        push!(grid.cv_results[:params], params)
        push!(grid.cv_results[:mean_scores], result.mean_score)
        push!(grid.cv_results[:std_scores], result.std_score)
        push!(grid.cv_results[:all_scores], result.scores)

        # Update best
        if result.mean_score < best_score
            best_score = result.mean_score
            best_params = params
        end
    end

    grid.best_score = best_score
    grid.best_params = best_params

    # Refit on full data with best parameters
    if grid.refit
        best_model = model_type(; best_params...)
        fit!(best_model, X, y)
        return best_model
    end

    return nothing
end

"""
    RandomizedSearchCV

Randomized search over parameter distributions.

More efficient than grid search when the parameter space is large.

# Fields
- `param_distributions::Dict`: Parameter distributions (or lists)
- `n_iter::Int`: Number of parameter settings to sample
- `cv::AbstractValidator`: Cross-validation strategy
- `metric::Function`: Evaluation metric
- `rng::AbstractRNG`: Random number generator
"""
mutable struct RandomizedSearchCV
    param_distributions::Dict{Symbol, Any}
    n_iter::Int
    cv::AbstractValidator
    metric::Function
    rng::AbstractRNG
    best_params::Dict{Symbol, Any}
    best_score::Float64
    cv_results::Dict

    function RandomizedSearchCV(; param_distributions::Dict,
                               n_iter=10, cv=KFold(n_folds=5),
                               metric=mse, rng=Random.GLOBAL_RNG)
        new(param_distributions, n_iter, cv, metric, rng,
            Dict{Symbol, Any}(), Inf, Dict())
    end
end

function fit!(search::RandomizedSearchCV, model_type::Type,
             X::AbstractMatrix, y::AbstractVector)
    search.cv_results = Dict(
        :params => Dict{Symbol, Any}[],
        :mean_scores => Float64[],
        :std_scores => Float64[]
    )

    best_score = Inf
    best_params = Dict{Symbol, Any}()

    for _ in 1:search.n_iter
        # Sample parameters
        params = Dict{Symbol, Any}()
        for (name, dist) in search.param_distributions
            if dist isa AbstractVector
                params[name] = rand(search.rng, dist)
            elseif dist isa Distribution
                params[name] = rand(search.rng, dist)
            else
                params[name] = dist  # Fixed value
            end
        end

        # Cross-validate
        result = cross_validate(model_type, X, y;
                               cv=search.cv, metric=search.metric, params...)

        # Store results
        push!(search.cv_results[:params], params)
        push!(search.cv_results[:mean_scores], result.mean_score)
        push!(search.cv_results[:std_scores], result.std_score)

        # Update best
        if result.mean_score < best_score
            best_score = result.mean_score
            best_params = params
        end
    end

    search.best_score = best_score
    search.best_params = best_params

    # Refit on full data
    best_model = model_type(; best_params...)
    fit!(best_model, X, y)
    return best_model
end

# ==============================================================================
# Learning Curves
# ==============================================================================

"""
    learning_curve(model_type::Type, X::AbstractMatrix, y::AbstractVector;
                  train_sizes=range(0.1, 1.0, length=10),
                  cv=KFold(n_folds=5), metric=mse, model_params...)

Compute learning curves showing train/test error vs training set size.

From ESL Section 7.2: Learning curves show how training and test error
change with the amount of training data, helping diagnose bias vs variance.

# Arguments
- `model_type`: Type of model
- `X`: Feature matrix
- `y`: Target vector
- `train_sizes`: Proportions of training data to use
- `cv`: Cross-validation strategy
- `metric`: Evaluation metric
- `model_params`: Model parameters

# Returns
- `(train_sizes_abs, train_scores, test_scores)`
"""
function learning_curve(model_type::Type, X::AbstractMatrix, y::AbstractVector;
                       train_sizes=range(0.1, 1.0, length=10),
                       cv::AbstractValidator=KFold(n_folds=5),
                       metric::Function=mse, model_params...)
    n = size(X, 1)
    splits = split(cv, n)

    train_sizes_abs = Int[]
    train_scores_mean = Float64[]
    train_scores_std = Float64[]
    test_scores_mean = Float64[]
    test_scores_std = Float64[]

    for frac in train_sizes
        train_scores_fold = Float64[]
        test_scores_fold = Float64[]

        for (train_idx, test_idx) in splits
            # Subsample training data
            n_train = round(Int, length(train_idx) * frac)
            n_train = max(1, n_train)
            train_subset = train_idx[1:n_train]

            X_train = X[train_subset, :]
            y_train = y[train_subset]
            X_test = X[test_idx, :]
            y_test = y[test_idx]

            # Fit and evaluate
            model = model_type(; model_params...)
            fit!(model, X_train, y_train)

            y_train_pred = predict(model, X_train)
            y_test_pred = predict(model, X_test)

            push!(train_scores_fold, metric(y_train, y_train_pred))
            push!(test_scores_fold, metric(y_test, y_test_pred))
        end

        push!(train_sizes_abs, round(Int, n * frac))
        push!(train_scores_mean, mean(train_scores_fold))
        push!(train_scores_std, std(train_scores_fold))
        push!(test_scores_mean, mean(test_scores_fold))
        push!(test_scores_std, std(test_scores_fold))
    end

    return (train_sizes_abs,
            (train_scores_mean, train_scores_std),
            (test_scores_mean, test_scores_std))
end

"""
    validation_curve(model_type::Type, X::AbstractMatrix, y::AbstractVector,
                    param_name::Symbol, param_range;
                    cv=KFold(n_folds=5), metric=mse, model_params...)

Compute validation curve showing train/test error vs parameter value.

# Arguments
- `model_type`: Type of model
- `X`: Feature matrix
- `y`: Target vector
- `param_name`: Name of parameter to vary
- `param_range`: Values of parameter to test
- `cv`: Cross-validation strategy
- `metric`: Evaluation metric
- `model_params`: Fixed model parameters

# Returns
- `(param_range, train_scores, test_scores)`
"""
function validation_curve(model_type::Type, X::AbstractMatrix, y::AbstractVector,
                         param_name::Symbol, param_range;
                         cv::AbstractValidator=KFold(n_folds=5),
                         metric::Function=mse, model_params...)
    n = size(X, 1)
    splits = split(cv, n)

    train_scores_mean = Float64[]
    train_scores_std = Float64[]
    test_scores_mean = Float64[]
    test_scores_std = Float64[]

    for param_value in param_range
        train_scores_fold = Float64[]
        test_scores_fold = Float64[]

        # Combine fixed params with varying param
        params = Dict{Symbol, Any}(model_params...)
        params[param_name] = param_value

        for (train_idx, test_idx) in splits
            X_train = X[train_idx, :]
            y_train = y[train_idx]
            X_test = X[test_idx, :]
            y_test = y[test_idx]

            model = model_type(; params...)
            fit!(model, X_train, y_train)

            y_train_pred = predict(model, X_train)
            y_test_pred = predict(model, X_test)

            push!(train_scores_fold, metric(y_train, y_train_pred))
            push!(test_scores_fold, metric(y_test, y_test_pred))
        end

        push!(train_scores_mean, mean(train_scores_fold))
        push!(train_scores_std, std(train_scores_fold))
        push!(test_scores_mean, mean(test_scores_fold))
        push!(test_scores_std, std(test_scores_fold))
    end

    return (param_range,
            (train_scores_mean, train_scores_std),
            (test_scores_mean, test_scores_std))
end
