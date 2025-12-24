# ==============================================================================
# Data Preprocessing
# ==============================================================================
#
# This file provides data preprocessing transformations commonly used in
# statistical learning, including standardization, normalization, and
# encoding of categorical variables.
#
# Reference: ESL Section 3.2 discusses the importance of standardizing
# predictors, particularly for regularized methods.
# ==============================================================================

"""
    AbstractPreprocessor

Abstract type for data preprocessing transformations.
All preprocessors follow the fit!/transform interface.
"""
abstract type AbstractPreprocessor end

# ==============================================================================
# Standardization
# ==============================================================================

"""
    StandardScaler <: AbstractPreprocessor

Standardize features by removing the mean and scaling to unit variance.

    X_scaled = (X - μ) / σ

From ESL Section 3.4: For ridge regression and LASSO, it is important
to standardize the predictors so that the penalty is applied fairly
to all coefficients.

# Fields
- `μ::Vector{Float64}`: Fitted means
- `σ::Vector{Float64}`: Fitted standard deviations
- `with_mean::Bool`: Whether to center data
- `with_std::Bool`: Whether to scale by standard deviation
- `fitted::Bool`: Whether the scaler has been fitted

# Example
```julia
scaler = StandardScaler()
fit!(scaler, X_train)
X_train_scaled = transform(scaler, X_train)
X_test_scaled = transform(scaler, X_test)
```
"""
mutable struct StandardScaler <: AbstractPreprocessor
    μ::Vector{Float64}
    σ::Vector{Float64}
    with_mean::Bool
    with_std::Bool
    fitted::Bool

    function StandardScaler(; with_mean=true, with_std=true)
        new(Float64[], Float64[], with_mean, with_std, false)
    end
end

"""
    fit!(scaler::StandardScaler, X::AbstractMatrix)

Compute mean and standard deviation from training data.
"""
function fit!(scaler::StandardScaler, X::AbstractMatrix)
    n, p = size(X)

    if scaler.with_mean
        scaler.μ = vec(mean(X, dims=1))
    else
        scaler.μ = zeros(p)
    end

    if scaler.with_std
        scaler.σ = vec(std(X, dims=1, corrected=true))
        # Replace zero std with 1 to avoid division by zero
        scaler.σ[scaler.σ .== 0] .= 1.0
    else
        scaler.σ = ones(p)
    end

    scaler.fitted = true
    return scaler
end

"""
    transform(scaler::StandardScaler, X::AbstractMatrix)

Apply standardization to data.
"""
function transform(scaler::StandardScaler, X::AbstractMatrix)
    scaler.fitted || throw(ErrorException("StandardScaler must be fitted first"))
    return (X .- scaler.μ') ./ scaler.σ'
end

"""
    inverse_transform(scaler::StandardScaler, X_scaled::AbstractMatrix)

Reverse the standardization transformation.
"""
function inverse_transform(scaler::StandardScaler, X_scaled::AbstractMatrix)
    scaler.fitted || throw(ErrorException("StandardScaler must be fitted first"))
    return X_scaled .* scaler.σ' .+ scaler.μ'
end

"""
    fit_transform!(scaler::StandardScaler, X::AbstractMatrix)

Fit scaler and transform data in one step.
"""
function fit_transform!(scaler::StandardScaler, X::AbstractMatrix)
    fit!(scaler, X)
    return transform(scaler, X)
end

# Convenience functions
"""
    standardize(X::AbstractMatrix; dims=1)

Standardize data to zero mean and unit variance along dimension dims.

This is a simpler functional version that doesn't save the transformation.

# Arguments
- `X`: Data matrix
- `dims`: Dimension to standardize (1 for columns, 2 for rows)

# Returns
- Standardized data, means, standard deviations
"""
function standardize(X::AbstractMatrix; dims=1)
    μ = mean(X, dims=dims)
    σ = std(X, dims=dims, corrected=true)
    σ[σ .== 0] .= 1.0  # Avoid division by zero
    return (X .- μ) ./ σ, vec(μ), vec(σ)
end

"""
    standardize(X::AbstractMatrix, μ::AbstractVector, σ::AbstractVector)

Standardize data using pre-computed means and standard deviations.
"""
function standardize(X::AbstractMatrix, μ::AbstractVector, σ::AbstractVector)
    return (X .- μ') ./ σ'
end

# ==============================================================================
# Min-Max Normalization
# ==============================================================================

"""
    MinMaxScaler <: AbstractPreprocessor

Scale features to a given range (default [0, 1]).

    X_scaled = (X - min) / (max - min) * (range_max - range_min) + range_min

# Fields
- `min_vals::Vector{Float64}`: Fitted minimum values
- `max_vals::Vector{Float64}`: Fitted maximum values
- `range_min::Float64`: Target minimum
- `range_max::Float64`: Target maximum
- `fitted::Bool`: Whether the scaler has been fitted

# Example
```julia
scaler = MinMaxScaler(range_min=0.0, range_max=1.0)
fit!(scaler, X_train)
X_scaled = transform(scaler, X_train)
```
"""
mutable struct MinMaxScaler <: AbstractPreprocessor
    min_vals::Vector{Float64}
    max_vals::Vector{Float64}
    range_min::Float64
    range_max::Float64
    fitted::Bool

    function MinMaxScaler(; range_min=0.0, range_max=1.0)
        new(Float64[], Float64[], range_min, range_max, false)
    end
end

function fit!(scaler::MinMaxScaler, X::AbstractMatrix)
    scaler.min_vals = vec(minimum(X, dims=1))
    scaler.max_vals = vec(maximum(X, dims=1))

    # Handle constant features
    scale = scaler.max_vals .- scaler.min_vals
    scale[scale .== 0] .= 1.0

    scaler.fitted = true
    return scaler
end

function transform(scaler::MinMaxScaler, X::AbstractMatrix)
    scaler.fitted || throw(ErrorException("MinMaxScaler must be fitted first"))

    scale = scaler.max_vals .- scaler.min_vals
    scale[scale .== 0] .= 1.0

    X_std = (X .- scaler.min_vals') ./ scale'
    return X_std .* (scaler.range_max - scaler.range_min) .+ scaler.range_min
end

function inverse_transform(scaler::MinMaxScaler, X_scaled::AbstractMatrix)
    scaler.fitted || throw(ErrorException("MinMaxScaler must be fitted first"))

    scale = scaler.max_vals .- scaler.min_vals
    X_std = (X_scaled .- scaler.range_min) ./ (scaler.range_max - scaler.range_min)
    return X_std .* scale' .+ scaler.min_vals'
end

function fit_transform!(scaler::MinMaxScaler, X::AbstractMatrix)
    fit!(scaler, X)
    return transform(scaler, X)
end

"""
    normalize(X::AbstractMatrix; range=(0.0, 1.0))

Normalize data to a specified range (simple functional version).

# Arguments
- `X`: Data matrix
- `range`: Target (min, max) range

# Returns
- Normalized data
"""
function normalize(X::AbstractMatrix; range=(0.0, 1.0))
    min_vals = minimum(X, dims=1)
    max_vals = maximum(X, dims=1)
    scale = max_vals .- min_vals
    scale[scale .== 0] .= 1.0

    X_std = (X .- min_vals) ./ scale
    return X_std .* (range[2] - range[1]) .+ range[1]
end

# ==============================================================================
# Robust Scaling
# ==============================================================================

"""
    RobustScaler <: AbstractPreprocessor

Scale features using statistics robust to outliers (median and IQR).

    X_scaled = (X - median) / IQR

where IQR = Q3 - Q1 (interquartile range).

This is useful when data contains outliers that would distort
standardization.

# Fields
- `median::Vector{Float64}`: Fitted medians
- `iqr::Vector{Float64}`: Fitted interquartile ranges
- `fitted::Bool`: Whether the scaler has been fitted
"""
mutable struct RobustScaler <: AbstractPreprocessor
    median::Vector{Float64}
    iqr::Vector{Float64}
    fitted::Bool

    RobustScaler() = new(Float64[], Float64[], false)
end

function fit!(scaler::RobustScaler, X::AbstractMatrix)
    n, p = size(X)

    scaler.median = vec([median(X[:, j]) for j in 1:p])

    # Compute IQR for each feature
    scaler.iqr = zeros(p)
    for j in 1:p
        q1 = quantile(X[:, j], 0.25)
        q3 = quantile(X[:, j], 0.75)
        scaler.iqr[j] = q3 - q1
        if scaler.iqr[j] == 0
            scaler.iqr[j] = 1.0  # Avoid division by zero
        end
    end

    scaler.fitted = true
    return scaler
end

function transform(scaler::RobustScaler, X::AbstractMatrix)
    scaler.fitted || throw(ErrorException("RobustScaler must be fitted first"))
    return (X .- scaler.median') ./ scaler.iqr'
end

function inverse_transform(scaler::RobustScaler, X_scaled::AbstractMatrix)
    scaler.fitted || throw(ErrorException("RobustScaler must be fitted first"))
    return X_scaled .* scaler.iqr' .+ scaler.median'
end

function fit_transform!(scaler::RobustScaler, X::AbstractMatrix)
    fit!(scaler, X)
    return transform(scaler, X)
end

# ==============================================================================
# L2 Normalization (Per-Sample)
# ==============================================================================

"""
    L2Normalizer <: AbstractPreprocessor

Normalize samples to unit L2 norm.

    X_normalized[i, :] = X[i, :] / ||X[i, :]||₂

This is often used for text data or when you care about the direction
of the feature vector rather than its magnitude.
"""
struct L2Normalizer <: AbstractPreprocessor end

function fit!(::L2Normalizer, X::AbstractMatrix)
    return L2Normalizer()  # Nothing to fit
end

function transform(::L2Normalizer, X::AbstractMatrix)
    norms = sqrt.(sum(X.^2, dims=2))
    norms[norms .== 0] .= 1.0  # Avoid division by zero
    return X ./ norms
end

fit_transform!(normalizer::L2Normalizer, X::AbstractMatrix) = transform(normalizer, X)

# ==============================================================================
# Polynomial Features
# ==============================================================================

"""
    PolynomialFeatures <: AbstractPreprocessor

Generate polynomial and interaction features.

From ESL Section 5.1: Polynomial regression is achieved by augmenting
the feature matrix with polynomial terms.

# Fields
- `degree::Int`: Maximum polynomial degree
- `interaction_only::Bool`: Only include interaction terms
- `include_bias::Bool`: Include constant (bias) term
- `n_features_in::Int`: Number of input features
- `n_features_out::Int`: Number of output features
- `fitted::Bool`: Whether transformer has been fitted

# Example
```julia
poly = PolynomialFeatures(degree=2)
fit!(poly, X)
X_poly = transform(poly, X)  # Includes 1, x₁, x₂, x₁², x₁x₂, x₂²
```
"""
mutable struct PolynomialFeatures <: AbstractPreprocessor
    degree::Int
    interaction_only::Bool
    include_bias::Bool
    n_features_in::Int
    n_features_out::Int
    powers::Vector{Vector{Int}}
    fitted::Bool

    function PolynomialFeatures(; degree=2, interaction_only=false,
                               include_bias=true)
        new(degree, interaction_only, include_bias, 0, 0, Vector{Int}[], false)
    end
end

function fit!(poly::PolynomialFeatures, X::AbstractMatrix)
    n, p = size(X)
    poly.n_features_in = p

    # Generate all combinations of powers
    poly.powers = Vector{Int}[]

    if poly.include_bias
        push!(poly.powers, zeros(Int, p))
    end

    for d in 1:poly.degree
        if poly.interaction_only
            # Only combinations where each feature appears at most once
            for combo in combinations(1:p, d)
                power = zeros(Int, p)
                for i in combo
                    power[i] = 1
                end
                push!(poly.powers, power)
            end
        else
            # All combinations including powers
            _add_powers!(poly.powers, p, d, zeros(Int, p), 1)
        end
    end

    poly.n_features_out = length(poly.powers)
    poly.fitted = true
    return poly
end

# Helper to recursively generate power combinations
function _add_powers!(powers, p, remaining_degree, current_power, start_idx)
    if remaining_degree == 0
        push!(powers, copy(current_power))
        return
    end

    for i in start_idx:p
        current_power[i] += 1
        _add_powers!(powers, p, remaining_degree - 1, current_power, i)
        current_power[i] -= 1
    end
end

function transform(poly::PolynomialFeatures, X::AbstractMatrix)
    poly.fitted || throw(ErrorException("PolynomialFeatures must be fitted first"))
    size(X, 2) == poly.n_features_in || throw(DimensionMismatch(
        "Expected $(poly.n_features_in) features, got $(size(X, 2))"))

    n = size(X, 1)
    X_poly = zeros(n, poly.n_features_out)

    for (j, power) in enumerate(poly.powers)
        X_poly[:, j] .= 1.0
        for (k, p) in enumerate(power)
            if p > 0
                X_poly[:, j] .*= X[:, k].^p
            end
        end
    end

    return X_poly
end

function fit_transform!(poly::PolynomialFeatures, X::AbstractMatrix)
    fit!(poly, X)
    return transform(poly, X)
end

# ==============================================================================
# One-Hot Encoding
# ==============================================================================

"""
    OneHotEncoder <: AbstractPreprocessor

Encode categorical features as one-hot (dummy) vectors.

From ESL Section 4.2: Qualitative inputs are typically coded as
dummy variables (indicator variables).

# Fields
- `categories::Vector{Vector{Any}}`: Unique categories for each feature
- `drop_first::Bool`: Drop first category to avoid multicollinearity
- `fitted::Bool`: Whether encoder has been fitted

# Example
```julia
encoder = OneHotEncoder()
fit!(encoder, X_categorical)
X_encoded = transform(encoder, X_categorical)
```
"""
mutable struct OneHotEncoder <: AbstractPreprocessor
    categories::Vector{Vector{Any}}
    drop_first::Bool
    fitted::Bool

    OneHotEncoder(; drop_first=false) = new(Vector{Any}[], drop_first, false)
end

function fit!(encoder::OneHotEncoder, X::AbstractMatrix)
    p = size(X, 2)
    encoder.categories = [sort(unique(X[:, j])) for j in 1:p]
    encoder.fitted = true
    return encoder
end

function transform(encoder::OneHotEncoder, X::AbstractMatrix)
    encoder.fitted || throw(ErrorException("OneHotEncoder must be fitted first"))
    size(X, 2) == length(encoder.categories) || throw(DimensionMismatch(
        "Number of features doesn't match fitted encoder"))

    n = size(X, 1)

    # Calculate output size
    n_out = sum(length(cats) - (encoder.drop_first ? 1 : 0)
                for cats in encoder.categories)

    X_encoded = zeros(n, n_out)

    col_idx = 1
    for (j, cats) in enumerate(encoder.categories)
        start_cat = encoder.drop_first ? 2 : 1
        for (k, cat) in enumerate(cats[start_cat:end])
            X_encoded[:, col_idx] = X[:, j] .== cat
            col_idx += 1
        end
    end

    return X_encoded
end

function fit_transform!(encoder::OneHotEncoder, X::AbstractMatrix)
    fit!(encoder, X)
    return transform(encoder, X)
end

"""
    encode_onehot(y::AbstractVector)

Simple one-hot encoding of a class label vector.

# Arguments
- `y`: Vector of class labels (integers 1 to K)

# Returns
- One-hot encoded matrix (n × K)
"""
function encode_onehot(y::AbstractVector{Int})
    n = length(y)
    K = maximum(y)
    Y = zeros(n, K)
    for i in 1:n
        Y[i, y[i]] = 1.0
    end
    return Y
end

# ==============================================================================
# Label Encoding
# ==============================================================================

"""
    LabelEncoder <: AbstractPreprocessor

Encode target labels with values between 0 and n_classes-1.

# Fields
- `classes::Vector`: Unique class labels in order
- `fitted::Bool`: Whether encoder has been fitted
"""
mutable struct LabelEncoder <: AbstractPreprocessor
    classes::Vector{Any}
    fitted::Bool

    LabelEncoder() = new(Any[], false)
end

function fit!(encoder::LabelEncoder, y::AbstractVector)
    encoder.classes = sort(unique(y))
    encoder.fitted = true
    return encoder
end

function transform(encoder::LabelEncoder, y::AbstractVector)
    encoder.fitted || throw(ErrorException("LabelEncoder must be fitted first"))

    class_to_idx = Dict(c => i for (i, c) in enumerate(encoder.classes))

    return [class_to_idx[yi] for yi in y]
end

function inverse_transform(encoder::LabelEncoder, y_encoded::AbstractVector{Int})
    encoder.fitted || throw(ErrorException("LabelEncoder must be fitted first"))
    return [encoder.classes[i] for i in y_encoded]
end

function fit_transform!(encoder::LabelEncoder, y::AbstractVector)
    fit!(encoder, y)
    return transform(encoder, y)
end

# ==============================================================================
# Missing Value Handling
# ==============================================================================

"""
    SimpleImputer <: AbstractPreprocessor

Imputation of missing values (NaN or missing).

# Fields
- `strategy::Symbol`: Imputation strategy (:mean, :median, :mode, :constant)
- `fill_value::Float64`: Value to use for :constant strategy
- `statistics::Vector{Float64}`: Computed fill values
- `fitted::Bool`: Whether imputer has been fitted
"""
mutable struct SimpleImputer <: AbstractPreprocessor
    strategy::Symbol
    fill_value::Float64
    statistics::Vector{Float64}
    fitted::Bool

    function SimpleImputer(; strategy=:mean, fill_value=0.0)
        strategy in (:mean, :median, :mode, :constant) ||
            throw(ArgumentError("Unknown strategy: $strategy"))
        new(strategy, fill_value, Float64[], false)
    end
end

function fit!(imputer::SimpleImputer, X::AbstractMatrix)
    p = size(X, 2)
    imputer.statistics = zeros(p)

    for j in 1:p
        col = X[:, j]
        valid = col[.!isnan.(col)]

        if imputer.strategy == :mean
            imputer.statistics[j] = isempty(valid) ? 0.0 : mean(valid)
        elseif imputer.strategy == :median
            imputer.statistics[j] = isempty(valid) ? 0.0 : median(valid)
        elseif imputer.strategy == :mode
            if isempty(valid)
                imputer.statistics[j] = 0.0
            else
                counts = countmap(valid)
                imputer.statistics[j] = argmax(counts)
            end
        else  # :constant
            imputer.statistics[j] = imputer.fill_value
        end
    end

    imputer.fitted = true
    return imputer
end

function transform(imputer::SimpleImputer, X::AbstractMatrix)
    imputer.fitted || throw(ErrorException("SimpleImputer must be fitted first"))

    X_imputed = copy(X)
    for j in 1:size(X, 2)
        mask = isnan.(X[:, j])
        X_imputed[mask, j] .= imputer.statistics[j]
    end

    return X_imputed
end

function fit_transform!(imputer::SimpleImputer, X::AbstractMatrix)
    fit!(imputer, X)
    return transform(imputer, X)
end

# ==============================================================================
# Feature Selection by Variance
# ==============================================================================

"""
    VarianceThreshold <: AbstractPreprocessor

Remove features with variance below a threshold.

From ESL: Features with zero or near-zero variance provide no
discriminative information.

# Fields
- `threshold::Float64`: Variance threshold
- `variances::Vector{Float64}`: Computed variances
- `mask::Vector{Bool}`: Mask of features to keep
- `fitted::Bool`: Whether selector has been fitted
"""
mutable struct VarianceThreshold <: AbstractPreprocessor
    threshold::Float64
    variances::Vector{Float64}
    mask::Vector{Bool}
    fitted::Bool

    VarianceThreshold(; threshold=0.0) = new(threshold, Float64[], Bool[], false)
end

function fit!(selector::VarianceThreshold, X::AbstractMatrix)
    selector.variances = vec(var(X, dims=1))
    selector.mask = selector.variances .> selector.threshold
    selector.fitted = true
    return selector
end

function transform(selector::VarianceThreshold, X::AbstractMatrix)
    selector.fitted || throw(ErrorException("VarianceThreshold must be fitted first"))
    return X[:, selector.mask]
end

function fit_transform!(selector::VarianceThreshold, X::AbstractMatrix)
    fit!(selector, X)
    return transform(selector, X)
end

# ==============================================================================
# Pipeline
# ==============================================================================

"""
    Pipeline <: AbstractPreprocessor

Chain multiple preprocessing steps together.

# Fields
- `steps::Vector{Pair{String, AbstractPreprocessor}}`: Named preprocessing steps
- `fitted::Bool`: Whether pipeline has been fitted

# Example
```julia
pipeline = Pipeline([
    "imputer" => SimpleImputer(strategy=:mean),
    "scaler" => StandardScaler(),
    "poly" => PolynomialFeatures(degree=2)
])
fit!(pipeline, X_train)
X_train_processed = transform(pipeline, X_train)
X_test_processed = transform(pipeline, X_test)
```
"""
mutable struct Pipeline <: AbstractPreprocessor
    steps::Vector{Pair{String, AbstractPreprocessor}}
    fitted::Bool

    Pipeline(steps::Vector{Pair{String, P}}) where P<:AbstractPreprocessor =
        new(steps, false)
end

function fit!(pipeline::Pipeline, X::AbstractMatrix)
    X_current = X
    for (name, transformer) in pipeline.steps
        fit!(transformer, X_current)
        X_current = transform(transformer, X_current)
    end
    pipeline.fitted = true
    return pipeline
end

function transform(pipeline::Pipeline, X::AbstractMatrix)
    pipeline.fitted || throw(ErrorException("Pipeline must be fitted first"))
    X_current = X
    for (name, transformer) in pipeline.steps
        X_current = transform(transformer, X_current)
    end
    return X_current
end

function fit_transform!(pipeline::Pipeline, X::AbstractMatrix)
    fit!(pipeline, X)
    return transform(pipeline, X)
end
