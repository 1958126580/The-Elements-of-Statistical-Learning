# ==============================================================================
# Core Abstract Types and Type Hierarchy
# ==============================================================================
#
# This file defines the foundational type system for the ElementsOfStatisticalLearning
# package. The type hierarchy follows the conceptual organization of the ESL textbook,
# distinguishing between supervised and unsupervised methods, and further subdividing
# supervised methods into regression and classification.
#
# Reference: ESL Chapter 2 introduces the fundamental distinction between supervised
# and unsupervised learning, as well as the regression vs classification divide.
# ==============================================================================

"""
    AbstractModel

The root abstract type for all statistical learning models in this package.
All models inherit from this type, providing a common interface for:
- `fit!(model, X, y)` or `fit!(model, X)` - training the model
- `predict(model, X)` - making predictions
- Model inspection and diagnostics

This design follows Julia's multiple dispatch paradigm, allowing specialized
implementations while maintaining a consistent API.
"""
abstract type AbstractModel end

"""
    SupervisedModel <: AbstractModel

Abstract type for supervised learning methods where we have paired observations
(Xᵢ, Yᵢ) and aim to learn a mapping f: X → Y.

From ESL Section 2.1: "In the supervised learning problem, the goal is to
construct a predictor or classifier so that prediction error is minimized."

Supervised models require labeled training data and support:
- `fit!(model, X, y)` - training with features X and targets y
- `predict(model, X)` - predicting targets for new features

The type parameter `T` represents the prediction output type.
"""
abstract type SupervisedModel{T} <: AbstractModel end

"""
    UnsupervisedModel <: AbstractModel

Abstract type for unsupervised learning methods where we observe only Xᵢ
without paired response variables.

From ESL Section 14.1: "The unsupervised learning problem is to describe
the associations and patterns among a set of input measures."

Unsupervised models support:
- `fit!(model, X)` - learning patterns from features X
- `transform(model, X)` - transforming features (e.g., dimensionality reduction)
- `fit_transform!(model, X)` - combined fit and transform
"""
abstract type UnsupervisedModel <: AbstractModel end

"""
    RegressionModel{T<:Real} <: SupervisedModel{T}

Abstract type for regression models where the response Y is quantitative
(continuous or discrete but treated as continuous).

From ESL Section 2.1: "Quantitative outputs are often referred to as
'numerical' or 'real-valued'."

Examples: Linear regression, ridge regression, LASSO, neural network
regression, regression trees, etc.
"""
abstract type RegressionModel{T<:Real} <: SupervisedModel{T} end

"""
    ClassificationModel{T} <: SupervisedModel{T}

Abstract type for classification models where the response Y takes values
in a discrete set of classes.

From ESL Section 2.1: "Qualitative outputs are often referred to as
'categorical' or 'discrete' variables, or 'factors'."

The type parameter `T` represents the class label type (typically Int or String).

Examples: LDA, QDA, logistic regression, SVM, classification trees, etc.
"""
abstract type ClassificationModel{T} <: SupervisedModel{T} end

"""
    DimensionalityReduction <: UnsupervisedModel

Abstract type for methods that reduce the dimensionality of feature space
while preserving important structure.

From ESL Chapter 14: These methods include PCA, factor analysis, ICA,
multidimensional scaling, and related techniques.
"""
abstract type DimensionalityReduction <: UnsupervisedModel end

"""
    ClusteringModel <: UnsupervisedModel

Abstract type for clustering methods that partition observations into groups.

From ESL Section 14.3: "Cluster analysis, also called data segmentation,
has a variety of goals."
"""
abstract type ClusteringModel <: UnsupervisedModel end

"""
    DensityEstimator <: UnsupervisedModel

Abstract type for density estimation methods.

From ESL Chapter 6: Kernel density estimation and mixture models for
estimating the probability density function of observed data.
"""
abstract type DensityEstimator <: UnsupervisedModel end

"""
    EnsembleModel{M<:AbstractModel} <: AbstractModel

Abstract type for ensemble methods that combine multiple base models.

From ESL Chapters 8, 10, 15-16: Ensemble methods include bagging, boosting,
random forests, and model averaging techniques.
"""
abstract type EnsembleModel{M<:AbstractModel} <: AbstractModel end

# ==============================================================================
# Model Status and Metadata
# ==============================================================================

"""
    ModelStatus

Enumeration of possible model states.
"""
@enum ModelStatus begin
    UNTRAINED    # Model created but not yet fitted
    TRAINED      # Model successfully fitted to data
    FAILED       # Fitting failed
end

"""
    FitResult{T}

Container for fitting results and diagnostics.

# Fields
- `converged::Bool`: Whether the optimization converged
- `iterations::Int`: Number of iterations performed
- `loss_history::Vector{T}`: Loss values during training
- `final_loss::T`: Final loss value
- `elapsed_time::Float64`: Training time in seconds
"""
struct FitResult{T<:Real}
    converged::Bool
    iterations::Int
    loss_history::Vector{T}
    final_loss::T
    elapsed_time::Float64
end

"""
    ModelCoefficients{T}

Generic container for model coefficients/parameters.

# Fields
- `β::Vector{T}`: Coefficient vector
- `β₀::T`: Intercept term
- `names::Vector{String}`: Feature names (optional)
"""
struct ModelCoefficients{T<:Real}
    β::Vector{T}
    β₀::T
    names::Vector{String}

    function ModelCoefficients(β::Vector{T}, β₀::T,
                               names::Vector{String}=String[]) where T
        if !isempty(names) && length(names) != length(β)
            throw(DimensionMismatch(
                "Number of names ($(length(names))) must match number of coefficients ($(length(β)))"
            ))
        end
        new{T}(β, β₀, names)
    end
end

# Convenience constructor without names
ModelCoefficients(β::Vector{T}, β₀::T) where T = ModelCoefficients(β, β₀, String[])

"""
    coef(model::SupervisedModel)

Extract the coefficient vector from a fitted model.
Returns `nothing` if model has no coefficients or is not fitted.
"""
function coef end

"""
    intercept(model::SupervisedModel)

Extract the intercept term from a fitted model.
Returns `nothing` if model has no intercept or is not fitted.
"""
function intercept end

# ==============================================================================
# Loss Functions
# ==============================================================================

"""
    LossFunction

Abstract type for loss functions used in model training.

From ESL Section 2.4: "The choice of loss function is important...
the most common loss functions for regression are squared-error loss
and absolute-value loss."
"""
abstract type LossFunction end

"""
    SquaredErrorLoss <: LossFunction

L(y, f(x)) = (y - f(x))²

The standard loss for regression problems, corresponding to maximum
likelihood under Gaussian errors.

From ESL Equation 2.6: The expected prediction error can be decomposed
into irreducible error, bias², and variance under squared-error loss.
"""
struct SquaredErrorLoss <: LossFunction end

"""
    AbsoluteErrorLoss <: LossFunction

L(y, f(x)) = |y - f(x)|

More robust to outliers than squared-error loss, corresponding to
maximum likelihood under Laplace (double-exponential) errors.
"""
struct AbsoluteErrorLoss <: LossFunction end

"""
    HuberLoss <: LossFunction

Hybrid of squared and absolute error loss, transitioning at threshold δ:
- L(r) = r²/2        if |r| ≤ δ
- L(r) = δ(|r| - δ/2) if |r| > δ

From ESL Section 10.6: Huber loss is less sensitive to outliers than
squared-error loss while remaining differentiable everywhere.
"""
struct HuberLoss <: LossFunction
    δ::Float64
    HuberLoss(δ::Real=1.0) = new(Float64(δ))
end

"""
    ZeroOneLoss <: LossFunction

L(y, ŷ) = I(y ≠ ŷ)

The natural loss for classification, counting misclassifications.
From ESL Section 2.4: Used to define the Bayes classifier.
"""
struct ZeroOneLoss <: LossFunction end

"""
    CrossEntropyLoss <: LossFunction

L(y, p) = -[y log(p) + (1-y) log(1-p)]

The standard loss for binary classification with probabilistic outputs,
corresponding to maximum likelihood under Bernoulli distribution.
"""
struct CrossEntropyLoss <: LossFunction end

"""
    MultinomialDeviance <: LossFunction

L(y, p) = -∑ₖ yₖ log(pₖ)

Generalization of cross-entropy to multi-class problems.
From ESL Section 10.5: Used in gradient boosting for classification.
"""
struct MultinomialDeviance <: LossFunction end

"""
    ExponentialLoss <: LossFunction

L(y, f(x)) = exp(-y·f(x))

The loss function underlying the AdaBoost algorithm.
From ESL Section 10.4: AdaBoost is shown to be equivalent to forward
stagewise additive modeling with exponential loss.
"""
struct ExponentialLoss <: LossFunction end

"""
    HingeLoss <: LossFunction

L(y, f(x)) = max(0, 1 - y·f(x))

The loss function for support vector machines.
From ESL Section 12.2: The hinge loss leads to sparse solutions
(support vectors) due to its flat region for correct predictions.
"""
struct HingeLoss <: LossFunction end

# ==============================================================================
# Regularization Types
# ==============================================================================

"""
    Regularization

Abstract type for regularization methods.

From ESL Section 3.4: "Regularization is a strategy for controlling
model complexity to avoid overfitting."
"""
abstract type Regularization end

"""
    NoRegularization <: Regularization

No regularization applied (standard OLS).
"""
struct NoRegularization <: Regularization end

"""
    L1Regularization <: Regularization

LASSO penalty: λ∑|βⱼ|

From ESL Section 3.4.2: The L1 penalty induces sparsity, setting some
coefficients exactly to zero.

# Fields
- `λ::Float64`: Regularization strength
"""
struct L1Regularization <: Regularization
    λ::Float64
    L1Regularization(λ::Real=1.0) = new(Float64(λ))
end

"""
    L2Regularization <: Regularization

Ridge penalty: λ∑βⱼ²

From ESL Section 3.4.1: The L2 penalty shrinks coefficients toward
zero but does not set them exactly to zero.

# Fields
- `λ::Float64`: Regularization strength
"""
struct L2Regularization <: Regularization
    λ::Float64
    L2Regularization(λ::Real=1.0) = new(Float64(λ))
end

"""
    ElasticNetRegularization <: Regularization

Elastic net: λ(α∑|βⱼ| + (1-α)/2∑βⱼ²)

From ESL Section 3.4.3: Combines L1 and L2 penalties, useful when
there are correlated predictors.

# Fields
- `λ::Float64`: Overall regularization strength
- `α::Float64`: Mixing parameter (α=1 is LASSO, α=0 is ridge)
"""
struct ElasticNetRegularization <: Regularization
    λ::Float64
    α::Float64
    function ElasticNetRegularization(λ::Real=1.0, α::Real=0.5)
        0 ≤ α ≤ 1 || throw(ArgumentError("α must be in [0, 1]"))
        new(Float64(λ), Float64(α))
    end
end

# ==============================================================================
# Kernel Types (for kernel methods and SVMs)
# ==============================================================================

"""
    AbstractKernel

Abstract type for kernel functions K(x, x').

From ESL Section 6.1: Kernel functions define local neighborhoods for
weighting observations in kernel smoothing methods.

From ESL Section 12.3: Kernel functions are used in SVMs to implicitly
map data to high-dimensional feature spaces.
"""
abstract type AbstractKernel end

"""
    AbstractSmoothingKernel <: AbstractKernel

Kernels used for density estimation and local regression.
These are typically non-negative, symmetric, and integrate to 1.
"""
abstract type AbstractSmoothingKernel <: AbstractKernel end

"""
    AbstractMercerKernel <: AbstractKernel

Positive definite kernels (Mercer kernels) used in SVMs and RKHS.
These satisfy K(x, x') = ⟨φ(x), φ(x')⟩ for some feature mapping φ.
"""
abstract type AbstractMercerKernel <: AbstractKernel end

# ==============================================================================
# Optimization Types
# ==============================================================================

"""
    AbstractOptimizer

Abstract type for optimization algorithms used in model training.
"""
abstract type AbstractOptimizer end

"""
    OptimizationResult{T}

Result of an optimization procedure.

# Fields
- `minimizer::Vector{T}`: Optimal parameter values
- `minimum::T`: Optimal objective value
- `converged::Bool`: Whether optimization converged
- `iterations::Int`: Number of iterations
- `f_calls::Int`: Number of function evaluations
- `g_calls::Int`: Number of gradient evaluations
"""
struct OptimizationResult{T<:Real}
    minimizer::Vector{T}
    minimum::T
    converged::Bool
    iterations::Int
    f_calls::Int
    g_calls::Int
end

# ==============================================================================
# Convenience Type Aliases
# ==============================================================================

"""Type alias for feature matrix (observations × features)"""
const FeatureMatrix{T} = AbstractMatrix{T} where T<:Real

"""Type alias for target vector"""
const TargetVector{T} = AbstractVector{T}

"""Type alias for probability vector (sums to 1)"""
const ProbabilityVector = Vector{Float64}

"""Type alias for class labels"""
const ClassLabels{T} = AbstractVector{T}

# ==============================================================================
# Interface Functions (to be implemented by concrete types)
# ==============================================================================

"""
    fit!(model::SupervisedModel, X::AbstractMatrix, y::AbstractVector)

Train a supervised learning model on data (X, y).

# Arguments
- `model`: The model to train (modified in place)
- `X`: Feature matrix of size (n_samples, n_features)
- `y`: Target vector of length n_samples

# Returns
- `model`: The fitted model (same object, modified)

All supervised models must implement this method.
"""
function fit! end

"""
    predict(model::SupervisedModel, X::AbstractMatrix)

Generate predictions for new data.

# Arguments
- `model`: A fitted supervised model
- `X`: Feature matrix of size (n_samples, n_features)

# Returns
- `ŷ`: Predicted values/classes of length n_samples

All supervised models must implement this method.
"""
function predict end

"""
    predict_proba(model::ClassificationModel, X::AbstractMatrix)

Generate class probability estimates.

# Arguments
- `model`: A fitted classification model
- `X`: Feature matrix of size (n_samples, n_features)

# Returns
- `P`: Probability matrix of size (n_samples, n_classes)

Optional for classification models; defaults to hard predictions.
"""
function predict_proba end

"""
    transform(model::UnsupervisedModel, X::AbstractMatrix)

Transform data using a fitted unsupervised model.

# Arguments
- `model`: A fitted unsupervised model
- `X`: Feature matrix of size (n_samples, n_features)

# Returns
- `X_transformed`: Transformed features

All unsupervised models must implement this method.
"""
function transform end

"""
    fit_transform!(model::UnsupervisedModel, X::AbstractMatrix)

Fit model and transform data in a single step.

# Arguments
- `model`: The model to train (modified in place)
- `X`: Feature matrix of size (n_samples, n_features)

# Returns
- `X_transformed`: Transformed features

Default implementation calls fit! then transform.
"""
function fit_transform!(model::UnsupervisedModel, X::AbstractMatrix)
    fit!(model, X)
    return transform(model, X)
end

"""
    is_fitted(model::AbstractModel)

Check whether a model has been fitted to data.

# Returns
- `Bool`: true if model is fitted, false otherwise
"""
function is_fitted end

# Default: check for common indicator fields
function is_fitted(model::AbstractModel)
    hasproperty(model, :fitted) && return model.fitted
    hasproperty(model, :status) && return model.status == TRAINED
    return false
end

"""
    n_features(model::AbstractModel)

Get the number of input features the model expects.
Returns `nothing` if model is not fitted.
"""
function n_features end

"""
    n_classes(model::ClassificationModel)

Get the number of classes for a classification model.
Returns `nothing` if model is not fitted.
"""
function n_classes end

# ==============================================================================
# Pretty Printing
# ==============================================================================

function Base.show(io::IO, ::MIME"text/plain", model::AbstractModel)
    status_str = is_fitted(model) ? "fitted" : "not fitted"
    print(io, "$(typeof(model).name.name) ($status_str)")
end

function Base.show(io::IO, coef::ModelCoefficients)
    n = length(coef.β)
    print(io, "ModelCoefficients with $n features")
    if !iszero(coef.β₀)
        print(io, " (intercept: $(round(coef.β₀, digits=4)))")
    end
end
