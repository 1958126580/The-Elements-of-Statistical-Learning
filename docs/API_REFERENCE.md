# API Reference

This document provides a comprehensive reference for all public types and functions in ElementsOfStatisticalLearning.jl.

## Core Types

### Abstract Type Hierarchy

```julia
abstract type AbstractModel end
abstract type SupervisedModel <: AbstractModel end
abstract type UnsupervisedModel <: AbstractModel end
abstract type RegressionModel <: SupervisedModel end
abstract type ClassificationModel <: SupervisedModel end
```

### Common Interface

All models implement these functions:

| Function | Description |
|----------|-------------|
| `fit!(model, X, y)` | Fit the model to training data |
| `predict(model, X)` | Generate predictions for new data |
| `is_fitted(model)` | Check if model has been fitted |
| `predict_proba(model, X)` | Predict class probabilities (classifiers only) |
| `transform(model, X)` | Transform data (unsupervised models) |

---

## Linear Methods for Regression (Chapter 3)

### OLS - Ordinary Least Squares

```julia
OLS(; fit_intercept::Bool=true)
```

Ordinary least squares regression.

**Parameters:**
- `fit_intercept`: Whether to include an intercept term

**Attributes (after fitting):**
- `β`: Coefficient vector
- `intercept`: Intercept term (if `fit_intercept=true`)

---

### RidgeRegression

```julia
RidgeRegression(; λ::Float64=1.0, fit_intercept::Bool=true)
```

Ridge regression with L2 penalty.

**Parameters:**
- `λ`: Regularization strength (λ ≥ 0)
- `fit_intercept`: Whether to include an intercept term

**Mathematical Form:**
```
minimize ||y - Xβ||² + λ||β||²
```

---

### LassoRegression

```julia
LassoRegression(; λ::Float64=1.0, max_iter::Int=1000, tol::Float64=1e-4)
```

LASSO regression with L1 penalty for sparse solutions.

**Parameters:**
- `λ`: Regularization strength
- `max_iter`: Maximum iterations for coordinate descent
- `tol`: Convergence tolerance

**Mathematical Form:**
```
minimize ||y - Xβ||² + λ||β||₁
```

---

### ElasticNetRegression

```julia
ElasticNetRegression(; λ::Float64=1.0, α::Float64=0.5, max_iter::Int=1000)
```

Elastic Net with combined L1 and L2 penalties.

**Parameters:**
- `λ`: Overall regularization strength
- `α`: Mixing parameter (0 = Ridge, 1 = LASSO)
- `max_iter`: Maximum iterations

**Mathematical Form:**
```
minimize ||y - Xβ||² + λ(α||β||₁ + (1-α)||β||²)
```

---

### PCRegression - Principal Components Regression

```julia
PCRegression(; n_components::Int=2)
```

Regression using principal component scores.

**Parameters:**
- `n_components`: Number of principal components to use

---

### PLSRegression - Partial Least Squares

```julia
PLSRegression(; n_components::Int=2)
```

Partial least squares regression.

**Parameters:**
- `n_components`: Number of latent components

**Attributes (after fitting):**
- `x_loadings`: X loadings matrix
- `y_loadings`: Y loadings matrix
- `x_scores`: X scores matrix

---

## Linear Methods for Classification (Chapter 4)

### LDA - Linear Discriminant Analysis

```julia
LDA()
```

Fisher's linear discriminant analysis for classification.

**Attributes (after fitting):**
- `class_means`: Mean vector for each class
- `pooled_cov`: Pooled covariance matrix
- `priors`: Class prior probabilities
- `classes`: Unique class labels

---

### QDA - Quadratic Discriminant Analysis

```julia
QDA()
```

Quadratic discriminant analysis with class-specific covariances.

---

### RDA - Regularized Discriminant Analysis

```julia
RDA(; α::Float64=0.5, γ::Float64=0.0)
```

Regularized discriminant analysis interpolating between LDA and QDA.

**Parameters:**
- `α`: LDA-QDA mixing (0 = QDA, 1 = LDA)
- `γ`: Shrinkage toward identity matrix

---

### LogisticRegression

```julia
LogisticRegression(; λ::Float64=0.0, max_iter::Int=100, tol::Float64=1e-6)
```

Logistic regression for binary classification.

**Parameters:**
- `λ`: L2 regularization strength
- `max_iter`: Maximum iterations for optimization
- `tol`: Convergence tolerance

---

### MultinomialLogistic

```julia
MultinomialLogistic(; λ::Float64=0.0, max_iter::Int=100)
```

Multinomial logistic regression for multi-class classification.

---

## Kernel Methods (Chapter 6)

### Kernel Functions

```julia
GaussianKernel(; bandwidth::Float64=1.0)
EpanechnikovKernel()
TricubeKernel()
UniformKernel()
```

### NadarayaWatson

```julia
NadarayaWatson(; bandwidth::Float64=1.0, kernel::AbstractKernel=GaussianKernel())
```

Nadaraya-Watson kernel regression.

---

### LocalLinearRegression

```julia
LocalLinearRegression(; bandwidth::Float64=1.0, kernel::AbstractKernel=GaussianKernel())
```

Local linear regression (first-order local polynomial).

---

### LOESS

```julia
LOESS(; span::Float64=0.75, degree::Int=1)
```

Locally Estimated Scatterplot Smoothing.

**Parameters:**
- `span`: Fraction of data to use for local fits
- `degree`: Polynomial degree (1 = local linear, 2 = local quadratic)

---

### KDE - Kernel Density Estimation

```julia
KDE(; bandwidth::Float64=1.0, kernel::AbstractKernel=GaussianKernel())
```

Univariate kernel density estimation.

---

## Model Selection (Chapter 7)

### Cross-Validation

```julia
kfold_cv(model_fn, X, y; k::Int=5, metric::Function=mse)
loocv(model_fn, X, y; metric::Function=mse)
nested_cv(X, y; outer_k::Int=5, inner_k::Int=3)
time_series_cv(X, y; n_splits::Int=5, min_train_size::Int=20)
```

### Information Criteria

```julia
aic(n, p, rss, σ²)  # Akaike Information Criterion
bic(n, p, rss, σ²)  # Bayesian Information Criterion
aicc(n, p, rss, σ²) # Corrected AIC
mallows_cp(rss, n, p, σ²)  # Mallows' Cp
```

### Bootstrap

```julia
bootstrap_632(X, y; B::Int=100)
bootstrap_632plus(X, y; B::Int=100)
```

---

## Trees and Ensembles (Chapters 9, 10, 15, 16)

### RegressionTree

```julia
RegressionTree(; max_depth::Int=-1, min_samples_split::Int=2,
               min_samples_leaf::Int=1, criterion::SplitCriterion=RSS())
```

CART regression tree.

**Parameters:**
- `max_depth`: Maximum tree depth (-1 for unlimited)
- `min_samples_split`: Minimum samples to split a node
- `min_samples_leaf`: Minimum samples in a leaf
- `criterion`: Split criterion (RSS for regression)

---

### ClassificationTree

```julia
ClassificationTree(; max_depth::Int=-1, min_samples_split::Int=2,
                   criterion::SplitCriterion=GiniIndex())
```

CART classification tree.

**Parameters:**
- `criterion`: Split criterion (GiniIndex() or Entropy())

---

### RandomForestRegressor

```julia
RandomForestRegressor(; n_estimators::Int=100, max_depth::Int=10,
                      max_features::Symbol=:sqrt, min_samples_leaf::Int=1)
```

Random forest for regression.

**Parameters:**
- `n_estimators`: Number of trees
- `max_features`: Features per split (:sqrt, :log2, :all, or Int)

---

### RandomForestClassifier

```julia
RandomForestClassifier(; n_estimators::Int=100, max_depth::Int=10,
                       max_features::Symbol=:sqrt)
```

Random forest for classification.

---

### GradientBoostingRegressor

```julia
GradientBoostingRegressor(; n_estimators::Int=100, learning_rate::Float64=0.1,
                          max_depth::Int=3, loss::Symbol=:squared)
```

Gradient boosting for regression.

**Parameters:**
- `learning_rate`: Shrinkage factor
- `loss`: Loss function (:squared, :absolute, :huber)

---

### GradientBoostingClassifier

```julia
GradientBoostingClassifier(; n_estimators::Int=100, learning_rate::Float64=0.1,
                           max_depth::Int=3)
```

Gradient boosting for classification.

---

### AdaBoostClassifier

```julia
AdaBoostClassifier(; n_estimators::Int=50, learning_rate::Float64=1.0)
```

AdaBoost for classification.

---

## Neural Networks (Chapter 11)

### NeuralNetwork

```julia
NeuralNetwork(; layers::Vector{Int}, activations::Vector{Symbol},
              task::Symbol=:regression)
```

Feedforward neural network.

**Parameters:**
- `layers`: Hidden layer sizes
- `activations`: Activation functions (:sigmoid, :tanh, :relu)
- `task`: :regression or :classification

**Fitting:**
```julia
fit!(nn, X, y; epochs=100, learning_rate=0.01, optimizer=Adam())
```

---

### Optimizers

```julia
SGD(; learning_rate::Float64=0.01, momentum::Float64=0.0)
Adam(; learning_rate::Float64=0.001, β1::Float64=0.9, β2::Float64=0.999)
AdamW(; learning_rate::Float64=0.001, weight_decay::Float64=0.01)
RMSprop(; learning_rate::Float64=0.01, α::Float64=0.99)
```

---

### RBFNetwork

```julia
RBFNetwork(; n_centers::Int=10, σ::Float64=1.0)
```

Radial Basis Function network.

---

## Support Vector Machines (Chapter 12)

### SVC - Support Vector Classification

```julia
SVC(; C::Float64=1.0, kernel::AbstractSVMKernel=RBFKernel())
```

Support vector classification.

**Parameters:**
- `C`: Regularization parameter
- `kernel`: Kernel function

**Methods:**
- `decision_function(model, X)`: Get decision values
- `margin(model)`: Get margin width

---

### MultiClassSVC

```julia
MultiClassSVC(; C::Float64=1.0, kernel::AbstractSVMKernel=RBFKernel())
```

Multi-class SVC using one-vs-one strategy.

---

### SVR - Support Vector Regression

```julia
SVR(; C::Float64=1.0, ε::Float64=0.1, kernel::AbstractSVMKernel=RBFKernel())
```

ε-Support Vector Regression.

**Parameters:**
- `ε`: Epsilon-insensitive tube width

---

### SVM Kernels

```julia
LinearKernel()
RBFKernel(; γ::Float64=1.0)
PolynomialKernel(; degree::Int=3, c::Float64=1.0)
SigmoidKernel(; γ::Float64=1.0, c::Float64=0.0)
```

---

### OneClassSVM

```julia
OneClassSVM(; ν::Float64=0.1, kernel::AbstractSVMKernel=RBFKernel())
```

One-class SVM for anomaly detection.

---

### IsolationForest

```julia
IsolationForest(; n_estimators::Int=100, contamination::Float64=0.1)
```

Isolation forest for anomaly detection.

---

## Prototype Methods (Chapter 13)

### KNNClassifier

```julia
KNNClassifier(; k::Int=5, distance::AbstractDistance=EuclideanDistance())
```

K-Nearest Neighbors classifier.

---

### KNNRegressor

```julia
KNNRegressor(; k::Int=5, distance::AbstractDistance=EuclideanDistance())
```

K-Nearest Neighbors regressor.

---

### Distance Metrics

```julia
EuclideanDistance()
ManhattanDistance()
MinkowskiDistance(p::Real)
MahalanobisDistance(Σ::Matrix)
```

---

### LVQ - Learning Vector Quantization

```julia
LVQ1(; n_prototypes::Int=10, learning_rate::Float64=0.1, max_iter::Int=100)
LVQ21(; n_prototypes::Int=10, window_width::Float64=0.3)
LVQ3(; n_prototypes::Int=10, ε::Float64=0.1)
```

---

## Unsupervised Learning (Chapter 14)

### PCA - Principal Component Analysis

```julia
PCA(; n_components::Int=2)
```

Principal component analysis.

**Attributes (after fitting):**
- `components`: Principal component directions
- `explained_variance`: Variance explained by each component
- `explained_variance_ratio`: Proportion of variance explained
- `mean`: Feature means

**Methods:**
- `transform(model, X)`: Project data
- `inverse_transform(model, X_transformed)`: Reconstruct data

---

### KernelPCA

```julia
KernelPCA(; n_components::Int=2, kernel::Symbol=:rbf, γ::Float64=1.0)
```

Kernel PCA for nonlinear dimensionality reduction.

---

### FastICA

```julia
FastICA(; n_components::Int=2, algorithm::Symbol=:parallel, fun::Symbol=:logcosh)
```

Independent Component Analysis.

**Parameters:**
- `algorithm`: :parallel or :deflation
- `fun`: Nonlinearity function (:logcosh, :exp, :cube)

---

### TSNE

```julia
TSNE(; n_components::Int=2, perplexity::Float64=30.0, n_iter::Int=1000)
```

t-Distributed Stochastic Neighbor Embedding.

---

### KMeans

```julia
KMeans(; n_clusters::Int=3, max_iter::Int=300, init::Symbol=:kmeans_plus_plus)
```

K-Means clustering.

**Attributes (after fitting):**
- `centers`: Cluster centroids
- `labels`: Cluster assignments
- `inertia`: Sum of squared distances to centers

---

### DBSCAN

```julia
DBSCAN(; ε::Float64=0.5, min_samples::Int=5)
```

Density-Based Spatial Clustering.

---

### HierarchicalClustering

```julia
HierarchicalClustering(; linkage::Symbol=:average)
```

Agglomerative hierarchical clustering.

**Parameters:**
- `linkage`: Linkage criterion (:single, :complete, :average, :ward)

---

## Graphical Models (Chapter 17)

### GraphicalLasso

```julia
GraphicalLasso(; λ::Float64=0.1, max_iter::Int=100, tol::Float64=1e-4)
```

Graphical LASSO for sparse precision matrix estimation.

**Attributes (after fitting):**
- `precision`: Estimated precision matrix
- `covariance`: Estimated covariance matrix

**Methods:**
- `get_adjacency_matrix(model)`: Get graph structure
- `get_partial_correlations(model)`: Get partial correlation matrix

---

## High-Dimensional Methods (Chapter 18)

### SureIndependenceScreening

```julia
SureIndependenceScreening(; n_features::Int=20)
```

Sure Independence Screening for ultra-high dimensional data.

---

### SCADRegression

```julia
SCADRegression(; λ::Float64=0.1, a::Float64=3.7, max_iter::Int=100)
```

SCAD penalty regression.

**Parameters:**
- `a`: SCAD parameter (must be > 2, typically 3.7)

---

### MCPRegression

```julia
MCPRegression(; λ::Float64=0.1, γ::Float64=3.0, max_iter::Int=100)
```

Minimax Concave Penalty regression.

**Parameters:**
- `γ`: MCP parameter (must be > 1)

---

## Metrics

### Regression Metrics

```julia
mse(y_true, y_pred)      # Mean Squared Error
rmse(y_true, y_pred)     # Root Mean Squared Error
mae(y_true, y_pred)      # Mean Absolute Error
r2_score(y_true, y_pred) # Coefficient of Determination
```

### Classification Metrics

```julia
accuracy(y_true, y_pred)        # Classification accuracy
precision_score(y_true, y_pred) # Precision
recall(y_true, y_pred)          # Recall/Sensitivity
f1_score(y_true, y_pred)        # F1 Score
confusion_matrix(y_true, y_pred) # Confusion matrix
```

---

## Utility Functions

### Data Preprocessing

```julia
standardize(X)               # Zero mean, unit variance
normalize(X; method=:minmax) # Min-max or L2 normalization
```

### Validation

```julia
partition_indices(n, k)      # K-fold partition
```
