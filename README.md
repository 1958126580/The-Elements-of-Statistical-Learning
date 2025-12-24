# ElementsOfStatisticalLearning.jl

A comprehensive Julia implementation of statistical learning methods from "The Elements of Statistical Learning: Data Mining, Inference, and Prediction" by Trevor Hastie, Robert Tibshirani, and Jerome Friedman (Second Edition).

## Overview

This package provides production-ready implementations of all major algorithms presented in the ESL textbook, with extensive documentation connecting the code to the mathematical foundations. It is designed for both educational purposes and practical applications in statistical learning and machine learning.

## Installation

```julia
using Pkg
Pkg.add(url="https://github.com/your-username/ElementsOfStatisticalLearning.jl")
```

Or in development mode:
```julia
Pkg.develop(path="/path/to/ElementsOfStatisticalLearning")
```

## Quick Start

```julia
using ElementsOfStatisticalLearning

# Generate sample data
X = randn(100, 5)
y = X[:, 1] + 0.5 * X[:, 2] + 0.1 * randn(100)

# Fit a Ridge Regression model
model = RidgeRegression(λ=0.1)
fit!(model, X, y)

# Make predictions
ŷ = predict(model, X)

# Evaluate
println("MSE: ", mse(y, ŷ))
println("R²: ", r2_score(y, ŷ))
```

## Features by Chapter

### Chapter 2: Overview of Supervised Learning
- Least squares regression
- K-nearest neighbors
- Decision theory fundamentals

### Chapter 3: Linear Methods for Regression
- **OLS**: Ordinary Least Squares
- **Ridge Regression**: L2 regularization
- **LASSO**: L1 regularization with sparsity
- **Elastic Net**: Combined L1/L2 regularization
- **PCR**: Principal Components Regression
- **PLS**: Partial Least Squares
- **Subset Selection**: Best subset, forward/backward stepwise

### Chapter 4: Linear Methods for Classification
- **LDA**: Linear Discriminant Analysis
- **QDA**: Quadratic Discriminant Analysis
- **RDA**: Regularized Discriminant Analysis
- **Logistic Regression**: Binary and multinomial
- **Separating Hyperplanes**: Perceptron, optimal margin

### Chapter 5: Basis Expansions and Regularization
- **Polynomial Basis**: Multivariate polynomial features
- **Splines**: Cubic, natural, and B-splines
- **Smoothing Splines**: With automatic smoothing selection
- **Wavelets**: Wavelet regression
- **RKHS**: Reproducing Kernel Hilbert Spaces

### Chapter 6: Kernel Smoothing Methods
- **Kernel Functions**: Gaussian, Epanechnikov, Tricube
- **Nadaraya-Watson**: Kernel regression
- **Local Regression**: LOESS/LOWESS
- **KDE**: Kernel Density Estimation

### Chapter 7: Model Assessment and Selection
- **Cross-Validation**: K-fold, LOO, nested, time-series
- **Bootstrap**: .632, .632+ methods
- **Information Criteria**: AIC, BIC, AICc, Mallows' Cp
- **Bias-Variance**: Decomposition analysis

### Chapter 8: Model Inference and Averaging
- **Bootstrap Inference**: Confidence intervals, BCa
- **Bayesian Methods**: Bayesian linear regression, model averaging
- **EM Algorithm**: Gaussian mixtures
- **MCMC**: Metropolis-Hastings, Gibbs sampler, HMC
- **Bagging**: Bootstrap aggregating
- **Stacking**: Model stacking/blending

### Chapter 9: Additive Models, Trees, and Related Methods
- **GAM**: Generalized Additive Models
- **CART**: Classification and Regression Trees
- **PRIM**: Patient Rule Induction Method
- **MARS**: Multivariate Adaptive Regression Splines
- **HME**: Hierarchical Mixtures of Experts

### Chapter 10: Boosting and Additive Trees
- **AdaBoost**: Adaptive Boosting (classification and regression)
- **Gradient Boosting**: Generic gradient boosting framework
- **XGBoost-style**: Regularized gradient boosting
- **Interpretation**: Partial dependence, ICE, SHAP, H-statistic

### Chapter 11: Neural Networks
- **Feedforward Networks**: Multi-layer perceptron
- **Backpropagation**: Automatic differentiation
- **Activations**: Sigmoid, Tanh, ReLU, Softmax
- **Optimizers**: SGD, Adam, AdamW, RMSprop
- **Regularization**: Dropout, BatchNorm, Early Stopping
- **RBF Networks**: Radial Basis Function networks
- **PPR**: Projection Pursuit Regression

### Chapter 12: Support Vector Machines
- **SVC**: Support Vector Classification (binary and multi-class)
- **SVR**: Support Vector Regression (ε-SVR, ν-SVR)
- **Kernels**: Linear, RBF, Polynomial, Sigmoid
- **One-Class SVM**: Anomaly detection
- **SVDD**: Support Vector Data Description
- **Isolation Forest**: Anomaly detection

### Chapter 13: Prototype Methods
- **KNN**: K-Nearest Neighbors (classification and regression)
- **Adaptive KNN**: Variable bandwidth
- **LVQ**: Learning Vector Quantization (LVQ1, LVQ2.1, LVQ3)
- **Neural Gas**: Competitive learning

### Chapter 14: Unsupervised Learning
- **PCA**: Principal Component Analysis and variants
  - Kernel PCA, Sparse PCA, Probabilistic PCA
- **Factor Analysis**: Latent factor models
- **ICA**: Independent Component Analysis (FastICA)
- **MDS**: Multidimensional Scaling
- **t-SNE**: t-Distributed Stochastic Neighbor Embedding
- **Clustering**: K-Means, Hierarchical, DBSCAN, Spectral, GMM

### Chapters 15-16: Random Forests and Ensemble Learning
- **Random Forests**: Classification and regression
- **Variable Importance**: Permutation, impurity-based, SHAP
- **Proximity Matrices**: Visualization, outlier detection
- **Ensemble Methods**: Voting, averaging, stacking
- **Bumping**: Bootstrap model selection
- **Stability Selection**: Variable selection

### Chapter 17: Undirected Graphical Models
- **Graphical LASSO**: Sparse precision estimation
- **Neighborhood Selection**: Graph structure learning
- **Model Selection**: BIC, stability selection

### Chapter 18: High-Dimensional Problems
- **SIS**: Sure Independence Screening
- **SCAD**: Smoothly Clipped Absolute Deviation
- **MCP**: Minimax Concave Penalty
- **Dantzig Selector**: Linear programming approach
- **Debiased LASSO**: High-dimensional inference

## API Design

All models follow a consistent interface:

```julia
# Create model with hyperparameters
model = ModelName(param1=value1, param2=value2)

# Fit to data
fit!(model, X, y)

# Check if fitted
is_fitted(model)

# Predict
ŷ = predict(model, X_new)

# For classifiers: predict probabilities
probs = predict_proba(model, X_new)

# For transformers: transform data
X_transformed = transform(model, X_new)
```

## Examples

### Classification with Random Forest

```julia
using ElementsOfStatisticalLearning
using Random

Random.seed!(42)

# Generate classification data
n = 200
X = randn(n, 5)
y = [X[i, 1] + X[i, 2] > 0 ? 1 : 2 for i in 1:n]

# Fit random forest
rf = RandomForestClassifier(n_estimators=100, max_depth=5)
fit!(rf, X, y)

# Evaluate
ŷ = predict(rf, X)
println("Accuracy: ", accuracy(y, ŷ))

# Feature importance
importance = feature_importance(rf)
println("Feature importance: ", importance)
```

### Dimensionality Reduction with PCA

```julia
# Fit PCA
pca = PCA(n_components=2)
fit!(pca, X)

# Transform data
X_reduced = transform(pca, X)

# Explained variance
println("Explained variance ratio: ", pca.explained_variance_ratio)
```

### Cross-Validation

```julia
# K-fold cross-validation
scores = kfold_cv(RidgeRegression, X, y; k=5, metric=mse)
println("Mean CV error: ", mean(scores))

# With different lambda values
lambdas = [0.01, 0.1, 1.0, 10.0]
for λ in lambdas
    model = RidgeRegression(λ=λ)
    scores = kfold_cv(() -> RidgeRegression(λ=λ), X, y; k=5)
    println("λ=$λ: CV error = ", mean(scores))
end
```

### Neural Network

```julia
# Create MLP for regression
nn = NeuralNetwork(
    layers=[64, 32],
    activations=[:relu, :relu],
    task=:regression
)

# Train with Adam optimizer
fit!(nn, X, y;
    epochs=100,
    learning_rate=0.001,
    optimizer=Adam()
)

ŷ = predict(nn, X)
```

### Support Vector Machine

```julia
# Binary classification with RBF kernel
svc = SVC(C=1.0, kernel=RBFKernel(γ=0.5))
fit!(svc, X, y)

# Decision function values
scores = decision_function(svc, X)

# Multi-class classification
multi_svc = MultiClassSVC(C=1.0)
fit!(multi_svc, X, y_multiclass)
```

### Graphical LASSO

```julia
# Estimate sparse precision matrix
glasso = GraphicalLasso(λ=0.1)
fit!(glasso, X)

# Get adjacency matrix
adj = get_adjacency_matrix(glasso)

# Partial correlations
pcor = get_partial_correlations(glasso)
```

## Type Hierarchy

```
AbstractModel
├── SupervisedModel
│   ├── RegressionModel
│   │   ├── OLS, RidgeRegression, LassoRegression, ...
│   │   ├── RegressionTree, RandomForestRegressor, ...
│   │   └── SVR, NeuralNetwork (regression), ...
│   └── ClassificationModel
│       ├── LDA, QDA, LogisticRegression, ...
│       ├── ClassificationTree, RandomForestClassifier, ...
│       └── SVC, NeuralNetwork (classification), ...
└── UnsupervisedModel
    ├── PCA, KernelPCA, FastICA, ...
    ├── KMeans, DBSCAN, HierarchicalClustering, ...
    └── GraphicalLasso, ...
```

## Testing

Run the test suite:

```julia
using Pkg
Pkg.test("ElementsOfStatisticalLearning")
```

Or run specific tests:
```bash
julia --project=. test/runtests.jl
```

## References

- Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning: Data Mining, Inference, and Prediction* (2nd ed.). Springer.
- Available online: https://hastie.su.domains/ElemStatLearn/

## License

MIT License

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## Acknowledgments

This package was developed as a comprehensive Julia implementation of the algorithms presented in the ESL textbook, intended for both educational and practical use in statistical learning and machine learning applications.
