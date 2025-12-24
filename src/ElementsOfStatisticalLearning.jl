"""
    ElementsOfStatisticalLearning

A comprehensive Julia implementation of statistical learning methods from
"The Elements of Statistical Learning: Data Mining, Inference, and Prediction"
by Trevor Hastie, Robert Tibshirani, and Jerome Friedman (Second Edition).

This package provides production-ready implementations of all major algorithms
presented in the textbook, with extensive documentation connecting the code
to the mathematical foundations.

# Main Features

## Supervised Learning (Chapters 2-4)
- Linear regression with various regularization methods
- Classification methods (LDA, QDA, Logistic Regression)
- Subset selection and shrinkage methods

## Basis Expansions (Chapter 5)
- Polynomial and piecewise polynomial regression
- Regression splines and smoothing splines
- Reproducing kernel Hilbert spaces

## Kernel Methods (Chapter 6)
- Kernel density estimation
- Local regression (loess, lowess)
- Kernel smoothing

## Model Assessment (Chapter 7)
- Cross-validation methods
- Bootstrap methods
- Information criteria (AIC, BIC)

## Model Inference and Averaging (Chapter 8)
- Bootstrap inference
- Bayesian methods
- Model averaging and stacking

## Tree-Based Methods (Chapters 9-10, 15-16)
- CART decision trees
- Random forests
- Gradient boosting
- AdaBoost

## Neural Networks (Chapter 11)
- Feedforward neural networks
- Backpropagation
- Regularization techniques

## Support Vector Machines (Chapter 12)
- Linear and kernel SVMs
- Support vector regression

## Prototype Methods (Chapter 13)
- K-nearest neighbors
- Learning vector quantization
- K-means and K-medoids

## Unsupervised Learning (Chapter 14)
- Principal components analysis
- Factor analysis
- Independent component analysis
- Clustering methods

## Graphical Models (Chapter 17)
- Undirected graphical models
- Sparse estimation

## High-Dimensional Methods (Chapter 18)
- LASSO and elastic net
- Compressed sensing
- High-dimensional inference

# Reference

Hastie, T., Tibshirani, R., & Friedman, J. (2009). The Elements of Statistical
Learning: Data Mining, Inference, and Prediction (2nd ed.). Springer.

Available online at: https://hastie.su.domains/ElemStatLearn/
"""
module ElementsOfStatisticalLearning

# Standard library imports
using LinearAlgebra
using Statistics
using Random

# ============================================================================
# Core Infrastructure
# ============================================================================
include("core/types.jl")
include("core/utils.jl")
include("core/metrics.jl")
include("core/data.jl")
include("core/preprocessing.jl")
include("core/validation.jl")

# ============================================================================
# Chapter 2: Overview of Supervised Learning
# ============================================================================
include("supervised/least_squares.jl")
include("supervised/nearest_neighbors.jl")
include("supervised/decision_theory.jl")

# ============================================================================
# Chapter 3: Linear Methods for Regression
# ============================================================================
include("linear/ols.jl")
include("linear/subset_selection.jl")
include("linear/ridge.jl")
include("linear/lasso.jl")
include("linear/elastic_net.jl")
include("linear/pcr.jl")
include("linear/pls.jl")

# ============================================================================
# Chapter 4: Linear Methods for Classification
# ============================================================================
include("linear/indicator_matrix.jl")
include("linear/lda.jl")
include("linear/qda.jl")
include("linear/rda.jl")
include("linear/logistic.jl")
include("linear/separating_hyperplanes.jl")

# ============================================================================
# Chapter 5: Basis Expansions and Regularization
# ============================================================================
include("basis_expansions/polynomial.jl")
include("basis_expansions/splines.jl")
include("basis_expansions/natural_splines.jl")
include("basis_expansions/smoothing_splines.jl")
include("basis_expansions/bsplines.jl")
include("basis_expansions/wavelets.jl")
include("basis_expansions/rkhs.jl")

# ============================================================================
# Chapter 6: Kernel Smoothing Methods
# ============================================================================
include("kernel_methods/kernels.jl")
include("kernel_methods/nadaraya_watson.jl")
include("kernel_methods/local_regression.jl")
include("kernel_methods/local_polynomial.jl")
include("kernel_methods/structured_local.jl")
include("kernel_methods/kernel_density.jl")
include("kernel_methods/mixture_density.jl")

# ============================================================================
# Chapter 7: Model Assessment and Selection
# ============================================================================
include("model_selection/bias_variance.jl")
include("model_selection/crossvalidation.jl")
include("model_selection/bootstrap.jl")
include("model_selection/information_criteria.jl")
include("model_selection/effective_dof.jl")

# ============================================================================
# Chapter 8: Model Inference and Averaging
# ============================================================================
include("inference/bootstrap_inference.jl")
include("inference/bayesian.jl")
include("inference/em_algorithm.jl")
include("inference/mcmc.jl")
include("inference/bagging.jl")
include("inference/stacking.jl")

# ============================================================================
# Chapter 9: Additive Models, Trees, and Related Methods
# ============================================================================
include("trees/gam.jl")
include("trees/cart.jl")
include("trees/prim.jl")
include("trees/mars.jl")
include("trees/hme.jl")

# ============================================================================
# Chapter 10: Boosting and Additive Trees
# ============================================================================
include("boosting/adaboost.jl")
include("boosting/gradient_boosting.jl")
include("boosting/xgboost_basic.jl")
include("boosting/regularization.jl")
include("boosting/interpretation.jl")

# ============================================================================
# Chapter 11: Neural Networks
# ============================================================================
include("neural_networks/feedforward.jl")
include("neural_networks/regularization.jl")
include("neural_networks/optimizers.jl")
include("neural_networks/rbf_networks.jl")
include("neural_networks/projection_pursuit.jl")

# ============================================================================
# Chapter 12: Support Vector Machines and Flexible Discriminants
# ============================================================================
include("svm/kernels.jl")
include("svm/svc.jl")
include("svm/svr.jl")
include("svm/one_class.jl")

# ============================================================================
# Chapter 13: Prototype Methods and Nearest-Neighbors
# ============================================================================
include("prototype_methods/knn.jl")
include("prototype_methods/lvq.jl")

# ============================================================================
# Chapter 14: Unsupervised Learning
# ============================================================================
include("unsupervised/pca.jl")
include("unsupervised/ica.jl")
include("unsupervised/clustering.jl")

# ============================================================================
# Chapter 15: Random Forests
# ============================================================================
include("ensemble/random_forest.jl")
include("ensemble/variable_importance.jl")
include("ensemble/proximity.jl")

# ============================================================================
# Chapter 16: Ensemble Learning
# ============================================================================
include("ensemble/ensemble_methods.jl")
include("ensemble/bumping.jl")

# ============================================================================
# Chapter 17: Undirected Graphical Models
# ============================================================================
include("graphical_models/undirected.jl")

# ============================================================================
# Chapter 18: High-Dimensional Problems
# ============================================================================
include("high_dimensional/sparse_methods.jl")

# ============================================================================
# Exports - Core types and utilities
# ============================================================================
export AbstractModel, SupervisedModel, UnsupervisedModel
export RegressionModel, ClassificationModel
export fit!, predict, predict_proba, transform, fit_transform
export standardize, normalize, is_fitted

# Metrics
export mse, rmse, mae, r2_score
export accuracy, precision_score, recall, f1_score
export confusion_matrix

# Validation utilities
export partition_indices, kfold_cv, loocv

# ============================================================================
# Exports - Linear Methods (Ch 3-4)
# ============================================================================
export OLS, RidgeRegression, LassoRegression, ElasticNetRegression
export PCRegression, PLSRegression
export BestSubsetSelection, ForwardStepwise, BackwardStepwise
export LDA, QDA, RDA
export LogisticRegression, MultinomialLogistic

# ============================================================================
# Exports - Basis Expansions (Ch 5)
# ============================================================================
export PolynomialBasis, SplineBasis, NaturalSplineBasis
export SmoothingSpline, BSplineBasis
export WaveletRegression
export AbstractRKHSKernel, GaussianRBFKernel, MaternKernel
export KernelRidgeRegression, GaussianProcessRegression

# ============================================================================
# Exports - Kernel Methods (Ch 6)
# ============================================================================
export AbstractKernel, GaussianKernel, EpanechnikovKernel, TricubeKernel
export NadarayaWatson, LocalLinearRegression, LOESS
export LocalPolynomialRegression
export KDE, MultivariateKDE
export GaussianMixtureDensity

# ============================================================================
# Exports - Model Selection (Ch 7)
# ============================================================================
export BiasVarianceDecomposition
export gcv, nested_cv, time_series_cv
export bootstrap_632, bootstrap_632plus
export aic, bic, aicc, mallows_cp

# ============================================================================
# Exports - Inference (Ch 8)
# ============================================================================
export bootstrap_ci, bca_confidence_interval
export BayesianLinearRegression, BayesianModelAveraging
export EMGaussianMixture
export MCMCResult, metropolis_hastings, adaptive_metropolis
export gibbs_sampler, hamiltonian_monte_carlo
export BaggingRegressor, BaggingClassifier
export StackedRegressor, StackedClassifier

# ============================================================================
# Exports - Trees (Ch 9)
# ============================================================================
export GAM, GAMClassifier
export PRIM
export MARS
export HierarchicalMixtureOfExperts

# ============================================================================
# Exports - Boosting (Ch 10)
# ============================================================================
export AdaBoostClassifier, AdaBoostRegressor
export GradientBoostingRegressor, GradientBoostingClassifier
export XGBoostModel
export relative_influence, partial_dependence
export friedman_h_statistic, accumulated_local_effects

# ============================================================================
# Exports - Neural Networks (Ch 11)
# ============================================================================
export NeuralNetwork, DenseLayer
export SigmoidActivation, TanhActivation, ReLUActivation, SoftmaxActivation
export SGD, Adam, AdamW, RMSprop
export mlp_regressor, mlp_classifier
export RBFNetwork, RBFNetworkClassifier
export ProjectionPursuitRegression

# ============================================================================
# Exports - SVM (Ch 12)
# ============================================================================
export AbstractSVMKernel, LinearKernel, RBFKernel, PolynomialKernel
export SVC, MultiClassSVC, decision_function
export SVR, NuSVR
export OneClassSVM, SVDD, IsolationForest

# ============================================================================
# Exports - Prototype Methods (Ch 13)
# ============================================================================
export AbstractDistance, EuclideanDistance, ManhattanDistance
export KNNClassifier, KNNRegressor, AdaptiveKNN
export LVQ1, LVQ21, LVQ3, NeuralGas

# ============================================================================
# Exports - Unsupervised Learning (Ch 14)
# ============================================================================
export PCA, KernelPCA, SparsePCA, ProbabilisticPCA, FactorAnalysis
export FastICA, MDS, TSNE
export KMeans, HierarchicalClustering, DBSCAN
export SpectralClustering, GaussianMixtureClustering

# ============================================================================
# Exports - Ensemble Methods (Ch 15-16)
# ============================================================================
export RandomForestRegressor, RandomForestClassifier
export PermutationImportance, ImpurityImportance, variable_importance
export ProximityMatrix, compute_proximity, proximity_mds
export VotingClassifier, AveragingRegressor, MedianRegressor
export mixture_of_experts, diversity_measures
export bumping, bumping_with_comparison, stability_selection

# ============================================================================
# Exports - Graphical Models (Ch 17)
# ============================================================================
export GraphicalLasso, NeighborhoodSelection, GaussianGraphicalModel
export get_adjacency_matrix, get_partial_correlations
export bic_select_lambda, stability_selection_graph

# ============================================================================
# Exports - High-Dimensional Methods (Ch 18)
# ============================================================================
export SureIndependenceScreening, IterativeSIS
export SCADRegression, MCPRegression, DantzigSelector

# Short alias for the module
const ESL = ElementsOfStatisticalLearning

end # module
