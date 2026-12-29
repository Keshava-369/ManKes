# Algorithm test results

Made by `python tests/test_algorithms.py`.
Passed = ran on a sample, found the planted pattern, and the exported run.py repeated it.

| Category | Algorithm | Result | Detail |
|---|---|---|---|
| Regression | Simple Linear Regression | Passed | slope 3.33 (made with 3), R² 0.122 |
| Regression | Multiple Linear Regression | Passed | R² 0.979 |
| Regression | Polynomial Regression | Passed | R² 0.979 |
| Regression | Ridge Regression | Passed | R² 0.979 |
| Regression | Lasso Regression | Passed | R² 0.979 |
| Regression | Elastic Net | Passed | R² 0.979 |
| Regression | Decision Tree Regressor | Passed | R² 0.700 |
| Regression | SVR (Support Vector Regression) | Passed | R² 0.933 |
| Classification | Logistic Regression | Passed | Accuracy 0.958 |
| Classification | k-Nearest Neighbours (k-NN) | Passed | Accuracy 0.896 |
| Classification | Naive Bayes (Gaussian) | Passed | Accuracy 0.833 |
| Classification | Naive Bayes (Multinomial) | Passed | Accuracy 0.667 |
| Classification | Naive Bayes (Bernoulli) | Passed | Accuracy 0.708 |
| Classification | SVM (Support Vector Machine) | Passed | Accuracy 0.917 |
| Classification | Decision Tree (CART) | Passed | Accuracy 0.812 |
| Ensemble | Random Forest | Passed | Accuracy 0.917 |
| Ensemble | AdaBoost | Passed | Accuracy 0.875 |
| Ensemble | Gradient Boosting (GBM) | Passed | Accuracy 0.958 |
| Ensemble | XGBoost | Not tested | needs xgboost (not installed here) |
| Ensemble | LightGBM | Not tested | needs lightgbm (not installed here) |
| Ensemble | CatBoost | Not tested | needs catboost (not installed here) |
| Ensemble | Stacking | Passed | Accuracy 0.958 |
| Deep learning | Perceptron | Passed | Accuracy 0.771 |
| Deep learning | MLP (Multi-layer Perceptron) | Passed | Accuracy 0.958 |
| Classification | Decision Tree (ID3) | Passed | Accuracy 0.875, textbook tree reproduced |
| Classification | Decision Tree (C4.5) | Passed | Accuracy 0.771, textbook tree reproduced |
| Clustering | K-Means | Passed | Silhouette 0.834 |
| Clustering | Agglomerative Clustering (Ward and others) | Passed | Silhouette 0.834 |
| Clustering | DBSCAN | Passed | Silhouette 0.675 |
| Clustering | HDBSCAN | Passed | Silhouette 0.834 |
| Clustering | Gaussian Mixture Model (GMM) | Passed | Silhouette 0.834 |
| Dimensionality reduction | PCA | Passed | Variance kept 0.985 |
| Dimensionality reduction | LDA (Linear Discriminant Analysis) | Passed | Accuracy (cross-validated) 1.000 |
| Dimensionality reduction | t-SNE | Passed | Neighbourhoods kept 0.985 |
| Dimensionality reduction | UMAP | Not tested | needs umap (not installed here) |
| Association rules | Apriori | Not tested | needs mlxtend (not installed here) |
| Association rules | FP-Growth | Not tested | needs mlxtend (not installed here) |
| Association rules | Eclat | Passed | found bread -> butter, item sets equal a brute-force count |
| Semi/self-supervised | Self-Training (Pseudo-Labeling) | Passed | Accuracy 0.833 |
| Semi/self-supervised | Label Propagation | Passed | Accuracy 0.722 |
| Semi/self-supervised | Self-Supervised Learning (masked reconstruction) | Passed | Accuracy 0.875 |
| Time series | ARIMA | Passed | MAE 1.020 |
| Time series | SARIMA | Passed | MAE 1.074 |
| Time series | Holt-Winters | Passed | MAE 1.074 |
| Time series | Prophet | Not tested | needs prophet (not installed here) |
| Anomaly detection | Isolation Forest | Passed | Recall 1.000 |
| Anomaly detection | Local Outlier Factor (LOF) | Passed | Recall 1.000 |
| Anomaly detection | One-Class SVM | Passed | Recall 1.000 |
| Anomaly detection | Elliptic Envelope | Passed | Recall 1.000 |
| Anomaly detection | ECOD | Not tested | needs pyod (not installed here) |
| Anomaly detection | COPOD | Not tested | needs pyod (not installed here) |
| Anomaly detection | Deep SVDD | Not tested | needs pyod, torch (not installed here) |
| Anomaly detection | Matrix Profile | Not tested | needs stumpy (not installed here) |
| Recommenders | Collaborative Filtering (Matrix Factorisation / SVD) | Passed | RMSE 0.748 |
| Recommenders | Content-Based Filtering | Passed | Items 30, Average similarity of the closest item 0.778221 |
| Reinforcement learning | Q-Learning | Passed | Success rate 1.000 |
| Reinforcement learning | SARSA | Passed | Success rate 1.000 |
| Reinforcement learning | DQN (Deep Q-Network) | Not tested | needs torch, gymnasium, stable_baselines3 (not installed here) |
| Reinforcement learning | PPO | Not tested | needs torch, gymnasium, stable_baselines3 (not installed here) |
| Reinforcement learning | Actor-Critic (A2C) | Not tested | needs torch, gymnasium, stable_baselines3 (not installed here) |
| Probabilistic/evolutionary | Bayesian Network | Not tested | needs pgmpy (not installed here) |
| Probabilistic/evolutionary | Hidden Markov Model (HMM) | Not tested | needs hmmlearn (not installed here) |
| Probabilistic/evolutionary | Genetic Algorithm (feature selection) | Not tested | needs deap (not installed here) |
| Deep learning | RNN | Not tested | needs torch (not installed here) |
| Deep learning | LSTM | Not tested | needs torch (not installed here) |
| Deep learning | GRU | Not tested | needs torch (not installed here) |
| Deep learning | TCN (Temporal Convolutional Network) | Not tested | needs torch (not installed here) |
| Deep learning | Transformer (text classification) | Not tested | needs torch (not installed here) |
| Deep learning | CNN (Convolutional Neural Network) | Not tested | needs torch (not installed here) |
| Deep learning | Vision Transformer (ViT) | Not tested | needs torch (not installed here) |
| Deep learning | GNN (Graph Neural Network) | Not tested | needs torch (not installed here) |
| Anomaly detection | Anomaly Transformer | Not tested | needs torch (not installed here) |
| Generative | Autoencoder | Passed | Variance rebuilt 0.984 |
| Generative | VAE (Variational Autoencoder) | Not tested | needs torch (not installed here) |
| Generative | GAN (Generative Adversarial Network) | Not tested | needs torch (not installed here) |
| Generative | Diffusion Model (DDPM) | Not tested | needs torch (not installed here) |
| NLP | TF-IDF + Logistic Regression | Passed | Accuracy 1.000 |
| NLP | TF-IDF + Linear SVM | Passed | Accuracy 1.000 |
| NLP | Latent Dirichlet Allocation (topic model) | Passed | 3 planted themes separated (purity 1.00) |
| NLP | NMF (topic model) | Passed | 3 planted themes separated (purity 1.00) |
| NLP | Latent Semantic Analysis (LSA) | Passed | 3 planted themes separable (agreement 1.00) |
| NLP | TextRank (summarisation) | Passed | kept the central sentences, dropped the off-topic ones |
| NLP | Keyword extraction (TF-IDF) | Passed | theme words among the keywords of 92 of 92 texts |
| NLP | Text clustering (TF-IDF + K-Means) | Passed | 3 planted themes separated (purity 1.00) |
| NLP | Similar and duplicate texts (cosine similarity) | Passed | both planted duplicates found |
| NLP | Word2Vec (word embeddings) | Not tested | needs gensim (not installed here) |
| NLP | VADER (sentiment analysis, English) | Not tested | needs vaderSentiment (not installed here) |
