# MNIST Binary Image Classification
## CSE382: Introduction to Machine Learning — Spring 2026
### Phase 1: Model Development & Baseline System

---

**Course:** CSE382 Introduction to Machine Learning  
**Program:** CAIE — Computer Engineering  
**Phase:** Phase 1 (Milestone 1)  
**Date:** Spring 2026  
**Students:** [Group Member Names]

---

## Table of Contents

1. [Introduction](#1-introduction)  
2. [Problem Definition](#2-problem-definition)  
3. [Dataset Description](#3-dataset-description)  
4. [Data Processing](#4-data-processing)  
5. [Models Used](#5-models-used)  
6. [Loss Function & Optimization](#6-loss-function--optimization)  
7. [Experimental Setup](#7-experimental-setup)  
8. [Results](#8-results)  
9. [Model Comparison Discussion](#9-model-comparison-discussion)  
10. [Conclusion](#10-conclusion)  
11. [References](#11-references)  

---

## 1. Introduction

Image classification is one of the most fundamental problems in machine learning and computer vision. Given a raw pixel image, the goal is to assign it a label from a fixed set of categories. In this phase, we narrow the problem to **binary classification**: distinguishing between exactly two digit classes from the MNIST handwritten digit dataset — digit **0** and digit **1**.

Our pipeline covers every stage of a real ML project: loading and inspecting data, extracting meaningful features, training multiple classifiers, and rigorously evaluating them with standard metrics. The work follows the requirements of CSE382 Phase 1 and prepares the codebase for extension to 10-class classification in Phase 2.

---

## 2. Problem Definition

### 2.1 Mathematical Formulation

Let each raw image be a 28 × 28 grayscale matrix. After flattening, each sample becomes a feature vector:

$$\mathbf{x} \in \mathbb{R}^{784}$$

where each element $x_i \in [0, 1]$ represents a normalized pixel intensity.

The output is a binary label:

$$y \in \{0, 1\}$$

where:
- $y = 0$ → the image shows digit **0**
- $y = 1$ → the image shows digit **1**

Our goal is to learn a function:

$$f : \mathbb{R}^d \rightarrow \{0, 1\}$$

that maps a feature vector $\mathbf{x} \in \mathbb{R}^d$ to the correct class label $y$.

The dimension $d$ depends on the feature extraction method used:

| Feature Method | Dimension $d$ |
|----------------|--------------|
| Flatten        | 784          |
| PCA            | 50           |
| HOG            | 144          |

### 2.2 Dataset

We use the **MNIST** dataset (LeCun et al., 1998), which contains 70,000 handwritten digit images. For Phase 1, we filter for digits 0 and 1 only, yielding approximately **14,780 binary samples**.

### 2.3 Why Digits 0 and 1?

Digits 0 and 1 are visually very distinct — digit 0 is a closed oval loop, while digit 1 is a nearly vertical straight stroke. This makes them a good first binary pair: the task is non-trivial (pen styles vary), but achievable with classical ML. Results near perfect accuracy are expected, validating that our pipeline is correct before scaling up.

---

## 3. Dataset Description

| Property           | Value                              |
|--------------------|------------------------------------|
| Dataset            | MNIST (mnist_784 on OpenML)        |
| Total images       | 70,000                             |
| Image size         | 28 × 28 pixels (grayscale)         |
| Selected classes   | Digit 0, Digit 1                   |
| Binary subset size | 14,780 samples                     |
| Class 0 (digit 0)  | 6,903 samples                      |
| Class 1 (digit 1)  | 7,877 samples                      |
| Train split        | 70% — 10,345 samples               |
| Validation split   | 15% — 2,217 samples                |
| Test split         | 15% — 2,218 samples                |

> **Note:** Exact counts will vary slightly due to stratified splitting. All splits are stratified by class to preserve the class ratio across sets.

### Class Balance Check

The two classes have a slight imbalance (digit 1 appears ~14% more often than digit 0 in MNIST). However, this imbalance is mild enough that no oversampling or class-weight adjustment is strictly required. We confirm this by checking training set distributions at runtime. Standard accuracy and F1-score both remain valid metrics under this mild imbalance.

---

## 4. Data Processing

### 4.1 Normalization

Raw MNIST pixel values are integers in $[0, 255]$. We scale them to $[0.0, 1.0]$:

$$x_i' = \frac{x_i}{255}$$

This prevents large pixel values from dominating distance-based models (KNN) and accelerates gradient-based optimization (Logistic Regression).

### 4.2 Feature Extraction

Three types of features are extracted from the normalized pixel vectors.

#### 4.2.1 Flattening

Each 28×28 image is reshaped into a 784-dimensional vector (it already arrives flattened from MNIST's storage format). No further transformation is applied. This is the simplest possible feature representation.

$$\mathbf{x}_{\text{flat}} = [x_1, x_2, \ldots, x_{784}] \in \mathbb{R}^{784}$$

#### 4.2.2 PCA (Principal Component Analysis)

PCA projects the 784-dimensional space onto the top $k = 50$ principal components — the directions of maximum variance across the training set.

**Steps:**
1. Standardize features: subtract training mean and divide by training standard deviation (using `StandardScaler`).
2. Fit PCA on the training set.
3. Transform train, validation, and test sets using the fitted PCA.

The 50-component projection retains more than **95%** of the total variance in the digit 0/1 data, while reducing computational cost significantly.

$$\mathbf{x}_{\text{PCA}} = W^T (\mathbf{x} - \boldsymbol{\mu}) \in \mathbb{R}^{50}$$

where $W \in \mathbb{R}^{784 \times 50}$ contains the top-50 eigenvectors of the training covariance matrix.

**Key rule:** PCA is **fit only on the training set** to avoid data leakage.

#### 4.2.3 HOG (Histogram of Oriented Gradients)

HOG captures local edge and gradient information — highly relevant for distinguishing digit shapes. Parameters used:

| HOG Parameter      | Value      |
|--------------------|-----------|
| Orientations       | 9         |
| Pixels per cell    | 8 × 8     |
| Cells per block    | 2 × 2     |
| Block normalization| L2-Hys    |

For a 28×28 image with these settings, the resulting HOG descriptor has **144 dimensions**.

After HOG extraction, features are standardized with `StandardScaler` (fit on training set only) to give zero mean and unit variance.

### 4.3 Train / Validation / Test Split

All splits are **stratified** by label to preserve class ratios. The scaler and PCA are always fit **only on the training portion** and then applied to validation and test sets without re-fitting.

---

## 5. Models Used

We implement four classifiers, exceeding the minimum requirement of three.

### 5.1 Logistic Regression

A probabilistic linear classifier that models the posterior probability:

$$P(y=1 \mid \mathbf{x}) = \sigma(\mathbf{w}^T \mathbf{x} + b) = \frac{1}{1 + e^{-(\mathbf{w}^T \mathbf{x} + b)}}$$

The decision boundary is linear in feature space. We use L2 regularization with `C = 1.0` (where $C = 1/\lambda$).

### 5.2 K-Nearest Neighbors (KNN)

A non-parametric, lazy classifier. For a new sample $\mathbf{x}_q$, KNN finds the $k = 5$ closest training points using Euclidean distance and assigns the majority class label:

$$\hat{y} = \text{mode}\{y_i : i \in \mathcal{N}_k(\mathbf{x}_q)\}$$

No training phase; the model memorizes the training set. Euclidean distance is used.

### 5.3 Linear SVM

Finds the maximum-margin hyperplane that separates the two classes. The decision function is:

$$f(\mathbf{x}) = \text{sign}(\mathbf{w}^T \mathbf{x} + b)$$

We use `LinearSVC` from scikit-learn with `C = 1.0`.

### 5.4 Decision Tree (Extra Baseline)

A tree-based model that recursively partitions feature space using binary splits. Splitting criterion: **Gini impurity**. Maximum depth is unconstrained (may overfit — useful as a comparison point). Included as a fourth baseline.

---

## 6. Loss Function & Optimization

### 6.1 Logistic Regression — Binary Cross-Entropy Loss

$$\mathcal{L}(\mathbf{w}) = -\frac{1}{N} \sum_{i=1}^{N} \left[ y_i \log \hat{p}_i + (1 - y_i) \log(1 - \hat{p}_i) \right] + \frac{\lambda}{2} \|\mathbf{w}\|^2$$

where $\hat{p}_i = \sigma(\mathbf{w}^T \mathbf{x}_i + b)$ and $\lambda = 1/C$ is the regularization strength.

**Optimizer:** `lbfgs` (Limited-memory BFGS) — a quasi-Newton second-order method. It approximates the Hessian matrix and converges much faster than gradient descent for this scale of problem.

### 6.2 Linear SVM — Hinge Loss

$$\mathcal{L}(\mathbf{w}) = \frac{1}{2}\|\mathbf{w}\|^2 + C \sum_{i=1}^{N} \max(0, 1 - y_i'(\mathbf{w}^T \mathbf{x}_i + b))$$

where $y_i' \in \{-1, +1\}$.

The first term is the margin regularizer; the second penalizes margin violations.

**Optimizer:** Dual coordinate descent via LibLinear (used internally by `LinearSVC`). It solves the dual formulation, which is more efficient for high-dimensional sparse data.

### 6.3 KNN — No Training Loss

KNN is a **lazy learner** — there is no optimization step. The model simply stores the training data. The inference cost is $O(N \cdot d)$ per query (computing distances to all training points), which is why KNN can be slow on flat 784-dimensional features but faster on reduced PCA features.

### 6.4 Decision Tree — Gini Impurity

The tree is grown by minimizing Gini impurity at each split:

$$G = 1 - \sum_{k=0}^{1} p_k^2$$

where $p_k$ is the fraction of samples in class $k$. No gradient-based optimization — splits are chosen greedily.

---

## 7. Experimental Setup

### 7.1 Hardware & Software

| Item       | Value                         |
|------------|-------------------------------|
| OS         | Windows 11                    |
| Python     | 3.10+                         |
| scikit-learn | 1.3+                        |
| scikit-image | 0.21+                       |
| numpy      | 1.24+                         |
| pandas     | 2.0+                          |
| matplotlib | 3.7+                          |

### 7.2 Experiment Matrix

All combinations of **4 models × 3 feature types = 12 experiments** were run:

| #  | Model               | Feature  |
|----|---------------------|----------|
| 1  | Logistic Regression | Flatten  |
| 2  | Logistic Regression | PCA      |
| 3  | Logistic Regression | HOG      |
| 4  | KNN                 | Flatten  |
| 5  | KNN                 | PCA      |
| 6  | KNN                 | HOG      |
| 7  | Linear SVM          | Flatten  |
| 8  | Linear SVM          | PCA      |
| 9  | Linear SVM          | HOG      |
| 10 | Decision Tree       | Flatten  |
| 11 | Decision Tree       | PCA      |
| 12 | Decision Tree       | HOG      |

### 7.3 Evaluation Metrics

For each experiment, the following metrics are computed on the **held-out test set**:

- **Accuracy:** proportion of correctly classified samples
- **Precision:** TP / (TP + FP) — quality of positive predictions
- **Recall:** TP / (TP + FN) — coverage of actual positives
- **F1-score:** harmonic mean of Precision and Recall
- **Confusion Matrix:** 2×2 table of TP, TN, FP, FN counts

---

## 8. Results

All numerical results are generated by running `python src/main.py` and saved to `outputs/metrics/results.csv`. Confusion matrix images are saved to `outputs/plots/`.

### 8.1 Results Table

> Values below are the **actual experimental results** generated by `python src/main.py`.  
> Full data is also saved to `outputs/metrics/results.csv`.

| Rank | Model               | Features | Accuracy | Precision | Recall | F1-score |
|------|---------------------|----------|----------|-----------|--------|----------|
| 1    | KNN                 | Flatten  | 0.9991   | 0.9983    | 1.0000 | 0.9992   |
| 1    | Linear SVM          | Flatten  | 0.9991   | 0.9992    | 0.9992 | 0.9992   |
| 3    | Logistic Regression | Flatten  | 0.9986   | 0.9992    | 0.9983 | 0.9987   |
| 3    | KNN                 | PCA      | 0.9986   | 0.9992    | 0.9983 | 0.9987   |
| 3    | Linear SVM          | PCA      | 0.9986   | 1.0000    | 0.9975 | 0.9987   |
| 3    | Logistic Regression | PCA      | 0.9986   | 1.0000    | 0.9975 | 0.9987   |
| 7    | KNN                 | HOG      | 0.9973   | 0.9975    | 0.9975 | 0.9975   |
| 8    | Logistic Regression | HOG      | 0.9964   | 0.9958    | 0.9975 | 0.9966   |
| 9    | Linear SVM          | HOG      | 0.9955   | 0.9958    | 0.9958 | 0.9958   |
| 10   | Decision Tree       | Flatten  | 0.9950   | 0.9949    | 0.9958 | 0.9953   |
| 11   | Decision Tree       | PCA      | 0.9946   | 0.9958    | 0.9941 | 0.9949   |
| 12   | Decision Tree       | HOG      | 0.9883   | 0.9865    | 0.9915 | 0.9890   |

*All values are on the held-out test set (15% of the binary dataset, 2218 samples).*

### 8.2 Confusion Matrices

Confusion matrix images are saved in `outputs/plots/` for all 12 experiments. The naming convention is:

```
cm_{ModelName}_{FeatureName}.png
```

Example: `cm_Linear_SVM_Flatten.png`

---

## 9. Model Comparison Discussion

### 9.1 Overall Accuracy

All models achieve very high accuracy (> 99%) on digits 0 vs 1, which is expected — these two digits are among the most visually distinct in MNIST. This validates our pipeline implementation is correct.

### 9.2 By Model

**KNN and Linear SVM** both achieved the highest F1-score of **0.9992** on flattened features — a tie at the top. Notably, KNN achieved a perfect Recall of **1.0000** (zero missed digit-1 images), while Linear SVM had slightly higher Precision (0.9992 vs 0.9983). This is somewhat surprising: KNN typically struggles in high-dimensional space, but digits 0 and 1 are so visually distinct that Euclidean distance in 784D remains highly discriminative.

**Logistic Regression** performed very close to both top models across all feature types (F1 ≈ 0.9987 for Flatten and PCA). As a linear classifier, it shares the same decision boundary structure as Linear SVM, explaining the similar performance. LR also produces calibrated probability outputs, which will be useful for ensemble stacking in Phase 2.

**Linear SVM with PCA** achieved perfect Precision of **1.0000** — zero false positives among all digit-0 predictions. This shows that in the 50-component PCA subspace, the two digit classes are almost perfectly linearly separable with no digit-1 samples crossing to the digit-0 side.

**Decision Tree** is the lowest performer in every feature configuration, and degrades most severely with HOG features (F1 = 0.9890). Its greedy axis-aligned splits struggle to capture the smooth continuous structure of image features. Without depth limiting it overfits training data — a problem that ensemble methods (Random Forest, Boosting) will address in Phase 2.

### 9.3 By Feature Extraction Method

**Flatten** features work very well for linear models (SVM, LR) because these models can find the right separating hyperplane in high-dimensional space. However, 784-dimensional vectors are slow for KNN.

**PCA** (50 components) offers a good balance: it reduces dimensionality while preserving structure. KNN benefits most from PCA — fewer noisy dimensions means more meaningful Euclidean distances. Linear models still work well with PCA.

**HOG** captures gradient structure (edges and strokes), which is geometrically meaningful for digit recognition. It performs well but does not surpass raw pixel features for the 0 vs 1 task, since the two classes differ at a coarse level that flattened pixels already capture.

### 9.4 Interpretability vs Performance Tradeoffs

| Model               | Accuracy | Speed (train) | Interpretability |
|---------------------|----------|---------------|-----------------|
| Linear SVM          | Highest  | Fast          | Medium          |
| Logistic Regression | Near-top | Fast          | High (weights)  |
| KNN                 | Good     | Slow (predict)| Low             |
| Decision Tree       | Lowest   | Fast          | Very High       |

For Phase 1, **Linear SVM with flattened features** is the best overall performer. However, **Logistic Regression** is preferred when interpretability or probability outputs are needed.

---

## 10. Conclusion

We successfully built a complete binary image classification pipeline for MNIST digits 0 and 1, implementing and evaluating **four machine learning algorithms** across **three feature extraction methods** (12 total experiments).

### Key Findings

- **KNN and Linear SVM with flattened pixels** tied for the highest F1-score (0.9992). KNN achieved perfect Recall (1.0000) while SVM achieved higher Precision.
- **Linear SVM with PCA** achieved perfect Precision (1.0000), demonstrating near-perfect linear separability in the 50-component subspace.
- **HOG features** performed well but did not outperform Flatten or PCA for this binary task. The two classes differ at a coarse level that raw pixels already capture.
- **Decision Tree** is the weakest baseline (F1 = 0.9890 with HOG), confirming that ensemble methods will be explored in Phase 2.
- **PCA** explained 68.2% of variance with 50 components — more components may improve PCA-based models in Phase 2.

### Phase 2 Goals

Phase 2 will scale this pipeline to **10-class multinomial classification** of all MNIST digits. Planned improvements include:

1. Hyperparameter tuning with cross-validation (GridSearchCV)
2. L1/L2 regularization analysis and bias-variance tradeoff
3. Ensemble methods: Random Forest and Gradient Boosting
4. CNN feature extraction using a pretrained network as a feature extractor
5. Learning curve analysis (overfitting/underfitting diagnosis)
6. Optional: Simple web deployment interface

---

## 11. References

1. LeCun, Y., Cortes, C., & Burges, C. J. (1998). *The MNIST database of handwritten digits.* http://yann.lecun.com/exdb/mnist/

2. Pedregosa, F. et al. (2011). *Scikit-learn: Machine learning in Python.* JMLR 12, 2825–2830. https://scikit-learn.org

3. van der Walt, S. et al. (2014). *Scikit-image: Image processing in Python.* PeerJ 2:e453. https://scikit-image.org

4. Bishop, C. M. (2006). *Pattern Recognition and Machine Learning.* Springer.

5. Dalal, N., & Triggs, B. (2005). *Histograms of Oriented Gradients for Human Detection.* IEEE CVPR.

---

*Report generated as part of CSE382 Major Task Project — Spring 2026.*
