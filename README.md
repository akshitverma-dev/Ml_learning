# Machine Learning Learning Log (`Ml_learning`)

A hands-on repository tracking my journey through machine learning—moving from foundational algorithms built from scratch in NumPy to applied machine learning and deep learning using **Scikit-Learn** and **PyTorch**.

---

## Primary Curriculum & Resources

* **Current Primary Book:** *Machine Learning with PyTorch and Scikit-Learn* by Sebastian Raschka, Yuxi (Hayden) Liu, and Vahid Mirjalili
* **Prior Foundations:** Andrew Ng's *Machine Learning Specialization* (Supervised ML: Linear & Logistic Regression, Gradient Descent, Feature Scaling)

---

## Repository Structure

```text
Ml_learning/
├── ML/
│   ├── Linear_Regression/
│   │   ├── linear regression.py
│   │   ├── mulivariable_linear_regression.py
│   │   ├── Car Age vs. Resale Value.py
│   │   ├── Raw Square Feet vs. Price.py
│   │   ├── Study Hours vs. Exam Score.py
│   │   ├── Synthetic Noisy Dataset.py
│   │   ├── The FPS Predictor.py
│   │   ├── The Study Session Metric.py
│   │   ├── thermal_throtling_numpy.py
│   │   ├── thermal_throtling_scikit-learn.py
│   │   └── using_Scikit_learn.py
│   ├── Logistic Regression/
│   │   └── cost_function.py
│   └── Perceptron/
│       └── ...
└── README.md
```

---

## Topics & Progress

### 1. Foundations (NumPy & Initial Scikit-Learn)

* **Linear Regression:** Univariate and multivariable implementations from scratch using NumPy (`linear regression.py`, `mulivariable_linear_regression.py`), cost function optimization via gradient descent, and feature scaling experiments (`Raw Square Feet vs. Price.py`, `thermal_throtling_numpy.py`).
* **Scikit-Learn Comparisons:** Benchmarking custom NumPy implementations against `scikit-learn` (`using_Scikit_learn.py`, `thermal_throtling_scikit-learn.py`).
* **Logistic Regression:** Binary classification cost function implementation (`cost_function.py`).

### 2. Machine Learning with Scikit-Learn *(In Progress — Raschka)*

* **Perceptron & Linear Classifiers (`ML/Perceptron/`):** Implementing Rosenblatt's Perceptron and Adaline (Adaptive Linear Neurons) from scratch in NumPy and comparing with Scikit-Learn.
* **Classifiers with Scikit-Learn:** Logistic Regression, Support Vector Machines (SVMs), Decision Trees, Random Forests, and K-Nearest Neighbors (KNN).
* **Data Preprocessing & Dimensionality Reduction:** Feature scaling, feature selection, Principal Component Analysis (PCA), and Linear Discriminant Analysis (LDA).
* **Model Evaluation & Pipelines:** Cross-validation, hyperparameter tuning, and scikit-learn `Pipeline` workflows.

### 3. Deep Learning with PyTorch *(Upcoming — Raschka)*

* Parallelizing neural network training with PyTorch (`torch.Tensor`, `Dataset`, `DataLoader`, `torch.nn`)
* Deep Convolutional Neural Networks (CNNs) for image classification
* Recurrent Neural Networks (RNNs) for sequential data
* Transformers & attention mechanisms
* Generative Adversarial Networks (GANs) and Graph Neural Networks (GNNs)

---

## Tech Stack

* **Language:** Python 3
* **Core Libraries:** NumPy, Pandas, Matplotlib, Scikit-Learn, PyTorch
* **Environment:** Linux (Fedora Workstation) / VS Code
