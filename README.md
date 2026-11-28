# AI & Machine Learning Journey

A living repository documenting my progression from classical Machine Learning fundamentals to Deep Learning, PyTorch, and building Large Language Models from scratch.

Instead of treating ML libraries as black boxes, the focus of this repo is **first-principles implementation**—writing core algorithms, cost functions, and optimization loops from scratch in Python/NumPy before scaling up to frameworks like Scikit-Learn and PyTorch.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat&logo=pandas&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Upcoming-EE4C2C?style=flat&logo=pytorch&logoColor=white)

---

## Learning Roadmap

### Phase 1: Classical Machine Learning Foundations *(In Progress)*
- **Andrew Ng — Machine Learning Specialization (Coursera)**
  - [x] Course 1, Week 1: Univariate Linear Regression, Cost Functions, & Gradient Descent
  - [ ] Course 1, Week 2: Multiple Linear Regression, Vectorization, & Feature Scaling
  - [ ] Course 1, Week 3: Logistic Regression, Classification, & Regularization
  - [ ] Course 2: Advanced Learning Algorithms (Neural Networks, Decision Trees, XGBoost)
  - [ ] Course 3: Unsupervised Learning, Recommenders, & Reinforcement Learning
- **Data Manipulation & EDA**
  - [ ] Kaggle Pandas & Data Cleaning Drills

### Phase 2: Deep Learning & PyTorch *(Planned)*
- **Learn PyTorch for Deep Learning (Daniel Bourke)**
  - [ ] PyTorch Tensors & Workflows
  - [ ] Neural Network Classification & Computer Vision (CNNs)
  - [ ] Custom Datasets, Transfer Learning, & Experiment Tracking

### Phase 3: Transformers & LLMs from Scratch *(Planned)*
- **Andrej Karpathy — Neural Networks: Zero to Hero**
  - [ ] Micrograd (Autograd Engine from Scratch)
  - [ ] Makemore (Character-Level Language Models & Backprop)
  - [ ] Building a GPT (Self-Attention & Transformer Architecture)
- **Sebastian Raschka — Build an LLM from Scratch**
  - [ ] Tokenization, Embeddings, Pretraining, & Fine-Tuning

### Phase 4: End-to-End Projects & Scaling *(Planned)*
- [ ] Custom Data Pipelines (Scraping, Cleaning, & Tokenizing Large Datasets)
- [ ] Training & Deploying Original Models

---

## Repository Structure

```text
ai-ml-journey/
├── 01-ml-specialization/
│   ├── c1-supervised-ml/
│   │   ├── w1-linear-regression/
│   │   │   ├── linear_regression_basic.py
│   │   │   ├── study_hours_regression.py
│   │   │   ├── car_resale_negative_slope.py
│   │   │   ├── synthetic_noisy_regression.py
│   │   │   └── house_prices_feature_scaling.py
│   │   ├── w2-multiple-linear-regression/
│   │   └── w3-logistic-regression/
│   ├── c2-advanced-algorithms/
│   └── c3-unsupervised-rl/
├── 02-pandas-and-eda/
├── 03-pytorch-deep-learning/
├── 04-llms-from-scratch/
├── projects/
├── requirements.txt
└── README.md
```

---

## From-Scratch Implementations Log

| Topic | Implementation | Key Concepts Practiced | Status |
| :--- | :--- | :--- | :--- |
| **Linear Regression (1D)** | Pure NumPy | MSE Cost Function, Batch Gradient Descent, Simultaneous Updates | Done |
| **Gradient Descent Behavior** | Custom Experiments | Negative Slopes, Noisy Data Convergence, Learning Rate Overflow | Done |
| **Feature Scaling** | Z-Score Normalization | Taming Exploding Gradients, Unscaling Learned Parameters | Done |
| **Multiple Linear Regression** | Vectorized NumPy | Dot Products, Matrix Operations, Multi-Feature Scaling | Next |
| **Logistic Regression** | Pure NumPy | Sigmoid Function, Binary Cross-Entropy Loss, Regularization | Upcoming |

---

## Setup & Usage

1. **Clone the repository:**
   ```bash
   git clone https://github.com/<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install numpy pandas matplotlib scikit-learn
   ```

4. **Run any script:**
   ```bash
   python 01-ml-specialization/c1-supervised-ml/w1-linear-regression/house_prices_feature_scaling.py
   ```

---

## Core Resources
- [Machine Learning Specialization — Andrew Ng](https://www.coursera.org/specializations/machine-learning-introduction)
- [Learn PyTorch for Deep Learning — Daniel Bourke](https://www.learnpytorch.io/)
- [Neural Networks: Zero to Hero — Andrej Karpathy](https://karpathy.ai/zero-to-hero.html)
- [Stanford CS229 (Reference)](https://cs229.stanford.edu/)