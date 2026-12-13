# neural-descent-visualizer
# Neural Descent Lab — Interactive Optimization & Decision Boundary Simulator

An interactive Data Science & Deep Learning simulation web application inspired by TensorFlow Playground. Built from scratch using **NumPy**, **Streamlit**, and **Plotly**, it visualizes how neural network architectures, activation functions, optimizers, and regularization penalties shape non-linear decision boundaries and gradient norms in real time.

## Features
- **Custom NumPy Backpropagation Engine:** Implements forward pass, analytical derivatives (`Tanh`, `ReLU`, `Sigmoid`), L1/L2 regularization gradients, and `SGD`, `Momentum`, and `Adam` optimizers without black-box frameworks.
- **Non-Linear Benchmark Datasets:** Concentric Circles, Two Moons, XOR Quadrants, and Gaussian Spirals with adjustable sample sizes and noise variance.
- **Real-Time Diagnostics:**
  - 2D probability contour decision boundaries across train/test splits.
  - Training vs. validation binary cross-entropy loss curves.
  - Gradient L2 norm (`||∇W||₂`) tracking to observe vanishing/exploding gradients.
  - Weight magnitude histograms demonstrating L1 sparsity vs. L2 weight decay.

## Local Setup & Installation
```bash
git clone [https://github.com/](https://github.com/)<your-username>/neural-descent-visualizer.git
cd neural-descent-visualizer
pip install -r requirements.txt
streamlit run app.py
