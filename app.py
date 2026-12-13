import numpy as np
import plotly.graph_objects as go
import streamlit as st
from sklearn.datasets import make_circles, make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="Neural Descent Lab | Optimizer & Boundary Simulator",
    layout="wide",
)

# --- Custom Styling ---
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Neural Descent Lab: Optimization & Decision Boundary Simulator")
st.caption(
    "Interactive Neural Network Playground built from scratch in NumPy to visualize "
    "gradient descent dynamics, regularization, and non-linear feature learning."
)

# --- Sidebar Controls ---
with st.sidebar:
    st.header("1. Dataset & Noise")
    dataset_type = st.selectbox(
        "Dataset Geometry", ["Concentric Circles", "Two Moons", "XOR Quadrants", "Gaussian Spiral"]
    )
    n_samples = st.slider("Sample Size", 100, 600, 300, step=50)
    noise_level = st.slider("Noise Level", 0.0, 0.45, 0.15, step=0.05)
    seed = st.number_input("Random Seed", value=42, step=1)

    st.header("2. Architecture & Regularization")
    hidden_neurons = st.slider("Hidden Layer Neurons", 2, 16, 8)
    activation_name = st.selectbox("Activation Function", ["Tanh", "ReLU", "Sigmoid"])
    reg_type = st.selectbox("Regularization", ["None", "L2 (Ridge)", "L1 (Lasso)"])
    reg_lambda = st.slider("Regularization Rate (λ)", 0.0, 0.1, 0.005, step=0.005, format="%.3f")

    st.header("3. Optimization Hyperparameters")
    optimizer = st.selectbox("Optimizer", ["Adam", "Momentum", "SGD"])
    learning_rate = st.select_slider(
        "Learning Rate (η)", options=[0.001, 0.005, 0.01, 0.03, 0.05, 0.1, 0.3], value=0.03
    )
    epochs = st.slider("Training Epochs", 50, 1000, 350, step=50)


# --- Dataset Generator ---
@st.cache_data
def generate_data(kind: str, n: int, noise: float, rng_seed: int):
    rng = np.random.default_rng(rng_seed)
    if kind == "Concentric Circles":
        X, y = make_circles(n_samples=n, noise=noise, factor=0.45, random_state=rng_seed)
    elif kind == "Two Moons":
        X, y = make_moons(n_samples=n, noise=noise, random_state=rng_seed)
    elif kind == "XOR Quadrants":
        X = rng.uniform(-1.5, 1.5, size=(n, 2))
        y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)
        X += rng.normal(0, noise, size=X.shape)
    else:  # Gaussian Spiral
        n_half = n // 2
        theta = np.sqrt(rng.uniform(0, 1, n_half)) * 2.5 * np.pi
        r_a = 2 * theta + np.pi
        data_a = np.column_stack([np.cos(theta) * r_a, np.sin(theta) * r_a]) + rng.normal(
            0, noise * 5, (n_half, 2)
        )
        r_b = -2 * theta - np.pi
        data_b = np.column_stack([np.cos(theta) * r_b, np.sin(theta) * r_b]) + rng.normal(
            0, noise * 5, (n_half, 2)
        )
        X = np.vstack([data_a, data_b])
        y = np.hstack([np.zeros(n_half, dtype=int), np.ones(n_half, dtype=int)])

    X = StandardScaler().fit_transform(X)
    return train_test_split(X, y, test_size=0.25, random_state=rng_seed)


# --- NumPy 2-Layer Neural Network Engine ---
def activate(z, kind):
    if kind == "Tanh":
        return np.tanh(z)
    if kind == "ReLU":
        return np.maximum(0, z)
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20, 20)))


def activate_deriv(z, a, kind):
    if kind == "Tanh":
        return 1.0 - a**2
    if kind == "ReLU":
        return (z > 0).astype(float)
    return a * (1.0 - a)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20, 20)))


def train_network(
    X_train, y_train, X_test, y_test, h_dim, act, opt, lr, n_epochs, r_type, r_lam, rng_seed
):
    rng = np.random.default_rng(rng_seed)
    n_samples_train, in_dim = X_train.shape
    y_tr = y_train.reshape(-1, 1)
    y_te = y_test.reshape(-1, 1)

    scale1 = np.sqrt(2.0 / in_dim) if act == "ReLU" else np.sqrt(1.0 / in_dim)
    W1 = rng.normal(0, scale1, (in_dim, h_dim))
    b1 = np.zeros((1, h_dim))
    W2 = rng.normal(0, np.sqrt(1.0 / h_dim), (h_dim, 1))
    b2 = np.zeros((1, 1))

    # Optimizer states
    params = [W1, b1, W2, b2]
    v = [np.zeros_like(p) for p in params]
    m = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    train_losses, test_losses, grad_norms = [], [], []

    for epoch in range(1, n_epochs + 1):
        # Forward pass
        z1 = X_train @ W1 + b1
        a1 = activate(z1, act)
        z2 = a1 @ W2 + b2
        y_hat = sigmoid(z2)

        # Binary cross-entropy + regularization
        bce = -np.mean(y_tr * np.log(y_hat + 1e-9) + (1 - y_tr) * np.log(1 - y_hat + 1e-9))
        reg_penalty = 0.0
        if r_type == "L2 (Ridge)":
            reg_penalty = 0.5 * r_lam * (np.sum(W1**2) + np.sum(W2**2))
        elif r_type == "L1 (Lasso)":
            reg_penalty = r_lam * (np.sum(np.abs(W1)) + np.sum(np.abs(W2)))
        train_losses.append(bce + reg_penalty)

        # Validation loss
        y_hat_te = sigmoid(activate(X_test @ W1 + b1, act) @ W2 + b2)
        test_bce = -np.mean(
            y_te * np.log(y_hat_te + 1e-9) + (1 - y_te) * np.log(1 - y_hat_te + 1e-9)
        )
        test_losses.append(test_bce)

        # Backpropagation
        dz2 = (y_hat - y_tr) / n_samples_train
        dW2 = a1.T @ dz2
        db2 = np.sum(dz2, axis=0, keepdims=True)

        da1 = dz2 @ W2.T
        dz1 = da1 * activate_deriv(z1, a1, act)
        dW1 = X_train.T @ dz1
        db1 = np.sum(dz1, axis=0, keepdims=True)

        if r_type == "L2 (Ridge)":
            dW2 += r_lam * W2
            dW1 += r_lam * W1
        elif r_type == "L1 (Lasso)":
            dW2 += r_lam * np.sign(W2)
            dW1 += r_lam * np.sign(W1)

        grads = [dW1, db1, dW2, db2]
        grad_norms.append(float(np.linalg.norm(dW1) + np.linalg.norm(dW2)))

        # Parameter updates
        for i in range(4):
            if opt == "SGD":
                params[i] -= lr * grads[i]
            elif opt == "Momentum":
                v[i] = 0.9 * v[i] - lr * grads[i]
                params[i] += v[i]
            elif opt == "Adam":
                m[i] = beta1 * m[i] + (1 - beta1) * grads[i]
                v[i] = beta2 * v[i] + (1 - beta2) * (grads[i] ** 2)
                m_hat = m[i] / (1 - beta1**epoch)
                v_hat = v[i] / (1 - beta2**epoch)
                params[i] -= lr * m_hat / (np.sqrt(v_hat) + eps)

    return params, train_losses, test_losses, grad_norms


X_train, X_test, y_train, y_test = generate_data(dataset_type, n_samples, noise_level, int(seed))
params, train_losses, test_losses, grad_norms = train_network(
    X_train,
    y_train,
    X_test,
    y_test,
    hidden_neurons,
    activation_name,
    optimizer,
    learning_rate,
    epochs,
    reg_type,
    reg_lambda,
    int(seed),
)
W1, b1, W2, b2 = params


def predict_proba(X_in):
    return sigmoid(activate(X_in @ W1 + b1, activation_name) @ W2 + b2).ravel()


train_acc = np.mean((predict_proba(X_train) >= 0.5) == y_train)
test_acc = np.mean((predict_proba(X_test) >= 0.5) == y_test)
active_weights = np.mean(np.abs(np.concatenate([W1.ravel(), W2.ravel()])) > 0.05) * 100

# --- Top KPI Metrics ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Train Accuracy", f"{train_acc * 100:.1f}%")
col2.metric("Test Accuracy", f"{test_acc * 100:.1f}%", delta=f"{(test_acc - train_acc) * 100:.1f}% gap")
col3.metric("Final Validation Loss", f"{test_losses[-1]:.4f}")
col4.metric("Active Weights (>0.05)", f"{active_weights:.0f}%")

# --- Visualizations ---
left_col, right_col = st.columns([1.15, 1])

with left_col:
    st.subheader("Learned Non-Linear Decision Boundary")
    pad = 0.5
    x_min, x_max = X_train[:, 0].min() - pad, X_train[:, 0].max() + pad
    y_min, y_max = X_train[:, 1].min() - pad, X_train[:, 1].max() + pad
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 140), np.linspace(y_min, y_max, 140))
    grid_probs = predict_proba(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    fig_boundary = go.Figure()
    fig_boundary.add_trace(
        go.Contour(
            x=np.linspace(x_min, x_max, 140),
            y=np.linspace(y_min, y_max, 140),
            z=grid_probs,
            colorscale="RdBu",
            opacity=0.65,
            contours=dict(start=0, end=1, size=0.1),
            colorbar=dict(title="P(Class 1)"),
        )
    )
    fig_boundary.add_trace(
        go.Scatter(
            x=X_train[:, 0],
            y=X_train[:, 1],
            mode="markers",
            name="Train Set",
            marker=dict(
                color=y_train,
                colorscale=[[0, "#b2182b"], [1, "#2166ac"]],
                size=7,
                line=dict(width=1, color="white"),
            ),
        )
    )
    fig_boundary.add_trace(
        go.Scatter(
            x=X_test[:, 0],
            y=X_test[:, 1],
            mode="markers",
            name="Test Set",
            marker=dict(
                symbol="diamond",
                color=y_test,
                colorscale=[[0, "#b2182b"], [1, "#2166ac"]],
                size=8,
                line=dict(width=1.2, color="black"),
            ),
        )
    )
    fig_boundary.update_layout(
        height=440,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis_title="Feature X1 (Standardized)",
        yaxis_title="Feature X2 (Standardized)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_boundary, use_container_width=True)

with right_col:
    st.subheader("Loss Convergence & Gradient Norm")
    epoch_axis = list(range(1, epochs + 1))
    fig_loss = go.Figure()
    fig_loss.add_trace(go.Scatter(x=epoch_axis, y=train_losses, name="Train Loss", line=dict(width=2.5)))
    fig_loss.add_trace(
        go.Scatter(x=epoch_axis, y=test_losses, name="Validation Loss", line=dict(width=2.5, dash="dash"))
    )
    fig_loss.update_layout(
        height=215,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis_title="Epoch",
        yaxis_title="Binary Cross-Entropy",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_loss, use_container_width=True)

    fig_grad = go.Figure()
    fig_grad.add_trace(
        go.Scatter(
            x=epoch_axis,
            y=grad_norms,
            name="Gradient L2 Norm",
            line=dict(color="#ff7f0e", width=2),
            fill="tozeroy",
        )
    )
    fig_grad.update_layout(
        height=205,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis_title="Epoch",
        yaxis_title="||∇W||₂ Norm",
    )
    st.plotly_chart(fig_grad, use_container_width=True)

# --- Weight Distribution & Diagnostic Insight ---
st.subheader("Learned Parameter Distribution & Diagnostic Analysis")
w_col1, w_col2 = st.columns([1, 1.3])
with w_col1:
    all_weights = np.concatenate([W1.ravel(), W2.ravel()])
    fig_hist = go.Figure(data=[go.Histogram(x=all_weights, nbinsx=25, marker_color="#4c78a8")])
    fig_hist.update_layout(
        height=220,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis_title="Weight Value",
        yaxis_title="Count",
    )
    st.plotly_chart(fig_hist, use_container_width=True)

with w_col2:
    st.markdown(
        f"""
        **Current Run Summary:**
        * **Architecture:** `2 → {hidden_neurons} ({activation_name}) → 1 (Sigmoid)`
        * **Optimization:** `{optimizer}` at learning rate `η = {learning_rate}` for `{epochs}` epochs.
        * **Regularization Effect:** `{reg_type}` (`λ = {reg_lambda}`) keeps `{active_weights:.0f}%` of weights above `0.05` magnitude, controlling boundary smoothness and preventing variance overfitting on noisy points.
        """
    )
