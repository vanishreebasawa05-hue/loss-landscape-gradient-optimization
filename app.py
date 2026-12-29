import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Loss Landscape & Gradient Optimization Engine",
                   page_icon="📉", layout="wide")

# ----------------------- Loss functions and gradients -----------------------
def loss_and_gradient(name, p):
    x, y = float(p[0]), float(p[1])

    if name == "Rosenbrock":
        loss = (1 - x)**2 + 100 * (y - x**2)**2
        grad = np.array([-2 * (1 - x) - 400 * x * (y - x**2),
                         200 * (y - x**2)], dtype=float)

    elif name == "Beale":
        a = 1.5 - x + x*y
        b = 2.25 - x + x*y**2
        c = 2.625 - x + x*y**3
        loss = a*a + b*b + c*c
        dx = 2*a*(-1 + y) + 2*b*(-1 + y**2) + 2*c*(-1 + y**3)
        dy = 2*a*x + 4*b*x*y + 6*c*x*y**2
        grad = np.array([dx, dy], dtype=float)

    else:  # Rastrigin
        loss = 20 + x*x - 10*np.cos(2*np.pi*x) + y*y - 10*np.cos(2*np.pi*y)
        grad = np.array([2*x + 20*np.pi*np.sin(2*np.pi*x),
                         2*y + 20*np.pi*np.sin(2*np.pi*y)], dtype=float)

    return float(loss), grad


# ----------------------------- Optimizers -----------------------------------
def optimize(name, function, start, learning_rate, max_steps, tolerance):
    point = np.array(start, dtype=float)
    path = [point.copy()]
    losses = [loss_and_gradient(function, point)[0]]

    velocity = np.zeros(2)
    second_moment = np.zeros(2)
    first_moment = np.zeros(2)
    beta1, beta2, rho, eps = 0.9, 0.999, 0.9, 1e-8

    for step in range(1, max_steps + 1):
        current_loss, gradient = loss_and_gradient(function, point)
        if not np.all(np.isfinite(gradient)):
            break

        if name == "SGD":
            update = learning_rate * gradient

        elif name == "Momentum":
            velocity = 0.9 * velocity + gradient
            update = learning_rate * velocity

        elif name == "RMSprop":
            second_moment = rho * second_moment + (1-rho) * gradient**2
            update = learning_rate * gradient / (np.sqrt(second_moment) + eps)

        else:  # Adam
            first_moment = beta1 * first_moment + (1-beta1) * gradient
            second_moment = beta2 * second_moment + (1-beta2) * gradient**2
            m_hat = first_moment / (1-beta1**step)
            v_hat = second_moment / (1-beta2**step)
            update = learning_rate * m_hat / (np.sqrt(v_hat) + eps)

        point = point - update
        new_loss, _ = loss_and_gradient(function, point)

        if not np.all(np.isfinite(point)) or not np.isfinite(new_loss) or new_loss > 1e12:
            break

        path.append(point.copy())
        losses.append(new_loss)

        if new_loss < tolerance:
            break

    return np.array(path), np.array(losses)


# ------------------------------- Interface ----------------------------------
st.title("Loss Landscape & Gradient Optimization Comparison Engine")
st.caption("Interactive demonstration of gradient-based optimization on non-convex functions.")

with st.sidebar:
    st.header("Experiment settings")
    function_name = st.selectbox("Loss function", ["Rosenbrock", "Beale", "Rastrigin"])
    start_x = st.number_input("Starting w₁", value=-1.2, min_value=-10.0, max_value=10.0, step=0.1)
    start_y = st.number_input("Starting w₂", value=1.0, min_value=-10.0, max_value=10.0, step=0.1)
    max_steps = st.slider("Maximum iterations", 100, 12000, 12000, 100)
    tolerance = st.select_slider("Stopping tolerance (loss)", options=[1e-4, 1e-6, 1e-8, 1e-10], value=1e-8)
    st.markdown("---")
    st.subheader("Learning rates")
    rates = {
        "SGD": st.number_input("SGD", value=0.001, min_value=0.000001, max_value=1.0, format="%.6f"),
        "Momentum": st.number_input("Momentum", value=0.0005, min_value=0.000001, max_value=1.0, format="%.6f"),
        "RMSprop": st.number_input("RMSprop", value=0.001, min_value=0.000001, max_value=1.0, format="%.6f"),
        "Adam": st.number_input("Adam", value=0.03, min_value=0.000001, max_value=1.0, format="%.6f"),
    }

optimizers = ["SGD", "Momentum", "RMSprop", "Adam"]
results = {}
start = (start_x, start_y)

for opt in optimizers:
    results[opt] = optimize(opt, function_name, start, rates[opt], max_steps, tolerance)

# Grid ranges chosen to show the selected function around the experiment.
if function_name == "Rosenbrock":
    x_range, y_range = (-2.0, 2.0), (-1.0, 3.0)
elif function_name == "Beale":
    x_range, y_range = (-4.5, 4.5), (-4.5, 4.5)
else:
    x_range, y_range = (-5.12, 5.12), (-5.12, 5.12)

xs = np.linspace(*x_range, 130)
ys = np.linspace(*y_range, 130)
X, Y = np.meshgrid(xs, ys)
Z = np.empty_like(X)
for i in range(X.shape[0]):
    for j in range(X.shape[1]):
        Z[i, j] = loss_and_gradient(function_name, (X[i, j], Y[i, j]))[0]
Z_plot = np.clip(Z, 0, np.nanpercentile(Z, 92))

st.subheader("1. Loss landscape")
c1, c2 = st.columns(2)
with c1:
    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(X, Y, Z_plot, cmap="viridis", linewidth=0, antialiased=True)
    ax.set_xlabel("w₁")
    ax.set_ylabel("w₂")
    ax.set_zlabel("Loss (clipped)")
    ax.set_title(f"{function_name} loss landscape")
    st.pyplot(fig, clear_figure=True)
with c2:
    fig, ax = plt.subplots(figsize=(7, 5))
    contour = ax.contour(X, Y, Z_plot, levels=35, cmap="viridis")
    ax.clabel(contour, inline=True, fontsize=7)
    for opt, (path, losses) in results.items():
        ax.plot(path[:, 0], path[:, 1], linewidth=1.8, label=opt)
        ax.scatter(path[0, 0], path[0, 1], s=22)
    ax.set_xlabel("w₁")
    ax.set_ylabel("w₂")
    ax.set_title("Optimizer trajectories")
    ax.legend()
    st.pyplot(fig, clear_figure=True)

st.subheader("2. Loss convergence comparison")
fig, ax = plt.subplots(figsize=(10, 4.5))
for opt, (path, losses) in results.items():
    ax.plot(np.arange(len(losses)), np.maximum(losses, 1e-16), label=opt)
ax.set_yscale("log")
ax.set_xlabel("Optimization step")
ax.set_ylabel("Loss (log scale)")
ax.set_title(f"Optimizer convergence on {function_name}")
ax.grid(True, which="both", alpha=0.25)
ax.legend()
st.pyplot(fig, clear_figure=True)

st.subheader("3. Quantitative evaluation")
rows = []
for opt, (path, losses) in results.items():
    rows.append({
        "Optimizer": opt,
        "Recorded points": len(path),
        "Final loss": f"{losses[-1]:.6e}",
        "Final w₁": f"{path[-1, 0]:.6f}",
        "Final w₂": f"{path[-1, 1]:.6f}",
        "Status": "Converged" if losses[-1] < tolerance else "Iteration limit / stopped"
    })
st.dataframe(rows, use_container_width=True, hide_index=True)

st.info("All optimizers use the same starting point. Learning rates are independently configurable, so results depend on the selected settings.")
st.markdown("""
**Optimizer notes**
- **SGD:** updates parameters using the current gradient.
- **Momentum:** uses accumulated gradient direction to reduce zig-zag movement.
- **RMSprop:** scales updates using a moving average of squared gradients.
- **Adam:** combines momentum-like first-moment tracking with adaptive second-moment scaling.
""")
st.caption("Educational numerical experiment. It compares optimizers on mathematical test functions; it does not train a neural network on a real dataset.")
