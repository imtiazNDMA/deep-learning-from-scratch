"""Draw the two images used in the README into docs/images/. Self-contained NumPy + Matplotlib.

Run:  uv run python scripts/make_figures.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

BLUE, ORANGE, INK, GREEN, GRAY = "#2a78d6", "#eb6834", "#333333", "#1baf7a", "#aeb6c4"
OUT = Path(__file__).resolve().parent.parent / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})

# ---- the comfort-zone data and a small network trained from scratch (the same maths as notebooks 06-10) ----
def comfort(n, seed):
    rng = np.random.default_rng(seed)
    t, h = rng.uniform(10, 38, n), rng.uniform(15, 85, n)
    y = (((t - 24) / 8) ** 2 + ((h - 50) / 22) ** 2 < 1).astype(float)[:, None]
    return np.column_stack([(t - 24) / 8, (h - 50) / 22]), y

sigmoid = lambda z: 1 / (1 + np.exp(-np.clip(z, -500, 500)))

def forward(X, p):
    A1 = np.maximum(0, X @ p[0].T + p[1])
    return A1, sigmoid(A1 @ p[2].T + p[3])

def train(X, Y, Xv, Yv, seed, hidden=3, lr=0.3, batch=16, epochs=300):
    rng = np.random.default_rng(seed)
    p = [rng.normal(0, 1, (hidden, 2)), np.zeros(hidden), rng.normal(0, np.sqrt(1 / hidden), (1, hidden)), np.zeros(1)]
    hist = []
    for _ in range(epochs):
        order = rng.permutation(len(X))
        for s in range(0, len(X), batch):
            r = order[s:s + batch]
            A1, P = forward(X[r], p)
            d2 = (P - Y[r]) / len(r)
            d1 = (d2 @ p[2]) * (A1 > 0)
            p = [p[0] - lr * d1.T @ X[r], p[1] - lr * d1.sum(0), p[2] - lr * d2.T @ A1, p[3] - lr * d2.sum(0)]
        loss = lambda A, B: -np.mean(B * np.log(np.clip(forward(A, p)[1], 1e-9, 1)) + (1 - B) * np.log(np.clip(1 - forward(A, p)[1], 1e-9, 1)))
        acc = lambda A, B: np.mean((forward(A, p)[1] >= 0.5) == B)
        hist.append((loss(X, Y), acc(X, Y), acc(Xv, Yv)))
    return p, np.array(hist)

X, Y = comfort(400, 0)
Xv, Yv = comfort(200, 1)
for seed in range(40):                       # three hidden neurons occasionally fail (see notebook 10): keep the first good seed
    params, hist = train(X, Y, Xv, Yv, seed)
    if hist[-1, 2] >= 0.9:
        break

# ---- hero image: the network, what it learned, how it learned it ----
fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), gridspec_kw={"width_ratios": [1.1, 1.2, 1.2]})
ax = axes[0]
layers = [[(0, 0.7), (0, -0.7)], [(1, 1.4), (1, 0), (1, -1.4)], [(2, 0)]]
for a, b in zip(layers[:-1], layers[1:]):
    for (x0, y0) in a:
        for (x1, y1) in b:
            ax.plot([x0, x1], [y0, y1], c=GRAY, lw=1, zorder=1)
for nodes, color in zip(layers, (BLUE, GREEN, ORANGE)):
    for (x, y) in nodes:
        ax.scatter(x, y, s=700, c=color, edgecolor="white", linewidth=2, zorder=2)
for x, label in enumerate(("input\ntemperature,\nhumidity", "hidden\n3 × ReLU", "output\nsigmoid")):
    ax.text(x, -2.35, label, ha="center", va="top", fontsize=9, color=INK)
ax.set(xlim=(-0.5, 2.5), ylim=(-3.4, 2.1), title="a 2 → 3 → 1 network: 13 parameters"); ax.axis("off")
ax.title.set_position((0.5, 1.0))

ax = axes[1]
g = np.linspace(-1.8, 1.8, 200); GX, GY = np.meshgrid(g, g)
Z = forward(np.column_stack([GX.ravel(), GY.ravel()]), params)[1].reshape(GX.shape)
ax.contourf(GX, GY, Z, levels=[0, 0.5, 1], colors=[BLUE, ORANGE], alpha=0.2)
ax.contour(GX, GY, Z, levels=[0.5], colors=INK, linewidths=1.5)
for cls, color, marker in ((0, BLUE, "o"), (1, ORANGE, "^")):
    m = Yv[:, 0] == cls
    ax.scatter(*Xv[m].T, c=color, marker=marker, s=14, label=("not comfortable", "comfortable")[cls])
ax.set(title=f"what it learned: {hist[-1, 2]:.0%} on unseen rooms", xlabel="temperature (scaled)", ylabel="humidity (scaled)", xlim=(-1.8, 1.8), ylim=(-1.8, 1.8))
ax.legend(loc="upper right", fontsize=8, frameon=False)

ax = axes[2]
ax.plot(hist[:, 1], c=INK, label="accuracy on training rooms"); ax.plot(hist[:, 2], c=GREEN, ls="--", label="accuracy on unseen rooms")
ax2 = ax.twinx(); ax2.plot(hist[:, 0], c=ORANGE, lw=1.2, alpha=0.9); ax2.set_ylabel("loss (orange)", color=ORANGE); ax2.spines["right"].set_visible(True)
ax.set(title="how it learned: 300 epochs of gradient descent", xlabel="epoch", ylabel="accuracy", ylim=(0.5, 1.02)); ax.legend(loc="center right", fontsize=8, frameon=False)
plt.tight_layout(); fig.savefig(OUT / "hero.png", facecolor="white", bbox_inches="tight"); plt.close(fig)

# ---- eight ways to split data (notebook 13) ----
def kfold(n, k, seed=0):
    f = np.array_split(np.random.default_rng(seed).permutation(n), k)
    return [(np.concatenate(f[:i] + f[i + 1:]), f[i]) for i in range(k)]

def strat_kfold(y, k, seed=0):
    rng, f, turn = np.random.default_rng(seed), [[] for _ in range(k)], 0
    for c in np.unique(y):
        for m in rng.permutation(np.where(y == c)[0]):
            f[turn % k].append(m); turn += 1
    f = [np.sort(a) for a in f]
    return [(np.concatenate(f[:i] + f[i + 1:]), f[i]) for i in range(k)]

def holdout(n, frac, seed=0):
    idx = np.random.default_rng(seed).permutation(n); c = int(n * frac)
    return [(idx[c:], idx[:c])]

n, rng = 40, np.random.default_rng(2)
y = np.zeros(n); y[rng.choice(n, 10, replace=False)] = 1
groups = rng.permutation(np.repeat(np.arange(10), 4))
ids = rng.permutation(10)
group_folds = [np.where(np.isin(groups, ids[i::5]))[0] for i in range(5)]
edges = np.linspace(0, n, 7).astype(int)
panels = [("Hold-out", holdout(n, 0.25)), ("Stratified hold-out", [holdout(n, 0.25, 3)[0]]),
          ("k-fold", kfold(n, 5)), ("Stratified k-fold", strat_kfold(y, 5)),
          ("Repeated random splits", [holdout(n, 0.25, s)[0] for s in range(5)]),
          ("Leave-one-out (first 8)", [(np.delete(np.arange(n), i), np.array([i])) for i in range(8)]),
          ("Group k-fold", [(np.setdiff1d(np.arange(n), f), f) for f in group_folds]),
          ("Time-series split", [(np.arange(edges[i + 1]), np.arange(edges[i + 1], edges[i + 2])) for i in range(5)])]
rgb = lambda h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255
fig, axes = plt.subplots(4, 2, figsize=(11, 8.4), gridspec_kw={"height_ratios": [2.2, 5, 6, 5]})
for ax, (title, splits) in zip(axes.ravel(), panels):
    rows = [np.array([rgb(ORANGE) if v else rgb(BLUE) for v in y])[None], np.ones((1, n, 3))]
    for tr, va in splits:
        row = np.tile(rgb("#eef0f3"), (n, 1)); row[tr] = rgb(GRAY); row[va] = rgb(GREEN); rows.append(row[None])
    ax.imshow(np.concatenate(rows), aspect="auto", interpolation="nearest")
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True); ax.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
    ax.grid(which="minor", color="white", lw=0.7); ax.tick_params(which="both", length=0); ax.set(xticks=[], yticks=[])
    ax.set_title(title, loc="left", fontsize=10)
    for s in ax.spines.values(): s.set_visible(False)
fig.legend(handles=[Patch(color=GRAY, label="train"), Patch(color=GREEN, label="validation"), Patch(color="#eef0f3", label="not used"),
                    Patch(color=BLUE, label="class 0"), Patch(color=ORANGE, label="class 1")], loc="lower center", ncol=5, frameon=False)
plt.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(OUT / "splits.png", facecolor="white", bbox_inches="tight"); plt.close(fig)
print("wrote", *(p.name for p in sorted(OUT.glob("*.png"))))
