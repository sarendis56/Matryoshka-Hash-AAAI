"""Gaussian toy: fidelity of the asymmetric 1-bit score s=<Ry, sign(Rx)>_{1:m} to the float score <y,x>.
x,y iid N(0,Sigma). Closed form via Bussgang + arcsine law; checked by Monte Carlo."""
import numpy as np
rng = np.random.default_rng(0)

def closed(S, R, m):
    C = R @ S @ R.T; C2 = R @ S @ S @ R.T
    sd = np.sqrt(np.diag(C)); rho = C / np.outer(sd, sd); np.fill_diagonal(rho, 1)
    k = slice(0, m)
    Esf = np.sqrt(2/np.pi) * (np.diag(C2)[k] / sd[k]).sum()
    Es2 = (C[k, k] * (2/np.pi) * np.arcsin(np.clip(rho[k, k], -1, 1))).sum()
    return Esf**2 / (Es2 * np.trace(S @ S))

def mc(S, R, m, n=400000):
    A = np.linalg.cholesky(S); x = rng.standard_normal((n, len(S))) @ A.T; y = rng.standard_normal((n, len(S))) @ A.T
    s = ((y @ R.T)[:, :m] * np.sign((x @ R.T)[:, :m])).sum(1); f = (x * y).sum(1)
    return (s @ f / n)**2 / ((s @ s / n) * (f @ f / n))

rot = lambda t: np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
S = np.diag([1.0, 0.25])
for t in [0, np.pi/4]:
    print(f"theta={np.degrees(t):4.0f}  full: closed {closed(S, rot(t), 2):.4f} mc {mc(S, rot(t), 2):.4f} | prefix m=1: closed {closed(S, rot(t), 1):.4f} mc {mc(S, rot(t), 1):.4f}")
print("2D sweep over eigen ratio r=l2/l1: argmax theta for full width, F_full(0), F_full(best), F_pre(0), F_pre(best)")
ts = np.linspace(0, np.pi/2, 901)
for r in [0.9, 0.5, 0.25, 0.1, 0.01]:
    S = np.diag([1.0, r]); F = [closed(S, rot(t), 2) for t in ts]; b = int(np.argmax(F))
    print(f"r={r:5}: best theta {np.degrees(ts[b]):5.1f}  full {F[0]:.4f}->{F[b]:.4f}  prefix {closed(S, rot(0), 1):.4f}->{closed(S, rot(ts[b]), 1):.4f}")
# higher dim: PCA basis vs a variance-balancing random rotation, L=16, power-law spectrum
L = 16; lam = 1.0 / np.arange(1, L + 1); S = np.diag(lam)
Q, _ = np.linalg.qr(rng.standard_normal((L, L)))
for name, R in [("PCA basis", np.eye(L)), ("random rotation", Q)]:
    print(name, "full", round(closed(S, R, L), 4), "prefix m=4", round(closed(S, R, 4), 4), "m=8", round(closed(S, R, 8), 4))
