"""Runs the EKF in EKF.py headless with a fixed random seed.

Repeats the loop from EKF.main() without the live animation, then saves the
final plot, an RMSE table (EKF against dead reckoning) and the raw track.
Exits with an error if the EKF does not beat dead reckoning.
"""
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import EKF  # noqa: E402

np.random.seed(7)
os.makedirs("results", exist_ok=True)

x_est = np.matrix(np.zeros((4, 1)))
x_true = np.matrix(np.zeros((4, 1)))
x_dr = np.matrix(np.zeros((4, 1)))
P = np.eye(4)
hx_est, hx_true, hx_dr, hz = [x_est], [x_true], [x_dr], []
t = 0.0
while EKF.SIMULATION_TIME >= t:
    t += EKF.DT
    u = EKF.input()
    x_true, z, x_dr, u_d = EKF.observation(x_true, x_dr, u)
    x_est, P = EKF.ekf_estimation(x_est, P, z, u_d)
    hx_est.append(x_est); hx_true.append(x_true); hx_dr.append(x_dr); hz.append(np.asarray(z).ravel())

est = np.hstack(hx_est)[:2].A
true = np.hstack(hx_true)[:2].A
dr = np.hstack(hx_dr)[:2].A
hz = np.array(hz)

def rmse(a, b):
    return math.sqrt(np.mean(np.sum((a - b) ** 2, axis=0)))

r_ekf, r_dr, r_gps = rmse(est, true), rmse(dr, true), rmse(hz.T, true[:, 1:])

fig, ax = plt.subplots(figsize=(7, 6), dpi=140)
fig.patch.set_facecolor("#0d1117"); ax.set_facecolor("#0d1117")
ax.scatter(hz[:, 0], hz[:, 1], s=6, color="#3fb950", alpha=.5, label="noisy GPS")
ax.plot(true[0], true[1], color="#58a6ff", lw=2, label="true path")
ax.plot(dr[0], dr[1], color="#8b949e", lw=1.4, label="dead reckoning")
ax.plot(est[0], est[1], color="#f85149", lw=1.6, label="EKF estimate")
ax.set_aspect("equal"); ax.tick_params(colors="#8b949e")
ax.set_xlabel("x (m)", color="#c9d1d9"); ax.set_ylabel("y (m)", color="#c9d1d9")
for s in ax.spines.values(): s.set_color("#30363d")
ax.set_title(f"Position RMSE: EKF {r_ekf:.2f} m · GPS {r_gps:.2f} m · dead reckoning {r_dr:.2f} m",
             color="#c9d1d9", fontsize=9)
ax.legend(facecolor="#161b22", edgecolor="#30363d", labelcolor="#c9d1d9", fontsize=8)
fig.tight_layout(); fig.savefig("results/ekf_localisation.png")

with open("results/summary.md", "w") as f:
    f.write("| Source | Position RMSE (m) |\n|---|---|\n")
    f.write(f"| EKF estimate | {r_ekf:.3f} |\n| Raw GPS | {r_gps:.3f} |\n| Dead reckoning | {r_dr:.3f} |\n")
    f.write(f"\n{len(hz)} steps of {EKF.DT} s, random seed 7.\n")
print(open("results/summary.md").read())
sys.exit(0 if r_ekf < r_dr and r_ekf < r_gps else 1)
