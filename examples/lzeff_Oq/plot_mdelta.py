import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator
d = json.load(open("runs/lzeff_Oq_B/scan_mdelta.json"))
m, dl, N = np.array(d["m_S"]), np.array(d["delta_keV"]), np.array(d["N"])
plt.rcParams.update({"font.size": 14, "xtick.labelsize": 10, "ytick.labelsize": 10})
fig, ax = plt.subplots(figsize=(6.5, 4.8))
cf = ax.contourf(m, dl, np.log10(np.clip(N, 1e-4, 1e4)), levels=np.arange(-4, 4.01, 0.5), cmap="viridis", extend="both")
cs = ax.contour(m, dl, N, levels=[0.1, 1, 10], colors="w", linewidths=1.5)
ax.clabel(cs, fmt={0.1: r"$0.1$", 1: r"$N=1$", 10: r"$10$"}, fontsize=12, manual=[(1400, 362), (1400, 345), (1400, 313)])
ax.axhline(250, color="r", ls="--", lw=1.2); ax.text(215, 254, r"relic $\delta = 250$ keV", color="r", fontsize=12)
ax.set_xscale("log")
ax.xaxis.set_major_locator(FixedLocator([200, 300, 500, 1000, 2000, 3000])); ax.xaxis.set_minor_locator(NullLocator())
ax.set_xticklabels(["200", "300", "500", "1000", "2000", "3000"])
ax.set_xlabel(r"$m_S$ [GeV]"); ax.set_ylabel(r"$\delta$ [keV]")
ax.set_title(r"LZ events, $\Lambda_q$ from $\Omega h^2 = 0.12$")
fig.colorbar(cf, ax=ax).set_label(r"$\log_{10} N$")
fig.tight_layout(); fig.savefig("runs/lzeff_Oq_B/scan_mdelta.png", dpi=200)
