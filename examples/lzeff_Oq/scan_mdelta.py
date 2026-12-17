"""Finer (m_S, delta) scan of benchmark B: expected LZ extended-window events N and the one-event shape Z at the relic
Lambda_q(m_S), with ADROIT's lz_extended_window (draft halo, Helm). Uses check_B.py's functions."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_B as B

masses = np.geomspace(200, 3000, 15)
deltas = np.arange(200.0, 420.1, 10.0)
halo = B.HALOS["draft halo (v_E = 250.5)"]
N = np.zeros((len(deltas), len(masses))); Z = np.full_like(N, np.nan); lams = []
for j, m in enumerate(masses):
    lam = B.relic_lambda(m); lams.append(lam); c = 3 / lam ** 2
    for i, d in enumerate(deltas):
        s = B.signal(m, d, c, halo); N[i, j] = s.total_events
        if s.total_events > 1e-6:
            Z[i, j] = B.shape_z(s)[2]
    print(f"m={m:.0f} Lambda={lam:.0f}", flush=True)
json.dump({"m_S": masses.tolist(), "delta_keV": deltas.tolist(), "Lambda_q": lams, "N": N.tolist(),
           "Z": np.where(np.isfinite(Z), Z, None).tolist()}, open("runs/lzeff_Oq_B/scan_mdelta.json", "w"))
import plot_mdelta  # noqa: E402,F401  (writes the figure)
