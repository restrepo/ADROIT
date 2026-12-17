"""Independent check of benchmark B (O_q alone, C_H = 0) of restrepo/LZeff main.tex with ADROIT 1.0.3's own modules.

Written before the branch oq-scalar-contact taught the typed model the contact J_S^mu qbar gamma_mu q; it stays as
the engine-independent check: each part below calls one ADROIT module directly, with the contact's rates by hand:
- relic: adroit.constraints.relic.omega_h2_species (Edsjo-Gondolo coannihilation, Gondolo-Gelmini average), fed with
  sigma(S_R S_I -> q qbar)(s) derived here for L = c J_S.J_q, c = C_q/Lambda_q^2, with ADROIT's quark masses;
- LZ: adroit.experiments.lz_extended_window (220 d x 4.71 t, Fig. S2 efficiency, event at 248 keV, sigma* = 32.5 keV),
  inelastic O1 with c_p = c_n = 3 C_q/Lambda_q^2;
- Sun: adroit.constraints.capture.capture_rate (B16-AGSS09 Sun, Catena-Schwabe responses), same couplings and delta;
- EFT: ADROIT's own contact-validity rule (generic.CONTACT_MARGIN) and eft.eft_flags.
"""

from __future__ import annotations

import json
import os
import math
import sys

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtri

from adroit.constraints import capture, relic
from adroit.core.dm_state import (DarkMatterParticle, HaloModel, InteractionModel, ModelLayer, NuclearModel,
                                  OperatorCoefficient)
from adroit.core.kinematics import KINEMATIC_MASSES
from adroit.experiments import lz_extended_window as lzw
from adroit.model_building import eft
from adroit.parameter_space.portals import generic
from adroit.physics.conventions import HBARC_GEV_CM

QUARKS = ("u", "d", "s", "c", "b", "t")
NC = 3
DELTA_RELIC_KEV = 250.0
GEV2_TO_CM3_S = HBARC_GEV_CM ** 2 * 2.99792458e10

DRAFT = {  # Table II, benchmark B: m_S -> (Lambda_q, sigma_n, delta_N=1, N_down, Lambda_nu^max)
    200: (1075, 7.3e-40, 268, 3.2e6, 81), 300: (1319, 3.2e-40, 303, 6.4e5, 97),
    500: (1692, 1.2e-40, 332, 1.0e5, 112), 700: (1996, 6.2e-41, 342, 3.4e4, 118),
    1000: (2382, 3.1e-41, 345, 1.1e4, 123), 1500: (2912, 1.4e-41, 342, 3.1e3, 125),
    2000: (3356, 7.7e-42, 336, 1.4e3, 124), 3000: (4092, 3.5e-42, 321, 4.5e2, 121)}
DRAFT_SOLAR = {200: 4.7e4, 300: 8.4e3, 500: 1.1e3, 700: 300, 1000: 78, 1500: 18, 2000: 6.8, 3000: 1.8}
GAMMA_LIM = 1.5e19          # s^-1, the draft's IceCube limit (Sec. II.G)


def sigma_pair(m_s: float, c: float):
    """sigma(S_R S_I -> sum_q q qbar)(s), GeV^-2, from L = c (S_I d S_R - S_R d S_I).(sum_q qbar gamma q):
    sum|M|^2 = 8 c^2 p^2 s (1 - beta_q^2 cos^2 theta) per colour, so sigma = N_c c^2 p p_q (1 - beta_q^2/3)/(2 pi)."""
    def sigma(s):
        s = np.asarray(s, dtype=float)
        p = np.sqrt(np.clip(s / 4 - m_s ** 2, 0, None))
        out = np.zeros_like(s)
        for q in QUARKS:
            mq = KINEMATIC_MASSES[q]
            pq2 = np.clip(s / 4 - mq ** 2, 0, None)
            beta2 = np.clip(1 - 4 * mq ** 2 / s, 0, None)
            out += NC * c ** 2 * p * np.sqrt(pq2) * (1 - beta2 / 3) / (2 * math.pi)
        return out
    return sigma


def omega(m_s: float, lam: float, delta_kev: float = DELTA_RELIC_KEV) -> float:
    species = [relic.Species(m_s, 1.0), relic.Species(m_s + delta_kev * 1e-6, 1.0)]
    return relic.omega_h2_species(species, {(0, 1): sigma_pair(m_s, 1.0 / lam ** 2)})


def relic_lambda(m_s: float) -> float:
    return brentq(lambda lam: omega(m_s, lam) - 0.120, 0.3 * m_s, 30 * m_s, rtol=1e-5)


def interaction(c: float) -> InteractionModel:
    return InteractionModel(name="O_q benchmark B", layer=ModelLayer.nonrelativistic,
                            coefficients=[OperatorCoefficient(operator=1, proton=c, neutron=c)])


MODULE = lzw.LzExtendedWindow()
HALOS = {"ADROIT SHM (2105.00599)": HaloModel(),
         "draft halo (v_E = 250.5)": HaloModel(v_earth_km_s=(0.0, 0.0, 0.0))}


def signal(m_s, delta_kev, c, halo, nuclear=NuclearModel.helm):
    return MODULE.expected_signal(DarkMatterParticle(mass_gev=m_s, spin=0, mass_splitting_kev=delta_kev),
                                  interaction(c), halo, nuclear)


def delta_n1(m_s, c, halo, nuclear=NuclearModel.helm):
    return brentq(lambda d: signal(m_s, d, c, halo, nuclear).total_events - 1.0, 100.0, 450.0, xtol=0.05)


def shape_z(sig) -> tuple[float, float, float]:
    """(f0(248), t_obs, Z) of the draft's one-event shape test, with ADROIT's smearing sigma* = 32.5 keV:
    the expected spectrum smeared and normalised on W = [10, 350] keV, g*(248) = 1/(sqrt(2 pi) sigma*), and
    p = P_f0(f0(E) <= f0(248))."""
    e = lzw.ENERGIES_KEV
    dens = np.asarray(sig.density)
    sg = lzw.EVENT_SIGMA_KEV
    obs = np.arange(10.0, 350.01, 0.5)
    kern = np.exp(-0.5 * ((obs[:, None] - e[None, :]) / sg) ** 2) / (sg * math.sqrt(2 * math.pi))
    f_obs = np.trapezoid(kern * dens[None, :], e, axis=1)
    f_obs /= np.trapezoid(f_obs, obs)
    f248 = float(np.interp(248.0, obs, f_obs))
    g_star = 1 / (sg * math.sqrt(2 * math.pi))
    p = float(np.trapezoid(np.where(f_obs <= f248, f_obs, 0.0), obs))
    return f248, 2 * math.log(g_star / f248), float(ndtri(1 - p)) if 0 < p < 1 else math.inf


def main(masses):
    out = []
    for m in masses:
        lam = relic_lambda(m)
        c = 3.0 / lam ** 2
        mu = m * 0.9396 / (m + 0.9396)
        sig_n = mu ** 2 * c ** 2 / math.pi * HBARC_GEV_CM ** 2
        species = [relic.Species(m, 1.0), relic.Species(m + 250e-9 * 1e3, 1.0)]
        x_f = relic.freeze_out_x_species(species, {(0, 1): sigma_pair(m, 1.0 / lam ** 2)})
        row = {"m_S": m, "Lambda_q": lam, "sigma_n_cm2": sig_n, "x_f": x_f,
               "Lambda_q_draft": DRAFT[m][0], "omega_at_draft_Lambda": omega(m, DRAFT[m][0])}
        for label, halo in HALOS.items():
            d = delta_n1(m, c, halo)
            sig = signal(m, d, c, halo)
            f248, t, z = shape_z(sig)
            row[label] = {"delta_N1_keV": d, "f0_248": f248, "t_obs": t, "Z": z,
                          "median_true_keV": float(np.interp(0.5, np.cumsum(sig.density) / np.sum(sig.density),
                                                             lzw.ENERGIES_KEV))}
        d = row["draft halo (v_E = 250.5)"]["delta_N1_keV"]
        draft_halo = HALOS["draft halo (v_E = 250.5)"]
        row["N_at_delta_haxton2022"] = signal(m, d, c, draft_halo, NuclearModel.haxton_2022).total_events
        row["delta_N1_haxton2022_keV"] = delta_n1(m, c, draft_halo, NuclearModel.haxton_2022)
        sig = signal(m, d, c, draft_halo)
        e = lzw.ENERGIES_KEV
        row["F_10_225_true"] = float(np.trapezoid(np.where((e >= 10) & (e <= 225), sig.density, 0), e)
                                     / sig.total_events)
        down = signal(m, -d, c, HALOS["draft halo (v_E = 250.5)"]).total_events / 2   # f_I = 1/2
        row["N_down_fI_half"] = down
        part = DarkMatterParticle(mass_gev=m, spin=0, mass_splitting_kev=d)
        row["C_sun_s"] = capture.capture_rate(part, interaction(c))
        row["C_over_2Glim"] = row["C_sun_s"] / 2 / GAMMA_LIM
        root_s = 2 * m * (1 + 1.5 / generic.CONTACT_X_F)
        row["adroit_contact_rule"] = {"sqrt_s_fo": root_s, "Lambda_over_3": lam / generic.CONTACT_MARGIN,
                                      "refused": root_s * generic.CONTACT_MARGIN > lam,
                                      "flags": eft.eft_flags(6, lam, m)}
        row["unitarity_sqrtN_a1_at_2.1m"] = 6 * (2.1 * m) ** 2 / (24 * math.sqrt(2) * math.pi * lam ** 2)
        row["g_star_min"] = 2.1 * m / lam
        out.append(row)
        print(json.dumps(row, default=float), flush=True)
    return out


if __name__ == "__main__":
    ms = [int(x) for x in sys.argv[1:]] or sorted(DRAFT)
    os.makedirs("runs/lzeff_Oq_B", exist_ok=True)
    res = main(ms)
    json.dump(res, open("runs/lzeff_Oq_B/results.json", "w"), indent=1, default=float)
