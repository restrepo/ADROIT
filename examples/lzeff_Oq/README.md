# Benchmark B of restrepo/LZeff: the O_q complex scalar (branch `oq-scalar-contact`)

A complex scalar $S$, split by $\mu'^2$ into $S_R$ and $S_I$ ($\delta = \mu'^2/m_S$), coupled to quarks only through
$(C_q/\Lambda_q^2)\,J_S^\mu\,\bar q\gamma_\mu q$, with $J_S = S_I\partial S_R - S_R\partial S_I$ (benchmark B, $C_H = 0$).
The branch adds what ADROIT needed for it:

- `adroit/model_building/current_contact.py`: a typed term `lorentz: scalar_current` with fields S*, S, f̄, f is a
  current–current contact; the gauge basis writes it as the exchange of a zero-width auxiliary vector of mass
  $10^7$ GeV, so G2 and G3 compute its rates exactly up to $s/M^2 \lesssim 10^{-6}$.
- `generic_dd.scalar_inelastic_couplings`: the inelastic O1 coefficients of a split scalar, $c_1^{p} = 2c_u + c_d$.
- `model_spec.contact_validity`: `unit` (ADROIT's default, $\sqrt{s} \le \Lambda/3$) or `unitarity` (main.tex Eq. 14:
  refused if $\varepsilon_{\min} = 2\sqrt{N}a_1(s_{\mathrm{eff}}) > 1$, flagged above $1/9$, $\sqrt{s_{\mathrm{eff}}} = 2.1\,m_S$).
- `model_building/calchep_export.py` and `adroit crosscheck model.yaml`: the dark sector as a CalcHEP model for
  micrOMEGAs (Standard Model from its SingletDM, unitary gauge), built beside a shadow of the installation.

Files (run from the repository root; outputs go to `runs/lzeff_Oq_B/`):

| file | what |
|---|---|
| `lzeff_Oq_B.yaml` | the typed model, ADROIT's default contact criterion |
| `lzeff_Oq_B_unitarity.yaml` | the same with `contact_validity: unitarity` |
| `lzeff_Oq_B_signal.yaml` | $\delta = 340$ keV, for `adroit signal` |
| `check_B.py` | engine-independent check of Table II (relic, LZ, Sun, EFT) |
| `crosscheck_B.py` | ADROIT against micrOMEGAs at 300, 1000 and 3000 GeV (needs `check_B.py`'s results) |
| `scan_mdelta.py`, `plot_mdelta.py` | LZ events over $(m_S, \delta)$ at the relic $\Lambda_q$ |

```bash
.venv/bin/adroit track1 examples/lzeff_Oq/lzeff_Oq_B_unitarity.yaml --tie Lq --x m_chi:200:3000:log:8 --y m_med:800:6000:log:8 --profile none
.venv/bin/adroit signal --experiment 'LZ extended window (2026)' --model examples/lzeff_Oq/lzeff_Oq_B_signal.yaml --masses 300,500,1000,2000,3000 --toys 20000 --profile none
```
