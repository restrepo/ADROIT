# ADROIT's typed model (ModelSpec), as `adroit idea --lagrangian` reads it

Source of truth: `adroit/core/model_spec.py` and `adroit/model_building/audit.py` in `$ADROIT_DIR` (version 1.0.3).
Check there if anything below fails validation.

## Top level

```yaml
name: <free text; becomes the model file's name>
phase: unbroken          # default; "broken" for a model written below EWSB (fields carry electric_charge)
source: <the paper and equations, free text>
fields: [...]
couplings: [...]
terms: [...]
stability: <what keeps the dark matter stable, e.g. "Z2 under which only chi is odd (Sec. 2)">
assumptions: [<each simplification, with its source>]
relic_fraction: 1.0      # optional: the fraction of Ωh² = 0.12 the model is meant to supply
```

## A field

```yaml
- name: chi                    # identifier; Standard Model fields use ADROIT's names (below)
  role: dark_matter            # dark_matter | mediator | standard_model | other
  spin: 0.5                    # 0, 0.5 or 1
  self_conjugate: false        # real scalar, Majorana fermion, real vector
  chirality: ""                # "L" or "R" for a Weyl fermion; "" for Dirac or Majorana
  generations: 1               # 3 for a flavoured copy (one universal coupling unless `flavour` is given)
  mass_gev: 2000               # physical mass in GeV; masses_gev: [..] per generation instead
  mass_justification: "Eq. (2.3)"
  charges: {su3: "1", su2: 1, hypercharge: 0, electric_charge: 0, extra: {BL: 1}}
  dark_parity: -1              # -1 odd, +1 even under the stabilising symmetry
  vev_gev: null                # a scalar's vacuum value: <φ⁰> = v/√2 (complex) or v (real)
```

- `su3`: "1", "3", "3bar" or "8"; `su2`: the multiplet's dimension; $Q = T_3 + Y$.
- A spin-1 field whose **name equals a new U(1)'s name** (the key in `extra`) is that U(1)'s gauge boson; any other
  spin-1 field is a neutral massive vector coupling to currents.
- **Standard Model names** (`STANDARD_MODEL_FIELDS`): quarks `Q uR dR` (unbroken) or `q u d s c b t qL`; leptons
  `L eR` or `l e mu tau lL`; neutrinos `nu nu_e nu_mu nu_tau`; `H` (unbroken) or `h`; `B` (hypercharge),
  `Wa`/`W`, `Z`, `A`/`gamma`, `G`/`g`. Single flavours of a doublet or singlet: `Le Lmu Ltau`, `eR muR tauR`, `bR`
  (role standard_model, generations 1). List a Standard Model field only when a term uses it, or when it carries a
  new U(1) charge (then list it **and** write its current).

## A coupling

```yaml
- name: g_BL                   # ASCII identifier, not a Python keyword (no `lambda`)
  value: 0.2                   # null while symbolic (then the model cannot run)
  mass_dimension: 0            # 1 for a trilinear scalar coupling or a mass parameter (GeV); -1, -2 for EFT
  justification: "Eq. (5.1); Fig. 2 uses g = 0.2"
```

## A term

```yaml
- fields: [{field: chi, conjugate: true}, {field: chi}, {field: BL}]   # ψ̄ / ψ† / φ* count as conjugate
  lorentz: vector
  coupling: g_BL               # a formula of coupling names, numbers, + - * / **, sqrt etc.: the coefficient in L
  plus_hc: false               # true when the paper writes "+ h.c."
  text: "g_BL BL_μ χ̄γ^μχ (Eq. 5.1)"
  indices: ""                  # SU(2) contraction where not unique, e.g. "H[i] H*[j] Phi[j] Phi*[i]"
  flavour: null                # per-generation factors (a list) or a matrix for two flavoured fields
```

**Lorentz labels** and the field content each needs (the audit's table): `vector` (2 fermions + 1 vector; 4
fermions; 2 scalars + 1 vector, a scalar current), `axial` (2f + 1v; 4f), `chiral` (2f with ≤ 1 vector; 4f), `scalar`
(no or 2 or 4 fermions, an even number of vectors: Yukawas, potentials, $V^2|\phi|^2$), `pseudoscalar` (2 or 4 f),
`tensor`, `dipole`, `anapole`, `charge_radius` (2f + 1v), `scalar_current` (2 scalars + 1 vector, one derivative),
`kinetic_mixing` (2 vectors), `other` (not checked: avoid).

## Conventions that decide signs and factors

- The coupling is the **coefficient in $\mathcal{L}$**. A potential term $V\supset\lambda_{HS}|H|^2S^2$ is
  `coupling: -lam_HS` with `value` $=\lambda_{HS}$, or `coupling: lam_HS` with `value` $=-\lambda_{HS}$; say which in
  the justification. Mass terms of new fields are given by `mass_gev`, not as terms.
- A gauge current $g\,Q_f\,Z'_\mu\bar f\gamma^\mu f$: one term per multiplet, `coupling: "g/3"` etc. A chiral
  coupling of a Dirac field may be split into `vector` and `axial` terms ($g_V\bar\psi\gamma^\mu\psi +
  g_A\bar\psi\gamma^\mu\gamma^5\psi$).
- A Majorana fermion's vector and tensor bilinears vanish, and a real scalar has no current: the audit refuses them.
- A neutral Dirac fermion without a conserved charge is flagged pseudo-Dirac (its Majorana masses are allowed):
  give it a new $U(1)$ charge, or state in `assumptions` that those masses are set to zero.
- Kinetic mixing of a new $U(1)$ with hypercharge is always reported as a missing term: add it with the paper's
  $\epsilon$ (`kinetic_mixing`, fields `[BL, B]`), or state that the paper sets it to zero.
