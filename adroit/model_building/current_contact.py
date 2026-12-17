"""Current–current contact terms of a complex scalar (branch ``oq-scalar-contact``): (c/Λ²) J_S^μ f̄γ_μf.

A complex scalar dark matter S coupled to a Standard Model fermion current through the dimension-six operator

    L ⊃ c (S* i∂↔^μ S)(f̄ γ_μ f) ,   c = C/Λ² (mass dimension −2),

is written as a term of lorentz ``scalar_current`` with four fields: S*, S, f̄, f (the dark pair first, each barred field
first). After a small U(1)-breaking mass (S² + S*²) the current is off-diagonal, J_S = S_I∂S_R − S_R∂S_I, and every
scattering and annihilation through it changes S_R ↔ S_I (the O_q benchmark of restrepo/LZeff).

**How the engine sees it.** G2 has no Feynman rule with two scalars, two fermions and a derivative, so ``expand``
writes the contact as the exchange of an **auxiliary vector** X of mass ``M_AUX`` = 10⁷ GeV:

    L ⊃ ½ M² X² + g_S X·J_S + Σ_f g_f X·(f̄γf)   →   −(g_S g_f/M²) J_S·(f̄γf) + O(s/M²) ,

with g_S g_f = −c M², so the cross term is the stated contact exactly up to s/M² ≲ 10⁻⁶ at the scales of a relic or a
collider. X is no state of the model: its width is zero (``is_auxiliary``, read by ``feynman.widths`` and the generic
engine), it is never a final state (it is far above any threshold), and nothing ties a scan coordinate to it. The
squares the exchange also gives, −g_S²J_S²/2M² and −g_f²(f̄γf)²/2M², are of order c, not of order 1: g_S is
√|c_max| M, the largest contact's, so both are a dark self-scattering and a four-fermion contact of the operator's own
strength, which no annihilation, direct-detection or decay rate of the dark matter at tree level includes.

One X is made per dark scalar field, shared by all of that field's contacts, so their sum is one current J_S·Σ_f c_f J_f.
"""

from __future__ import annotations

import math

from adroit.core.model_spec import FieldRole, ModelCoupling, ModelField, ModelSpec, ModelTerm, Occurrence

AUX_PREFIX = "Xaux_"
M_AUX = 1.0e7                    # GeV: s/M² ≲ 10⁻⁶ for √s ≲ 10 TeV


class ContactError(ValueError):
    """A four-field scalar_current term that is not a complex scalar's current times one fermion's current."""


def is_auxiliary(name: str) -> bool:
    """Whether a field or particle is an auxiliary vector of ``expand`` (its anti, ``~``, included)."""
    return name.rstrip("~").startswith(AUX_PREFIX)


def is_contact(spec: ModelSpec, term: ModelTerm) -> bool:
    """Whether the term is a current–current contact: lorentz scalar_current with two scalars and two fermions."""
    if term.lorentz != "scalar_current" or len(term.fields) != 4:
        return False
    spins = sorted(spec.field(o.field).spin for o in term.fields)
    return spins == [0, 0, 0.5, 0.5]


def _shape(spec: ModelSpec, term: ModelTerm) -> tuple[str, str]:
    """(the dark scalar, the fermion) of a contact, or ContactError (module docstring's form)."""
    where = term.text or term.coupling
    scalars = [o for o in term.fields if spec.field(o.field).spin == 0]
    fermions = [o for o in term.fields if spec.field(o.field).spin == 0.5]
    if len({o.field for o in scalars}) != 1 or sorted(o.conjugate for o in scalars) != [False, True]:
        raise ContactError(f"{where}: a current–current contact needs one complex scalar's current, S* and S")
    s = spec.field(scalars[0].field)
    if s.self_conjugate:
        raise ContactError(f"{where}: the current of the real scalar {s.name} vanishes identically")
    if len({o.field for o in fermions}) != 1 or sorted(o.conjugate for o in fermions) != [False, True]:
        raise ContactError(f"{where}: a current–current contact needs one fermion's current, f̄ and f")
    if s.role is FieldRole.standard_model:
        raise ContactError(f"{where}: the scalar current of a contact is the dark scalar's")
    return s.name, fermions[0].field


def _value(spec: ModelSpec, term: ModelTerm) -> float:
    from adroit.library.interactions.derivation import evaluate_expression, symbol_table
    from adroit.model_building.gauge_basis import ELECTROWEAK
    value = evaluate_expression(term.coupling, symbol_table(spec, standard=ELECTROWEAK), allow_complex=True)
    if value is None or not math.isfinite(abs(complex(value))) or abs(complex(value).imag) > 1e-12 * abs(value):
        raise ContactError(f"{term.text or term.coupling}: a contact's coefficient must be a real number")
    return float(complex(value).real)


def contacts(spec: ModelSpec) -> list[tuple[str, str, float, ModelTerm]]:
    """(dark scalar, fermion, c in GeV⁻², the term) of every contact of the model."""
    return [(*_shape(spec, t), _value(spec, t), t) for t in spec.terms if is_contact(spec, t)]


def expand(spec: ModelSpec) -> ModelSpec:
    """The model with each contact written as the exchange of its scalar's auxiliary vector (module docstring); a model
    without one is returned unchanged."""
    found = contacts(spec)
    if not found:
        return spec
    fields, couplings = list(spec.fields), list(spec.couplings)
    terms = [t for t in spec.terms if not is_contact(spec, t)]
    for scalar in dict.fromkeys(s for s, *_ in found):
        mine = [(f, c, t) for s, f, c, t in found if s == scalar]
        largest = max(abs(c) for _, c, _ in mine)
        if largest == 0.0:
            continue
        x = f"{AUX_PREFIX}{scalar}"
        g_s = math.sqrt(largest) * M_AUX
        fields.append(ModelField(name=x, role=FieldRole.other, spin=1, self_conjugate=True, mass_gev=M_AUX,
                                 mass_justification="auxiliary vector of a current–current contact (current_contact)",
                                 dark_parity=1))
        couplings.append(ModelCoupling(name=f"g_{x}", value=g_s,
                                       justification=f"√|c| M of the strongest contact of {scalar}"))
        terms.append(ModelTerm(fields=[Occurrence(field=scalar, conjugate=True), Occurrence(field=scalar),
                                       Occurrence(field=x)], lorentz="scalar_current", coupling=f"g_{x}",
                               text=f"auxiliary: g X·J_{scalar}"))
        for n, (fermion, c, term) in enumerate(mine):
            name = f"g_{x}_{n}"
            couplings.append(ModelCoupling(name=name, value=-c * M_AUX ** 2 / g_s,
                                           justification=f"−c M²/g_S for {term.text or term.coupling}"))
            terms.append(ModelTerm(fields=[Occurrence(field=fermion, conjugate=True), Occurrence(field=fermion),
                                           Occurrence(field=x)], lorentz="vector", coupling=name,
                                   text=f"auxiliary: g X·({fermion}̄γ{fermion}) for {term.text or term.coupling}"))
    return spec.model_copy(update={"fields": fields, "couplings": couplings, "terms": terms})


def contact_scales(rules) -> list[float]:
    """Λ = |c|^(−1/2) of each auxiliary vector's contact, read back from the rules: |g_S g_f|/M² for the largest dark
    (VSS) and fermion (FFV) vertices of each X."""
    out = []
    for p in rules.particles:
        if not is_auxiliary(p.name):
            continue
        dark = max((abs(v.c) for v in rules.vertices if v.kind == "VSS" and v.legs[0] == p.name), default=0.0)
        fermion = max((abs(v.c) + abs(v.c2) for v in rules.vertices if v.kind == "FFV" and v.legs[2] == p.name),
                      default=0.0)
        if dark and fermion:
            out.append(p.mass / math.sqrt(dark * fermion))
    return out
