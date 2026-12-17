"""Current–current contacts of a complex scalar (branch oq-scalar-contact): the O_q benchmark of restrepo/LZeff."""

from __future__ import annotations

import math

import numpy as np
import pytest

from adroit.core.model_spec import ModelSpec
from adroit.model_building import audit, calchep_export, current_contact

M_S, LAMBDA, DELTA = 1000.0, 2382.0, 2.5e-4

QUARK_FIELDS = [
    {"name": "Q", "role": "standard_model", "spin": 0.5, "chirality": "L", "generations": 3,
     "charges": {"su3": "3", "su2": 2, "hypercharge": 1 / 6}, "dark_parity": 1},
    {"name": "uR", "role": "standard_model", "spin": 0.5, "chirality": "R", "generations": 3,
     "charges": {"su3": "3", "hypercharge": 2 / 3}, "dark_parity": 1},
    {"name": "dR", "role": "standard_model", "spin": 0.5, "chirality": "R", "generations": 3,
     "charges": {"su3": "3", "hypercharge": -1 / 3}, "dark_parity": 1},
    {"name": "L", "role": "standard_model", "spin": 0.5, "chirality": "L", "generations": 3,
     "charges": {"su2": 2, "hypercharge": -0.5}, "dark_parity": 1},
]


def _contact(f: str, coupling: str) -> dict:
    return {"fields": [{"field": "S", "conjugate": True}, {"field": "S"}, {"field": f, "conjugate": True},
                       {"field": f}], "lorentz": "scalar_current", "coupling": coupling}


def benchmark(criterion: str = "unit") -> ModelSpec:
    return ModelSpec.model_validate({
        "name": "O_q benchmark B", "phase": "unbroken", "contact_validity": criterion,
        "fields": [{"name": "S", "role": "dark_matter", "spin": 0, "mass_gev": M_S, "dark_parity": -1}, *QUARK_FIELDS],
        "couplings": [{"name": "Lq", "value": LAMBDA, "mass_dimension": 1},
                      {"name": "Lnu", "value": 1e5, "mass_dimension": 1},
                      {"name": "dlt", "value": DELTA, "mass_dimension": 1}],
        "terms": [{"fields": [{"field": "S"}, {"field": "S"}], "lorentz": "scalar", "coupling": "dlt*m_S/2",
                   "plus_hc": True},
                  *[_contact(f, "1/Lq**2") for f in ("Q", "uR", "dR")], _contact("L", "1/Lnu**2")],
        "stability": "Z2: S -> -S"})


def test_the_contact_is_a_valid_dimension_six_term():
    report = audit.audit(benchmark()) if hasattr(audit, "audit") else None
    spec = benchmark()
    for term in spec.terms[1:]:
        assert not audit.lorentz_problems(spec, term)
        assert audit.operator_dimension(spec, term) == 6
    if report is not None:
        assert report.valid


def test_expand_writes_one_auxiliary_vector_with_the_contacts_product():
    spec = benchmark()
    lowered = current_contact.expand(spec)
    aux = [f for f in lowered.fields if current_contact.is_auxiliary(f.name)]
    assert [f.name for f in aux] == ["Xaux_S"] and aux[0].mass_gev == current_contact.M_AUX
    values = {c.name: c.value for c in lowered.couplings}
    g_s = values["g_Xaux_S"]
    assert g_s * values["g_Xaux_S_0"] == pytest.approx(-current_contact.M_AUX ** 2 / LAMBDA ** 2)
    assert not any(current_contact.is_contact(lowered, t) for t in lowered.terms)


def _engine(criterion: str):
    from adroit.parameter_space.portals.generic import GenericModel
    return GenericModel.for_spec(benchmark(criterion))


def _analytic_omega() -> float:
    """Ωh² from ADROIT's relic solver with σ(S_R S_I → q q̄) of the contact written by hand."""
    from adroit.constraints import relic
    from adroit.core.kinematics import KINEMATIC_MASSES
    c = 1 / LAMBDA ** 2

    def sigma(s):
        p = np.sqrt(np.clip(s / 4 - M_S ** 2, 0, None))
        out = np.zeros_like(s)
        for q in "udscbt":
            m = KINEMATIC_MASSES[q]
            pq = np.sqrt(np.clip(s / 4 - m * m, 0, None))
            out += 3 * c * c * p * pq * (1 - np.clip(1 - 4 * m * m / s, 0, None) / 3) / (2 * math.pi)
        return out
    return relic.omega_h2_species([relic.Species(M_S, 1.0), relic.Species(M_S + DELTA, 1.0)], {(0, 1): sigma})


def test_the_relic_of_the_tree_engine_is_the_contacts():
    engine = _engine("unitarity")
    assert engine.omega_h2(engine.point()) == pytest.approx(_analytic_omega(), rel=2e-3)


def test_the_auxiliary_vector_has_no_width():
    mb, rules, _ = _engine("unit").at(_engine("unit").point())
    assert all(p.width == 0 for p in rules.particles if current_contact.is_auxiliary(p.name))
    assert current_contact.contact_scales(rules) == pytest.approx([LAMBDA])


def test_the_default_criterion_refuses_and_unitarity_computes():
    unit, unitarity = _engine("unit"), _engine("unitarity")
    assert "Λ/3" in unit.domain(unit.point())
    assert unitarity.domain(unitarity.point()) == ""
    from adroit.parameter_space.portals import generic
    mb, rules, _ = unitarity.at(unitarity.point())
    # 2√N a₁ at √s = 2.1 m_S, N = 36 quark channels (the lepton current, at 100 TeV, adds 4 × 10⁻⁷ of it)
    eps = 2 * 6 * (2.1 * M_S) ** 2 / (24 * math.sqrt(2) * math.pi * LAMBDA ** 2)
    assert generic._current_eps(mb, rules) == pytest.approx(eps, rel=1e-4)


def test_inelastic_O1_of_the_split_scalar():
    from adroit.parameter_space.portals import generic_dd
    engine = _engine("unitarity")
    mb, rules, _ = engine.at(engine.point())
    found = generic_dd.scattering(mb, rules)
    assert found.inelastic and found.splitting_kev == pytest.approx(250.0, rel=1e-6)
    assert found.inelastic_nucleon.c1_p == pytest.approx(3 / LAMBDA ** 2, rel=1e-9)
    assert found.inelastic_nucleon.c1_n == pytest.approx(3 / LAMBDA ** 2, rel=1e-9)


def test_calchep_export(tmp_path):
    from adroit.constraints import micromegas as mo
    try:
        install = mo.resolve_install(None)
    except (FileNotFoundError, RuntimeError, OSError):
        pytest.skip("micrOMEGAs is not installed")
    if not (install / calchep_export.SM_TEMPLATE).is_dir():
        pytest.skip("micrOMEGAs's SingletDM is not installed")
    engine = _engine("unitarity")
    mb, rules, _ = engine.at(engine.point())
    calchep_export.write(rules, tmp_path, install)
    lagrangian = (tmp_path / "lgrng1.mdl").read_text()
    assert "m1.p2-m1.p3" in lagrangian and "i*ADg0" in lagrangian
    assert "G(m3)*(1-G5)" in lagrangian                 # the lepton doublet's chiral current
    assert "~x1" not in (tmp_path / "prtcls1.mdl").read_text()
