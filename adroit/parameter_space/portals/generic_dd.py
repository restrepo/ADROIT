"""Direct detection for the generic engine (G5): the tree level, the loop library keyed by structure, inelastic
scattering and the fallback.

**The tree level** is ``model_building.dd_matching``: G2's vertices matched onto DirectDM's basis, and c₁, c₄ at q → 0.

**The loop library**, consulted where the tree-level spin-independent coupling vanishes:
- **an electroweak multiplet:** dark matter that is (to 99%) one SU(2) n-plet of hypercharge Y, n ≤ 5, gets the
  n-plet engine's two-loop σ_SI (``nplet.sigma_si``: Bottaro et al., with Hisano et al.'s nucleon inputs);
- **a coloured partner of Majorana dark matter** (one chirality): the scalar, twist-2 and gluon couplings of Hisano,
  Ishiwata & Nagata (``loops.coloured_partner_si``), c₁ = 2f_N as in ``portals.tchannel``;
- **a lepton partner of Majorana dark matter:** its anapole (``loops.anapole_moment``), compared through Path 1's
  tabulated structure (``operator_limits``).

**Inelastic scattering.** A Z₂-odd neutral state within xenon's kinematic reach (450 keV) above the dark matter,
joined to it by a vector that also couples to quarks, scatters inelastically. That is compared through Path 1 only:
the point's direct detection is ``inelastic`` if nothing scatters elastically, and the inelastic channel is pending
either way.

**The fallback.** Where no tree-level coupling survives at q → 0 and no loop entry applies, the scattering is
loop-dominated and not computed: the searches are undecided, and the reason is pending.

**Path 1** receives DirectDM's full nonrelativistic operator set (``interaction``), with every coefficient's q
dependence, for any comparison that needs more than c₁ and c₄.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from adroit.model_building import dd_matching as dd
from adroit.parameter_space.portals.base import Nucleon, c1_of_sigma

XENON_REACH_GEV = 450e-6               # the largest splitting xenon can scatter across (``nplet``)
PURE = 0.99                            # a state this much one field is that field's multiplet
LEPTONS = {"e": 0.000511, "mu": 0.10566, "tau": 1.77686}


@dataclass
class Scattering:
    """What the generic engine says about direct detection at one point."""
    nucleon: Nucleon
    matching: dd.Matching
    route: str                                  # tree, loop (...), tree + loop (...), inelastic, none
    pending: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    inelastic: bool = False
    # where the scattering is inelastic only: the splitting δ to the partner (keV) and the off-diagonal vertex's
    # nucleon couplings at q → 0 (OB-12, 2026-12-01; None where they cannot be established, and why)
    splitting_kev: float = 0.0
    inelastic_nucleon: Nucleon | None = None
    inelastic_reason: str = ""


# --- the loop library ------------------------------------------------------------------------------------------

def _composition(mb, state) -> tuple[str, float]:
    """(the dominant field, its share of the state)."""
    from adroit.parameter_space.portals.generic_checks import dominant_field
    from adroit.parameter_space.portals.generic_lr import _share
    f = dominant_field(mb, state)
    return f.name, _share(state, f.name)


def _multiplet(mb) -> tuple[float, float, str] | None:
    """(c₁ᵖ, c₁ⁿ, label) of a pure electroweak n-plet, n ≤ 5."""
    from adroit.parameter_space.portals.nplet import sigma_si
    dm = mb.spectrum.dark_matter()
    name, share = _composition(mb, dm)
    f = mb.gauge.spec.field(name)
    n, y = f.charges.su2, abs(f.charges.hypercharge)
    if n < 2 or n > 5 or share < PURE or dm.spin != 0.5:
        return None
    (sp, sgp), (sn, sgn) = sigma_si(n, y, "p"), sigma_si(n, y, "n")
    m = dm.mass_gev
    return c1_of_sigma(sp, m, sgp), c1_of_sigma(sn, m, sgn), f"the electroweak {n}-plet's loops (n-plet engine)"


def _coloured(m: dd.Matching) -> tuple[float, float, str] | None:
    """(c₁ᵖ, c₁ⁿ, label) of Majorana dark matter's coloured partners of one chirality (``loops``)."""
    from adroit.constraints import loops
    if m.dm_type != "M" or not m.partners:
        return None
    fp = fn = 0.0
    for pt in m.partners:
        left, right = abs(pt.y_left), abs(pt.y_right)
        if (left and right) or pt.quark not in loops.MOMENTS["p"]:
            return None
        a, b = loops.coloured_partner_si(m.dm_mass, pt.mass, max(left, right), pt.quark)
        fp, fn = fp + a, fn + b
    return 2.0 * fp, 2.0 * fn, "the coloured partners' scalar, twist-2 and gluon couplings (Hisano et al.)"


def _lepton_partner(mb, rules) -> Nucleon | None:
    """The anapole of Majorana dark matter with charged scalar lepton partners (``loops.anapole_moment``): the sum
    over every lepton vertex and partner, whose loops add (the audit loop's AL4-03, 2026-11-16: the first vertex alone
    had been taken, so one partner coupled to e, μ and τ gave 1.90 times too small an anapole)."""
    from adroit.constraints import loops
    dm = mb.spectrum.dark_matter()
    if dm.kind != "majorana":
        return None
    by = {p.name: p for p in rules.particles} | {p.anti: p for p in rules.particles if p.anti}
    moments = {}
    for v in rules.vertices:
        if v.kind != "FFS" or v.legs[0] != dm.name or v.legs[1] not in LEPTONS:
            continue
        phi = by.get(v.legs[2])
        if phi is None or phi.parity != -1 or phi.spin != 0 or phi.colour != "1":
            continue
        y = max(abs(v.c - 1j * v.c2), abs(v.c + 1j * v.c2))
        key = (LEPTONS[v.legs[1]], phi.name)                 # a vertex and its conjugate are one loop
        moments[key] = max(moments.get(key, 0.0), loops.anapole_moment(dm.mass_gev, phi.mass, y, key[0]))
    if not moments:
        return None
    return Nucleon(structure="anapole", scale=sum(moments.values()))


# --- inelastic scattering --------------------------------------------------------------------------------------

UNREDUCED = ("C62", "C63", "C76", "C77", "C78")      # DirectDM's momentum-suppressed operators: not O1 or O4 at q → 0


def inelastic_couplings(mb, rules, partner: str) -> tuple[Nucleon | None, str]:
    """(the nucleon couplings at q → 0 of the dark matter's off-diagonal vertex to ``partner``, or None; why not)
    (OB-12): the pair matched as a Dirac current through each exchanged boson, the top integrated out as in the
    ordinary matching (the auditor's OIR-02: a scalar exchange's top had been dropped, and its gluon coupling with it).
    Between two Majorana states the vector vertex is imaginary (χ̄₁γ^μχ₂ = −χ̄₂γ^μχ₁); only |c|² enters an inelastic
    rate (its final state differs, so it interferes with no elastic amplitude), so one overall phase, the leading
    vertex's, is removed. The result equals the elastic Dirac current's with the Majorana mass set to zero (the test of
    this normalisation). None, with the reason, where the exchanges' phases differ after that, a vector and a scalar
    part both appear, an operator that is not O1 or O4 at q → 0 appears (OIR-05: a momentum-suppressed one had been
    dropped and the scattering left zero), or nothing couples."""
    import cmath
    from dataclasses import replace
    from adroit.model_building.feynman import yukawa_mass
    dm = mb.spectrum.dark_matter()
    found = dd.exchanges(rules, dm.name, partner, "D")
    leads = [v if abs(v) >= abs(a) else a for x in found for v, a in [x.dm]]
    lead = max(leads, key=abs, default=0j)
    if not abs(lead):
        return None, "nothing couples the dark matter to its partner through a boson that couples to quarks"
    turn = cmath.exp(-1j * cmath.phase(lead))
    turned = [replace(x, dm=(x.dm[0] * turn, x.dm[1] * turn)) for x in found]
    if any(abs(complex(c).imag) > 1e-9 * abs(lead) for x in turned for c in x.dm):
        return None, "its exchanges' vertices differ in phase: their interference is not reduced here"
    masses = {q: yukawa_mass(q) for q in dd.QUARKS}
    c: dict[str, float] = {}
    notes: list[str] = []
    for x in turned:
        carried = dd._carried(mb, x, masses, notes)
        if carried is None:
            return None, notes[-1] if notes else "its quark couplings carry two Yukawa conventions"
        dd._fermion_exchange(c, x, carried)
    dd._top(c, "D", notes)                     # the top integrated out, as ``dd_matching.match`` does (OIR-02)
    scale = max((abs(v) for v in c.values()), default=0.0)
    unreduced = sorted({k[:3] for k, v in c.items() if k.startswith(UNREDUCED) and abs(v) > 1e-12 * scale})
    if unreduced:
        return None, (f"its off-diagonal vertex gives momentum-suppressed operators ({', '.join(unreduced)}, "
                      "DirectDM's basis) whose inelastic response is not computed")
    n = dd.nucleon_couplings(dd.Matching("D", dm.mass_gev, turned, [], {k: v for k, v in c.items() if v}, notes,
                                         masses, {}))
    out = {}
    for name in ("c1_p", "c1_n"):
        even, odd = n[name], n[f"{name}_odd"]
        if even and odd:                       # both parts: their relative sign is not a single operator's
            return None, "its coherent coupling has both a vector and a scalar part, whose interference is not reduced"
        out[name] = even or odd                # one part: its sign kept, and with it the isospin
    out.update(c4_p=n["c4_p"], c4_n=n["c4_n"])
    scale = max(abs(v) for v in out.values())
    if not scale:
        return None, "its off-diagonal vertex gives no O1 or O4 coupling at q → 0"
    out = {k: (v if abs(v) > 1e-12 * scale else 0.0) for k, v in out.items()}     # rounding noise is not a coupling
    return Nucleon(**out), ""


def scalar_inelastic_couplings(mb, rules, partner: str) -> tuple[Nucleon | None, str]:
    """(c₁ᵖ, c₁ⁿ at q → 0 of a scalar dark matter's off-diagonal vector vertex to ``partner``, or None; why not)
    (branch ``oq-scalar-contact``). The two real states of a split complex scalar, S_R and S_I, are joined only by the
    current J_S = S_I∂S_R − S_R∂S_I; each neutral vector X with X·J_S and quark currents is matched as the elastic
    complex scalar's (``dd_matching._scalar_exchange``: C61q = −g_S b_q/m_X², the VSS vertex taken between the two
    states), so c₁ᴺ = 2C61u + C61d (p), C61u + 2C61d (n), the normalisation in which the elastic complex scalar of the
    same couplings has σ = μ²c₁²/π. One overall phase (the VSS vertex of two real fields is imaginary) is removed, as
    for fermions; only |c|² enters the inelastic rate. A scalar exchange between the two states (SSS) is not reduced
    here, and says so."""
    import cmath
    from dataclasses import replace
    from adroit.model_building.feynman import yukawa_mass
    dm = mb.spectrum.dark_matter()
    found = [x for x in dd.exchanges(rules, dm.name, partner, "C") if x.spin == 1]
    if any(x.spin == 0 for x in dd.exchanges(rules, dm.name, partner, "C")):
        return None, "a scalar joins the dark matter to its partner: its inelastic matching is not computed"
    lead = max((x.dm[0] for x in found), key=abs, default=0j)
    if not abs(lead):
        return None, "nothing couples the dark matter to its partner through a vector that couples to quarks"
    turn = cmath.exp(-1j * cmath.phase(lead))
    turned = [replace(x, dm=(x.dm[0] * turn, 0j),
                      quarks=dict(x.quarks)) for x in found]
    if any(abs(complex(x.dm[0]).imag) > 1e-9 * abs(lead) for x in turned):
        return None, "its exchanges' vertices differ in phase: their interference is not reduced here"
    masses = {q: yukawa_mass(q) for q in dd.QUARKS}
    c: dict[str, float] = {}
    for x in turned:
        dd._scalar_exchange(c, replace(x, dm=(x.dm[0].real, 0.0)), masses)
    c = {k: complex(v).real for k, v in c.items()}
    out = {"c1_p": 2 * c.get("C61u", 0.0) + c.get("C61d", 0.0), "c1_n": c.get("C61u", 0.0) + 2 * c.get("C61d", 0.0),
           "c4_p": 0.0, "c4_n": 0.0}
    scale = max(abs(v) for v in out.values())
    if not scale:
        return None, "its off-diagonal vertex gives no O1 coupling at q → 0"
    return Nucleon(**{k: (v if abs(v) > 1e-12 * scale else 0.0) for k, v in out.items()}), ""


def inelastic_state(mb, rules) -> tuple[str, float, str] | None:
    """(the partner, its splitting in GeV, the boson joining them) of ``inelastic_partner``; None if none."""
    dm = mb.spectrum.dark_matter()
    near = {s.name: s.mass_gev - dm.mass_gev for s in mb.spectrum.states
            if s.parity == -1 and s.charge == 0 and s.name != dm.name and 0 < s.mass_gev - dm.mass_gev < XENON_REACH_GEV}
    if not near:
        return None
    to_quarks = {v.legs[2].rstrip("~") for v in rules.vertices
                 if v.kind in ("FFV", "FFS") and v.legs[0].rstrip("~") in dd.QUARKS}
    for v in rules.vertices:
        if v.kind not in ("FFV", "FFS", "VSS", "SSS"):
            continue
        bosons = [x for x in v.legs if x.rstrip("~") in to_quarks]
        if len(bosons) != 1:
            continue
        ends = {x.rstrip("~") for x in v.legs if x != bosons[0]}
        other = (ends - {dm.name}).pop() if dm.name in ends and len(ends) == 2 else None
        if other in near:
            return other, near[other], bosons[0]
    return None


def inelastic_partner(mb, rules) -> str:
    """A neutral Z₂-odd state within xenon's reach above the dark matter, joined to it by a boson that couples to
    quarks (a vector through FFV or VSS, a scalar through FFS or SSS); "" if none. The audit's G5-2 (G12): a scalar
    dark matter joined to its partner through a VSS vertex (the inert doublet's H⁰A⁰Z) had not been found."""
    dm = mb.spectrum.dark_matter()
    near = {s.name: s.mass_gev - dm.mass_gev for s in mb.spectrum.states
            if s.parity == -1 and s.charge == 0 and s.name != dm.name and 0 < s.mass_gev - dm.mass_gev < XENON_REACH_GEV}
    if not near:
        return ""
    to_quarks = {v.legs[2].rstrip("~") for v in rules.vertices
                 if v.kind in ("FFV", "FFS") and v.legs[0].rstrip("~") in dd.QUARKS}
    for v in rules.vertices:
        if v.kind not in ("FFV", "FFS", "VSS", "SSS"):
            continue
        bosons = [x for x in v.legs if x.rstrip("~") in to_quarks]
        if len(bosons) != 1:
            continue
        ends = {x.rstrip("~") for x in v.legs if x != bosons[0]}
        other = (ends - {dm.name}).pop() if dm.name in ends and len(ends) == 2 else None
        if other in near:
            return f"{other}, {1e6 * near[other]:.3g} keV above the dark matter, through {bosons[0]}"
    return ""


# --- assembling the point ----------------------------------------------------------------------------------------

def _tree(m: dd.Matching) -> dict[str, float]:
    return dd.nucleon_couplings(m)


def scattering(mb, rules) -> Scattering:
    """The point's direct detection (module docstring)."""
    m = dd.match(mb, rules)
    c = _tree(m)
    notes = list(m.notes) + dd.contact_notes(m)
    route = "tree" if any(c.values()) else ""
    if not (c["c1_p"] or c["c1_n"] or c["c1_p_odd"] or c["c1_n_odd"]):
        loop = _multiplet(mb) if not c["c4_p"] and not c["c4_n"] else None
        loop = loop or _coloured(m)
        if loop:
            c["c1_p"], c["c1_n"], label = loop
            route = f"{route} + loop ({label})" if route else f"loop ({label})"
    pending = [f"direct detection: {dd.TENSOR_CONTACT}"] if dd.TENSOR_CONTACT in m.notes else []
    pending += [f"direct detection: {n}" for n in m.notes if dd.MIXED_CONVENTION in n]
    partner = inelastic_partner(mb, rules)
    if partner:
        pending.append(f"direct detection: inelastic scattering to {partner}, compared through Path 1 only")
    if any(c.values()):
        return Scattering(Nucleon(**c), m, route, pending, notes, inelastic=bool(partner))
    anapole = _lepton_partner(mb, rules)
    if anapole is not None:
        return Scattering(anapole, m, "loop (the lepton partner's anapole)", pending, notes)
    if partner:
        name, delta, _ = inelastic_state(mb, rules)
        spin = mb.spectrum.dark_matter().spin
        coupled, why = inelastic_couplings(mb, rules, name) if spin == 0.5 else (
            scalar_inelastic_couplings(mb, rules, name) if spin == 0 else
            (None, "the dark matter is a vector: its inelastic matching is not computed"))
        return Scattering(Nucleon(suppressed="inelastic only"), m, "inelastic", pending, notes, inelastic=True,
                          splitting_kev=delta * 1e6, inelastic_nucleon=coupled, inelastic_reason=why)
    suppressed = dd.momentum_suppressed(m)
    if suppressed:
        return Scattering(Nucleon(suppressed=f"momentum-suppressed at tree level ({', '.join(suppressed)})"), m,
                          "tree (momentum-suppressed)", pending, notes)
    pending.append("direct detection: loop-dominated, not computed (no tree-level coupling at q → 0 and no loop "
                   "entry for this structure)")
    return Scattering(Nucleon(suppressed="loop-dominated, not computed"), m, "none", pending, notes)


def interaction(m: dd.Matching, name: str):
    """DirectDM's full nonrelativistic interaction of the tree-level coefficients ((particle, InteractionModel)), or
    None where DirectDM does not apply (spin-1 dark matter, no coefficient, DirectDM not set up)."""
    from adroit.library.interactions import quark_level as ql
    if m.dm_type == "V" or not m.coefficients or not ql.available():
        return None
    model = ql.QuarkLevelModel(name=name, dm_type=ql.DMType(m.dm_type), flavours=5, coefficients=m.coefficients,
                               dropped=list(m.notes), references=["G5 tree-level matching (dd_matching)"])
    return ql.to_interaction(model, m.dm_mass)
