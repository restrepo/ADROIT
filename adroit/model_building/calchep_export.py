"""A typed model's dark sector as a CalcHEP model for micrOMEGAs, at one parameter point (branch ``oq-scalar-contact``).

micrOMEGAs ships its own models of three library portals (``constraints.micromegas``); a typed model has none. This
writes one from G2's rules, so that micrOMEGAs computes Ωh² from its own matrix elements, phase space, widths and
Boltzmann solver, and the cross-check shares with ADROIT only the vertices' normalisation:

- **the Standard Model** is micrOMEGAs's own, taken from its ``SingletDM`` model in **unitary gauge** (the W and Z
  without their gauge flag, no Goldstones or ghosts, no loop hgg and hγγ vertices; the real singlet's particle and
  parameters removed), with micrOMEGAs's electroweak inputs and running quark masses;
- **the new states** are G2's: each new particle with its mass and width at the point (Z₂-odd names start with ``~``),
  and each vertex with at least one new leg, its coupling a numerical parameter ``ADg<n>``.

**Conventions.** A CalcHEP vertex is the coefficient of the term in L, with every momentum incoming. G2's FFV vertex
γ(c + c₂γ⁵) with the antiparticle first is CalcHEP's ``F f X`` with factor −c and Lorentz ``G(m3)*(1 ± G5)`` for
r = c₂/c = ±1, or ``G(m3)*(1 + ADr*G5)`` with r a parameter (checked on the Standard Model: G2's u ū A has c = +2e/3 and micrOMEGAs's ``U u A`` −2EE/3). G2's VSS
vertex c(p₂ − p₃) is CalcHEP's ``X S₁ S₂`` with factor ``i*ADg``, ADg = −ic, and Lorentz ``m1.p2-m1.p3`` (a derivative
coupling's factor is imaginary in CalcHEP, as its own Z Z.f h). Only |c|² enters a single
operator's rates, so a common sign convention does not change them; a model whose vertices interfere through a phase
that this mapping does not fix is outside what this export is tested on.

Supported vertices with new legs: FFV, VSS, SSS, SSSS, VVS and VVSS; any other refuses the export (``ExportError``).
A vertex with two or more auxiliary vectors of a contact (``current_contact``) is left out: such a state is never
produced at tree level.
"""

from __future__ import annotations

import re
from pathlib import Path

from adroit.model_building.current_contact import is_auxiliary

SM_TEMPLATE = "SingletDM"
CALCHEP_SM = {"A": "A", "Z": "Z", "g": "G", "W": "W+", "W~": "W-", "h": "h",
              "nu_e": "ne", "nu_e~": "Ne", "e": "e", "e~": "E", "nu_mu": "nm", "nu_mu~": "Nm", "mu": "m", "mu~": "M",
              "nu_tau": "nl", "nu_tau~": "Nl", "tau": "l", "tau~": "L", "u": "u", "u~": "U", "d": "d", "d~": "D",
              "c": "c", "c~": "C", "s": "s", "s~": "S", "t": "t", "t~": "T", "b": "b", "b~": "B"}
SUPPORTED = {"FFV", "VSS", "SSS", "SSSS", "VVS", "VVSS"}


class ExportError(ValueError):
    """The model has a vertex or a state this export does not write."""


def _row(cells: list[str], ref: str) -> str:
    widths = [len(c) for c in ref.split("|")]
    return "|".join(c.ljust(n) for c, n in zip(cells, widths + [0] * len(cells)))


def _read(template: Path, name: str) -> list[str]:
    return (template / f"{name}1.mdl").read_text().split("\n")


def names(rules) -> dict[str, str]:
    """ADROIT name → CalcHEP name, for every particle and antiparticle of the rules."""
    out = dict(CALCHEP_SM)
    n = 0
    for p in rules.particles:
        if p.name in out:
            continue
        n += 1
        odd = "~" if p.parity == -1 else ""
        base = f"{odd}a{n}"[:4] if odd else f"Xa{n}"[:4]
        out[p.name] = base
        if p.anti:
            out[p.anti] = base.upper() if not odd else "~A" + base[2:]
    return out


def _new(name: str) -> bool:
    return name not in CALCHEP_SM


def write(rules, out_dir: Path, micromegas: Path, title: str = "ADROIT export") -> dict[str, str]:
    """Write ``vars1``, ``func1``, ``prtcls1``, ``lgrng1`` and ``extlib1.mdl`` into ``out_dir``; return the name map."""
    template = micromegas / SM_TEMPLATE / "work" / "models"
    table = names(rules)
    out_dir.mkdir(parents=True, exist_ok=True)
    head = lambda lines: [title] + lines[1:]
    (out_dir / "extlib1.mdl").write_text("\n".join(head(_read(template, "extlib"))) + "\n")
    # particles
    rows, ref = [], None
    for line in _read(template, "prtcls"):
        if "~x1" in line:
            ref = line
            continue
        if line.startswith(("Z boson", "W boson")):
            line = line.replace("|1    |G  |", "|1    |   |")
        if line.strip():
            rows.append(line)
    params, couplings, ratios = [], [], []
    for k, p in enumerate(x for x in rules.particles if _new(x.name)):
        if p.colour != "1" or p.charge != 0:
            raise ExportError(f"{p.name}: a coloured or charged new state is not exported")
        mass, width = f"ADM{k}", f"ADW{k}"
        params += [(mass, p.mass, f"mass of {p.name}"), (width, p.width, f"width of {p.name}")]
        spin2 = int(round(2 * p.spin))
        anti = table.get(p.anti, table[p.name]) if p.anti else table[p.name]
        rows.append(_row([f"ADROIT {p.name}"[:15], table[p.name], anti, str(9000101 + k), str(spin2), mass, width,
                          "1", "", p.name, p.name, ""], ref))
    (out_dir / "prtcls1.mdl").write_text("\n".join(head(rows)) + "\n")
    # vertices
    lag = _read(template, "lgrng")
    kept, ref = lag[:3], None
    for line in lag[3:]:
        c = [x.strip() for x in line.split("|")]
        if len(c) < 6:
            continue
        if any(x.endswith(".f") or "~" in x or re.match(r"(A|Z|W[+-])\.[cC]", x) for x in c[:4]):
            continue
        if "LGGH" in c[4] or "LAAH" in c[4]:
            continue
        kept.append(line)
        ref = line
    for v in rules.vertices:
        if not any(_new(x) for x in v.legs):
            continue
        if sum(is_auxiliary(x) for x in v.legs) >= 2:
            continue
        if v.kind not in SUPPORTED:
            raise ExportError(f"a {v.kind} vertex ({', '.join(v.legs)}) is not exported")
        g = f"ADg{len(couplings)}"
        legs = [table[x] for x in v.legs]
        if v.kind == "FFV":
            a, b, x = legs                       # G2: γ(c + c₂γ⁵), antiparticle first (module docstring)
            c, c2 = complex(v.c), complex(v.c2)
            if not v.legs[0].endswith("~") and v.legs[1].endswith("~"):
                a, b, c = b, a, -c               # the opposite order flips c, not c₂
            if abs(c) > 0:
                factor = -c
                r = (c2 / c).real                # CalcHEP's Lorentz part takes no float: ±1 written, else a parameter
                if abs(c2) <= 1e-14 * abs(c):
                    lorentz = "G(m3)"
                elif abs(abs(r) - 1) < 1e-12:
                    lorentz = f"G(m3)*(1{'+' if r > 0 else '-'}G5)"
                else:
                    ratios.append((f"ADr{len(couplings)}", r))
                    lorentz = f"G(m3)*(1+ADr{len(couplings)}*G5)"
            else:
                factor, lorentz = -c2, "G(m3)*G5"
            cells = [a, b, x, ""]
        elif v.kind == "VSS":
            factor, lorentz, cells = -1j * complex(v.c), "m1.p2-m1.p3", legs + [""]   # CalcHEP's factor: i × this
        elif v.kind in ("SSS", "VVS"):
            factor, lorentz, cells = complex(v.c), "1" if v.kind == "SSS" else "m1.m2", legs + [""]
        else:                                    # SSSS, VVSS
            factor, lorentz, cells = complex(v.c), "1" if v.kind == "SSSS" else "m1.m2", legs
        if abs(factor.imag) > 1e-9 * abs(factor):
            raise ExportError(f"the {v.kind} vertex ({', '.join(v.legs)}) is not real in CalcHEP's convention")
        couplings.append((g, factor.real))
        kept.append(_row(cells + [f"i*{g}" if v.kind == "VSS" else g, lorentz], ref))
    (out_dir / "lgrng1.mdl").write_text("\n".join(head(kept)) + "\n")
    # variables and constraints
    var = [l for l in _read(template, "vars") if l.strip() and not re.match(r"(laS|laSH|Mdm1) *\|", l)]
    ref = next(l for l in var if l.startswith("Mh "))
    var += [_row([n, f"{x:.12g}", c], ref) for n, x, c in params]
    var += [_row([n, f"{x:.12g}", "ADROIT vertex coupling"], ref) for n, x in couplings + ratios]
    (out_dir / "vars1.mdl").write_text("\n".join(head(var)) + "\n")
    func = _read(template, "func")
    keep = ("CW", "MW", "Lqcd", "Mb", "Mt", "Mc", "V")
    func = func[:3] + [l for l in func[3:] if l.split("|")[0].strip() in keep]
    (out_dir / "func1.mdl").write_text("\n".join(head(func)) + "\n")
    return table
