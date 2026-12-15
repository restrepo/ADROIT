"""Compare two ADROIT models (ModelSpec YAML, bare or under 'spec:') as physics, not as text.

Fields are matched by their quantum numbers (role, spin, self-conjugation, chirality, generations, SU(3), SU(2), Y,
the new U(1) charges renamed through the field match, Z2 parity), never by name, so BL and Zp are the same field when
nothing else differs. Terms are matched by their fields (through that map, with conjugation) and Lorentz structure,
and their coefficients compared numerically with each model's own coupling values. Standard Model fields keep their
names. Usage (inside ADROIT's environment, for adroit.core.arithmetic):

    .venv/bin/python compare_models.py A.yaml B.yaml [--rtol 1e-6]

Exit 0 when the two agree; otherwise each difference is listed and the exit code is 1.
"""
from __future__ import annotations

import argparse
import math
import sys
from collections import Counter

import yaml

from adroit.core.arithmetic import evaluate


def load(path: str) -> dict:
    data = yaml.safe_load(open(path))
    return data.get("spec", data)


def charges(f: dict) -> dict:
    c = {"su3": "1", "su2": 1, "hypercharge": 0.0, "extra": {}}
    c.update(f.get("charges") or {})
    return c


def key(f: dict, groups: dict[str, str]) -> tuple:
    c = charges(f)
    extra = tuple(sorted((groups.get(g, g), round(float(q), 6)) for g, q in (c["extra"] or {}).items() if q))
    return (f["role"], float(f["spin"]), bool(f.get("self_conjugate", False)), f.get("chirality", "") or "",
            int(f.get("generations", 1)), str(c["su3"]), int(c["su2"]), round(float(c["hypercharge"]), 6), extra,
            f.get("dark_parity") if f["role"] != "standard_model" else None)


def match_fields(a: dict, b: dict, problems: list[str]) -> dict[str, str]:
    """b's field names → a's. A new U(1)'s gauge boson is named like the group: the two models' group names are
    paired through their gauge bosons first."""
    fa, fb = {f["name"]: f for f in a["fields"]}, {f["name"]: f for f in b["fields"]}
    ga = {g for f in fa.values() for g in (charges(f)["extra"] or {})}
    gb = {g for f in fb.values() for g in (charges(f)["extra"] or {})}
    groups: dict[str, str] = {}
    bosons_a = [n for n in fa if n in ga]
    bosons_b = [n for n in fb if n in gb]
    if len(bosons_a) == len(bosons_b) == 1:
        groups[bosons_b[0]] = bosons_a[0]
    for g in gb - set(groups):
        if g in ga:
            groups[g] = g
    names: dict[str, str] = {}
    free_a = dict(fa)
    for n, f in fb.items():
        if f["role"] == "standard_model":
            if n in free_a:
                free_a.pop(n)
            else:
                problems.append(f"Standard Model field {n} listed in B only (fine if no term of B uses it)")
            names[n] = n
            continue
        k = key(f, groups)
        hit = [m for m, g in free_a.items() if key(g, {}) == k]
        if len(hit) == 1:
            names[n] = hit[0]
            free_a.pop(hit[0])
        else:
            problems.append(f"field {n} of B has {'no' if not hit else 'several'} match in A by quantum numbers")
    for n, f in fb.items():
        if n in names and f["role"] != "standard_model":
            ma = fa[names[n]].get("mass_gev")
            mb = f.get("mass_gev")
            if (ma is None) != (mb is None) or (ma is not None and not math.isclose(ma, mb, rel_tol=1e-6)):
                problems.append(f"mass of {n} (B) {mb} vs {names[n]} (A) {ma}")
    sm_a = {n for n, f in free_a.items() if f["role"] == "standard_model"}
    for n in sorted(sm_a):
        problems.append(f"Standard Model field {n} listed in A only (fine if no term of A uses it)")
    for n in sorted(set(free_a) - sm_a):
        problems.append(f"field {n} of A has no match in B")
    return names


def terms(spec: dict, rename: dict[str, str]) -> Counter:
    values = {c["name"]: c["value"] for c in spec.get("couplings", []) if c.get("value") is not None}
    out: Counter = Counter()
    for t in spec.get("terms", []):
        try:
            coefficient = evaluate(str(t["coupling"]), values)
        except Exception:                                 # a symbolic coupling: no value
            coefficient = None
        fields = tuple(sorted((rename.get(o["field"], o["field"]), bool(o.get("conjugate", False)))
                              for o in t["fields"]))
        if coefficient == 0:
            continue
        out[(fields, t["lorentz"], bool(t.get("plus_hc", False)),
             None if coefficient is None else round(coefficient, 9))] += 1
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("a")
    ap.add_argument("b")
    args = ap.parse_args()
    a, b = load(args.a), load(args.b)
    problems: list[str] = []
    rename = match_fields(a, b, problems)
    ta, tb = terms(a, {}), terms(b, rename)
    for t in sorted(set(ta) | set(tb), key=str):
        if ta[t] != tb[t]:
            fields = " ".join(f + ("*" if c else "") for f, c in t[0])
            problems.append(f"term {fields} [{t[1]}{', +h.c.' if t[2] else ''}] coefficient {t[3]}: "
                            f"{ta[t]} in A, {tb[t]} in B")
    print(f"field map (B → A): {rename}")
    print(f"terms: {sum(ta.values())} in A, {sum(tb.values())} in B")
    serious = [p for p in problems if "fine if" not in p]
    for p in problems:
        print(("  DIFF  " if p in serious else "  note  ") + p)
    print("AGREE" if not serious else f"DIFFER ({len(serious)})")
    return 0 if not serious else 1


if __name__ == "__main__":
    sys.exit(main())
