"""ADROIT's relic density beside micrOMEGAs's, for the portals micrOMEGAs ships (an optional cross-check).

micrOMEGAs (``constraints.micromegas``) has its own models of the inert doublet (with W W* and
Z Z* final states), the real scalar singlet and a Z′ coupling to 3(B − L). For a library entry
and a point, ``crosscheck`` maps the slots onto micrOMEGAs's parameters, with the same
electroweak inputs and Higgs width where the model allows, and returns both Ωh².
"""

from __future__ import annotations

import math

from adroit.core.state import StrictModel
from adroit.parameter_space.classes import Point

# The inert-doublet UFO's electroweak inputs (α = 1/128.9, M_W = 79.947, M_Z = 91.1876), passed to micrOMEGAs.
IDM_EW = {"EE": math.sqrt(4.0 * math.pi / 128.9), "SW": math.sqrt(1.0 - (79.947 / 91.1876) ** 2), "MW": 79.947}


def _idm(p: Point) -> dict[str, float]:
    return {"M_H0": p.m_chi, "M_A0": p.m_chi + p.g_q, "M_Hpm": p.m_med, "lambda_345": p.g_chi, "lambda_2": 0.5,
            "m_h": 125.09, **IDM_EW}


MAPPINGS = {
    "inert_doublet": ("IDM", _idm),
    "higgs_portal_scalar": ("SingletDM", lambda p: {"M_S": p.m_chi, "lambda_hs": p.g_chi, "m_h": 125.09}),
    "b_minus_l": ("ZpPortal", lambda p: {"M_DM": p.m_chi, "M_Zp": p.m_med, "g_SM": p.g_q / 3.0, "g_DM": p.g_chi}),
}


class CrossCheck(StrictModel):
    """Ωh² of one point from ADROIT and from micrOMEGAs."""

    entry: str
    point: Point
    adroit: float | None
    micromegas: float | None = None
    model: str = ""
    version: str = ""
    error: str = ""

    @property
    def ratio(self) -> float | None:
        """ADROIT's Ωh² over micrOMEGAs's, or None unless both are available and non-zero."""
        return self.adroit / self.micromegas if self.adroit and self.micromegas else None


def crosscheck(entry_id: str, point: Point, its_equation_of_state: bool = False) -> CrossCheck:
    """Both Ωh² at the point (micrOMEGAs with W W*, Z Z* final states and its own widths, so the Higgs's
    decays into dark matter are in both). ``its_equation_of_state``: ADROIT's side solved with micrOMEGAs' own degrees
    of freedom (Drees, Hajkarim & Schmitz, its ``Data/hgEff/DHS.thg``), so that the two codes are compared like with
    like; with ADROIT's (Saikawa & Shirai) its Ωh² is 3.7% higher at the cross-check's points
    (``docs/relic_low_mass.md``)."""
    from adroit.constraints import micromegas as mo
    from adroit.parameter_space import library
    if entry_id not in MAPPINGS:
        raise KeyError(f"micrOMEGAs has no model for {entry_id!r}; it has {', '.join(MAPPINGS)}")
    model, mapping = MAPPINGS[entry_id]
    from adroit.constraints import relic
    engine = library.entry(entry_id).model_class
    if its_equation_of_state:
        with relic.equation_of_state(relic.tabulated_dof(mo.resolve_install(None) / "Data" / "hgEff" / "DHS.thg")):
            ours = engine.omega_h2(point)
    else:
        ours = engine.omega_h2(point)
    request = mo.OmegaRequest(model=model, params=mapping(point), settings={"vv_modes": ["1:1"]})
    result = mo.run_micromegas(request)
    return CrossCheck(entry=entry_id, point=point, adroit=ours, micromegas=result.omega_h2, model=model,
                      version=result.version, error=result.error or "")


# --- a typed model through its CalcHEP export (branch oq-scalar-contact) ------------------------------------------

SHADOWED = ("CalcHEP_src", "include", "Data", "Packages", "calchep.ini")   # read only: linked
COPIED = ("lib", "sources")                                                 # rebuilt by a project's make: copied


def _shadow(root, install):
    """A folder beside the micrOMEGAs installation's parts, so that a new project builds outside the tools folder:
    the parts a build only reads are linked, the two it rebuilds (``lib``, ``sources``) copied once. Nothing is written
    into the tools folder, which ADROIT fingerprints."""
    import shutil
    root.mkdir(parents=True, exist_ok=True)
    for name in SHADOWED:
        link = root / name
        if not link.exists():
            link.symlink_to(install / name)
    for name in COPIED:
        if not (root / name).exists():
            shutil.copytree(install / name, root / name, symlinks=True)
    return root


def generic_crosscheck(spec, m_chi: float | None = None, workdir=None, its_equation_of_state: bool = False,
                       vv_modes: tuple[str, ...] = ("1:1",)) -> CrossCheck:
    """ADROIT's Ωh² of a typed model beside micrOMEGAs's, from the model's CalcHEP export
    (``model_building.calchep_export``) at its benchmark (or at ``m_chi``). micrOMEGAs's project is built in
    ``workdir`` (default ``runs/micromegas_generic``) beside a shadow of the installation (``_shadow``), its name the
    hash of the exported tables, so a model is compiled once."""
    import hashlib
    import shutil
    import subprocess
    from pathlib import Path
    from adroit.constraints import micromegas as mo
    from adroit.constraints import relic
    from adroit.core.config import child_environment
    from adroit.model_building import calchep_export
    from adroit.parameter_space.portals.generic import GenericModel
    engine = GenericModel.for_spec(spec)
    point = engine.point() if m_chi is None else engine.point().model_copy(update={"m_chi": m_chi})
    if its_equation_of_state:
        with relic.equation_of_state(relic.tabulated_dof(mo.resolve_install(None) / "Data" / "hgEff" / "DHS.thg")):
            ours = engine.omega_h2(point)
    else:
        ours = engine.omega_h2(point)
    mb, rules, _ = engine.at(point)
    install = mo.resolve_install(None)
    root = _shadow(Path(workdir or "runs/micromegas_generic").resolve(), install)
    tables = root / "tables"
    shutil.rmtree(tables, ignore_errors=True)
    try:
        calchep_export.write(rules, tables, install, title=spec.name[:60])
    except calchep_export.ExportError as error:
        return CrossCheck(entry=spec.name, point=point, adroit=ours, error=f"no CalcHEP export: {error}")
    digest = hashlib.sha256(b"".join((tables / f"{n}1.mdl").read_bytes()
                                     for n in ("vars", "func", "prtcls", "lgrng"))).hexdigest()[:12]
    project = root / f"m{digest}"
    exe = project / mo.EXECUTABLE_NAME
    if not exe.is_file():
        project.mkdir(exist_ok=True)
        subprocess.run(["tar", "-xf", str(root / "sources" / "new.tar")], cwd=project, check=True)
        for f in tables.iterdir():
            shutil.copy(f, project / "work" / "models" / f.name)
        shutil.copy(Path(mo.__file__).with_name(mo.C_SOURCE_NAME), project / mo.C_SOURCE_NAME)
        built = subprocess.run(["make", f"main={mo.C_SOURCE_NAME}"], cwd=project, capture_output=True, text=True,
                               env=child_environment())
        if built.returncode or not exe.is_file():
            return CrossCheck(entry=spec.name, point=point, adroit=ours, model=project.name,
                              error=f"micrOMEGAs build failed: {(built.stdout + built.stderr)[-400:]}")
    settings = mo.OmegaSettings(vv_modes=list(vv_modes))
    run = subprocess.run(mo.build_command(exe, {}, settings), cwd=project, capture_output=True, text=True,
                         timeout=settings.timeout_s, env=child_environment())
    parsed = mo.parse_output(run.stdout)
    omega, _ = mo._summarise(parsed, settings) if parsed["done"] and not parsed["errors"] else (None, None)
    return CrossCheck(entry=spec.name, point=point, adroit=ours, micromegas=omega, model=project.name,
                      version=mo.install_version(install), error="; ".join(parsed["errors"]))
