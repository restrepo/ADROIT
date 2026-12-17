"""micrOMEGAs cross-check of benchmark B at the relic Lambda_q of check_B.py, several masses."""
import json, yaml
from adroit.core.model_spec import ModelSpec
from adroit.parameter_space.crosscheck import generic_crosscheck
base = yaml.safe_load(open("examples/lzeff_Oq/lzeff_Oq_B_unitarity.yaml"))
lams = {r["m_S"]: r["Lambda_q"] for r in json.load(open("runs/lzeff_Oq_B/results.json"))}
out = []
for m in (300, 1000, 3000):
    d = json.loads(json.dumps(base))
    for f in d["fields"]:
        if f["name"] == "S": f["mass_gev"] = float(m)
    for c in d["couplings"]:
        if c["name"] == "Lq": c["value"] = lams[m]
    spec = ModelSpec.model_validate(d)
    for eos in (False, True):
        x = generic_crosscheck(spec, its_equation_of_state=eos)
        row = {"m_S": m, "Lambda_q": lams[m], "micromegas_eos": eos, "adroit": x.adroit,
               "micromegas": getattr(x, "micromegas", None), "error": x.error}
        print(json.dumps(row, default=str), flush=True); out.append(row)
json.dump(out, open("runs/lzeff_Oq_B/crosscheck.json", "w"), indent=1, default=str)
