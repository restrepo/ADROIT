---
name: adroit-model
description: Build an ADROIT dark-matter model (the typed model file that `adroit track1` runs) from whatever the user gives - an idea in words with a budget ("a real scalar singlet with a Z2 symmetry and a Higgs portal, with a budget of 1 USD"), a paper (arXiv id, PDF or TeX, with its section or equation numbers), a Lagrangian typed or pasted, a field content (spins and charges), a Lagrangian in words, or an existing model to revise - without an API key. A paper or a Lagrangian is written as a typed model by Claude and audited by ADROIT's deterministic code ($0); an idea goes through ADROIT's own model builder, whose requests are answered by fresh subagents through ADROIT's MCP hand-off (estimated cost counted against the budget, billed to no key). Every model is then checked against its source term by term and, where the source quotes numbers, against its benchmarks. Use whenever the user wants a model in ADROIT, wants to reproduce or check a paper's model or numbers with ADROIT, or wants to compare two models.
---

# Models for ADROIT, from any input, without an API key

ADROIT (`adroit idea`, `adroit track1`) needs a model as a typed file: fields with their charges, couplings with
values, interaction terms. This skill makes that file from what the user gives, and never trusts it unchecked:
ADROIT's audit (Lorentz and gauge invariance, spins, hermiticity, dimensions, self-conjugate identities, and every
term the symmetries allow that the model leaves out) runs on every model, and the model is compared with its source.

**ADROIT checkout.** `ADROIT_DIR`: the repository holding this skill (`.claude/skills/adroit-model` is two levels
below its root), or the folder the user names. Run the CLI as `.venv/bin/adroit` and the scripts with `.venv/bin/python`
from `ADROIT_DIR`; relative `runs/...` paths resolve there. `<skill>` below is this skill's folder.

## Inputs, and the route each takes

| The user gives | Route | Cost |
|---|---|---|
| An **idea in words**, optionally with a budget, a number of models, an EFT dimension ("a real scalar singlet with a Z2 symmetry and a Higgs portal, with a budget of 1 USD") | **B**: ADROIT's model builder through the hand-off | the budget caps the estimated cost; nothing billed |
| A **paper**: arXiv id, PDF or TeX, with a section or equation numbers (or "the model of Sec. 3") | **A**: Claude writes the typed model from the equations | $0 |
| A **Lagrangian** typed, pasted or in TeX, with its field content | **A** | $0 |
| A **Lagrangian in words** ("a Dirac fermion coupled to a Z′ with vector couplings g_χ and g_q") | **A**, writing the terms it states; **B** with `--lagrangian-text` only if the user asks for ADROIT's own intake | $0 (A) |
| A **field content** only (spins, charges, the stabilising symmetry) | **C**: `adroit idea --fields` writes every allowed term; values from the source or the user, then A | $0 |
| An **existing model file** to revise, or a library portal (`adroit portals`) | **A** on a copy | $0 |
| **Two models** to compare (a paper's and ADROIT's, two papers') | step 4 alone | $0 |

When the request mixes them (an idea plus "as in arXiv:XXXX"), take the most specific source (the paper) for route A,
and use the words for anything the paper leaves open. If a needed value (a mass, a coupling) is in no source, ask the
user, or take a benchmark the source states and say so. **A budget** given in the request ("1 USD") is the `--budget`
of route B (`--budget 1.00`); without one, use 1.00 and say so. Route B through the hand-off bills no key: the budget
then caps the run's estimated tokens at the requested model's API price, as on a key. Use the user's own API key (no
hand-off) only if they ask for it, and never beyond the budget they gave.

## Route A: write the typed model from the source

1. **Get the source exactly.** For an arXiv paper take its TeX (`https://arxiv.org/e-print/<id>`, a tarball: unpack
   it in its own new folder) and the PDF for the equation numbers as printed (`pdftotext -layout`). Find the field
   content (spins, $SU(3)\times SU(2)\times U(1)_{Y}$ and new $U(1)$ charges, the stabilising symmetry), the Lagrangian,
   the sign conventions (metric, covariant derivative, $V$ against $\mathcal{L}$) and every number the source quotes
   (masses, couplings, $\Omega h^2$, cross sections, exclusions).
2. **Write the model** in `runs/paper_models/<short_name>.yaml`, following `references/modelspec.md` (schema, Lorentz
   labels, conventions) and the worked example `examples/bl_stueckelberg_eq5.yaml` (the ADROIT paper's Stueckelberg
   $B-L$ model, arXiv:2611.38197, Sec. 5.2, Eqs. (5.1)-(5.2)). What matters most:
   - every value and mass from the source, its `justification` citing the equation, table or figure;
   - `coupling` is the term's **coefficient in $\mathcal{L}$**: a potential $V\supset\lambda X$ enters with the
     opposite sign; charge factors go in the formula (`g_BL/3`), not in the value;
   - Standard Model fermions charged under a new $U(1)$ are listed as fields with their charges **and** their
     currents written as terms (ADROIT's generic completion takes them neutral under new groups);
   - the source's names and equation numbers in each term's `text`;
   - every simplification (a mixing set to zero, a state left out, a mass mechanism not modelled) in `assumptions`.
3. **Audit it ($0):**

   ```bash
   .venv/bin/adroit idea --lagrangian runs/paper_models/<name>.yaml --out runs/idea_<name>
   ```

   The report (`runs/idea_<name>/report.md`) must say **Valid**. For each **Missing term**: add it if the source has
   it, or state in `assumptions` that the source sets it to zero. Repeat until valid and accounted for. The runnable
   file is `runs/idea_<name>/models/<Name>.yaml`.

## Route B: an idea, through ADROIT's model builder and the hand-off

1. Start the run. With the `adroit` MCP server in the session, call `adroit_run` with
   `args: ["idea", "--text", "<the idea, as the user wrote it>", "--models", "<n, default 1>", "--budget", "<USD>",
   "--out", "runs/idea_<short_name>"]`. Without it:

   ```bash
   .venv/bin/python <skill>/scripts/handoff.py run --label <name> -- idea --text "<idea>" --models 1 --budget 1.00 --out runs/idea_<name>
   ```

   (`--eft 5` or `6` adds the dark matter's effective operators, if asked.)
2. Answer each request: `adroit_next_request` (or `handoff.py next RUN_ID --save req.json`) gives a `system` prompt
   and a `prompt`. Give **both, verbatim and nothing else**, to a **fresh subagent on the requested model**
   (`claude-opus-5-5` by default: the model ADROIT's paper used) told to use no tools and reply with only the JSON
   the system prompt asks for. Submit its reply **unchanged** with `adroit_submit_answer` (or `handoff.py submit
   RUN_ID REQUEST_ID answer.json --by "<model> (subagent)"`). Never edit, merge or write an answer yourself: the point
   is an answer as close as possible to one made on an API key. ADROIT validates it and asks again if it is invalid.
   An idea run usually asks twice: the field content (ModelProposals), then the coupling values (ValueProposals).
3. When `next` says the run has exited, read `runs/idea_<name>/report.md`: the audit, the missing terms, the flags,
   and the runnable models under **Runnable models**, with the estimated cost.

## Route C: a field content

Write the fields as in `references/modelspec.md` (no terms), run `.venv/bin/adroit idea --fields <file> --out
runs/idea_<name>`, read the generated terms in the report, then continue as route A with the values the source
gives for the terms it uses (and the others stated as zero in `assumptions`).

## 4. Check every model against its source

- A table: each term of the source's equations against the model's term (fields, structure, coefficient), each
  charge, each mass, each assumption the builder added.
- Two independent models of the same physics (route A from a paper and route B from its own words, or a model
  against ADROIT's catalog or portal library) are compared as physics:

  ```bash
  .venv/bin/python <skill>/scripts/compare_models.py A.yaml B.yaml
  ```

  Fields are matched by quantum numbers (not names), terms by numerical coefficient; it prints `AGREE` or each
  difference and exits 1 on any. A difference is a mistake to fix or a convention to explain.

## 5. Check ADROIT's numbers against the source's

- A scan or verdict the source reports: its `adroit track1` command if it gives one, on the new model file (same
  `--x/--y`, `--halo`, `--propagation`, `--profile none`); compare thermal solutions, exclusions and the figure.
- A relic density at a benchmark: a small `track1` grid around the point, or `adroit crosscheck <portal>` for the
  library portals `inert_doublet`, `higgs_portal_scalar` and `b_minus_l` (also runs micrOMEGAs).
- Before any `track1` run, nothing may be writing to the tools folder (`~/agentic-dm-tools`: a setup, fetch or
  MadGraph build): ADROIT fingerprints it and discards a run whose inputs changed. Run long scans in the background.

## 6. Save and report

- Optionally save the model as a reviewed catalog revision ($0):
  `.venv/bin/adroit models import runs/paper_models/<name>.yaml --source <paper.pdf or .tex>`.
- Report the model file (send it to the user), the audit verdict, the term-by-term table with the source's equation
  numbers, the comparisons and their outcome, the cost (route B: estimated, billed to no key), and every value or
  assumption the source did not fix.

## Why not ADROIT's paper intake

`adroit models paper` and `--lagrangian-text` are paid language-model intakes, and the paper intake sends page
images, which the hand-off (text only) refuses. Route A does the same reading with no key, and ADROIT's deterministic
audit, not the intake, decides whether the model is valid.
