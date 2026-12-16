"""Runs one of the lab's notebooks in a fresh kernel and grades the paper's claims against what it measured.

From the lab's root:

    python .lastlab/verify.py <notebook>                      # the minimal (CPU) notebook
    python .lastlab/verify.py <notebook> --env gpu_adjusted   # the GPU-adjusted notebook, on a GPU
    python .lastlab/verify.py <notebook> --smoke              # any notebook with every size knob tiny

A graded run deletes the environment's results file, executes the notebook top to bottom, writes it back with its
outputs, and grades each claim of .lastlab/claims.json against the results the notebook wrote:

    needs_full_scale   the claim has no rule for this environment
    not_run            a rule's metric is missing from the results
    reproduced         every rule holds for every value, and there are at least `seeds` values
    not_reproduced     otherwise

It exits 0 only when no cell failed and every claim with rules is reproduced. A smoke run (LASTLAB_SMOKE=1 in the
kernel) only proves that every cell executes: it grades nothing and keeps the executed copy under
.lastlab/validation/, leaving the notebook itself untouched.
"""

import argparse
import json
import operator
import os
import platform
import resource
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path.cwd()
LASTLAB = ROOT / ".lastlab"
OPS = {"<": operator.lt, "<=": operator.le, "==": operator.eq, ">=": operator.ge, ">": operator.gt}
#: environment -> (the results file its notebook writes, the claim field holding its rules, the verdicts file)
ENVS = {
    "minimal": ("results.json", "minimal", "verdicts.json"),
    "gpu_adjusted": ("results.gpu_adjusted.json", "gpu_adjusted", "verdicts.gpu_adjusted.json"),
}


def execute(notebook: Path, timeout: int):
    """Runs the notebook; returns it, the first failing cell (or None) and a report of the run."""
    nb = nbformat.read(notebook, as_version=4)
    client = NotebookClient(nb, kernel_name="python3", timeout=timeout, allow_errors=True,
                            resources={"metadata": {"path": str(ROOT)}})
    started = time.time()
    crashed = None
    try:
        client.execute()
    except Exception as error:  # a dead kernel (out of memory) or a cell over its timeout
        crashed = f"{type(error).__name__}: {error}"[:2000]
    wall = time.time() - started
    failed, cells = crashed, []
    for index, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        errors = [o for o in cell.get("outputs", []) if o.get("output_type") == "error"]
        if errors and failed is None:
            failed = f"cell {index}: {errors[0].get('ename')}: {errors[0].get('evalue')}"[:2000]
        timing = cell.metadata.get("execution", {})
        cells.append({"cell": index, "start": timing.get("iopub.execute_input"),
                      "end": timing.get("shell.execute_reply"), "error": bool(errors)})
    report = {
        "notebook": notebook.name,
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "wall_seconds": round(wall, 1),
        # the kernel is this process's child; ru_maxrss is in KiB on Linux
        "kernel_peak_rss_mib": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024),
        "python": sys.version.split()[0],
        "machine": platform.platform(),
        "cpu_limit": os.environ.get("CPU_LIMIT"),
        "failed": failed,
        "cells": cells,
    }
    return nb, failed, report


def grade(claim: dict, rules_field: str, results: dict) -> str:
    # a claim without rules of its own for the GPU-adjusted run is graded there by its minimal rules
    rules = claim[rules_field] if rules_field in claim else claim.get("minimal")
    if rules is None:
        return "needs_full_scale"
    if any(rule["metric"] not in results for rule in rules):
        return "not_run"
    for rule in rules:
        values = results[rule["metric"]]
        values = values if isinstance(values, list) else [values]
        if len(values) < claim.get("seeds", 1):
            return "not_reproduced"
        if any(value is None or not OPS[rule["op"]](value, rule["value"]) for value in values):
            return "not_reproduced"
    return "reproduced"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("notebook")
    parser.add_argument("--env", choices=ENVS, default="minimal")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--timeout", type=int, default=1800, help="seconds per cell")
    args = parser.parse_args()
    notebook = ROOT / args.notebook
    validation = LASTLAB / "validation"
    validation.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        os.environ["LASTLAB_SMOKE"] = "1"  # the kernel inherits it
        nb, failed, report = execute(notebook, args.timeout)
        nbformat.write(nb, validation / f"{notebook.stem}.smoke.ipynb")
        (validation / f"{notebook.stem}.smoke.json").write_text(json.dumps(report, indent=1))
        print(f"smoke run: {report['wall_seconds']} s, kernel peak {report['kernel_peak_rss_mib']} MiB")
        print(f"first failing cell: {failed or 'none'}")
        sys.exit(1 if failed else 0)

    results_name, rules_field, verdicts_name = ENVS[args.env]
    (ROOT / results_name).unlink(missing_ok=True)
    nb, failed, report = execute(notebook, args.timeout)
    nbformat.write(nb, notebook)
    results = json.loads((ROOT / results_name).read_text()) if (ROOT / results_name).exists() else {}
    claims = json.loads((LASTLAB / "claims.json").read_text())
    verdicts = {claim["id"]: grade(claim, rules_field, results) for claim in claims}
    (LASTLAB / verdicts_name).write_text(json.dumps(verdicts, indent=1))
    report["verdicts"] = verdicts
    (validation / f"{notebook.stem}.json").write_text(json.dumps(report, indent=1))

    for claim_id, verdict in verdicts.items():
        print(f"{claim_id}: {verdict}")
    print(f"{report['wall_seconds']} s, kernel peak {report['kernel_peak_rss_mib']} MiB")
    print(f"first failing cell: {failed or 'none'}")
    graded = [verdict for verdict in verdicts.values() if verdict != "needs_full_scale"]
    sys.exit(0 if failed is None and all(verdict == "reproduced" for verdict in graded) else 1)


if __name__ == "__main__":
    main()
