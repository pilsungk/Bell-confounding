#!/usr/bin/env python
"""CHSH (Exp 2) run script for IBM Quantum processors.

Builds the pre-registered circuit set, selects a qubit pair from
calibration data only, runs R rounds (one job per round, circuit order
randomized per round) and stores per-shot bits together with the
metadata needed to reproduce the analysis.

Modes
-----
ideal : qiskit StatevectorSampler, no noise. Consistency check of the
        circuits and the analysis against theory values.
fake  : qiskit-ibm-runtime fake backend with its noise model (local
        testing mode). Passes the whole pipeline without QPU time.
ibm   : real backend through Qiskit Runtime, session mode.

Circuits (qubit 0 = A, qubit 1 = B)
-----------------------------------
Measurement angles: a = 0, a' = pi/4, b = pi/8, b' = -pi/8.
Basis change: ry(-2 * angle) before a Z measurement, so the measured
observable is cos(2 angle) Z + sin(2 angle) X.
S = E(a,b) + E(a,b') + E(a',b) - E(a',b') for every state.

States: phi_plus (H + CX), prod_00, prod_11, prod_0plus, and the
positive control for the selectivity gate (prod_00 with ry(0.2) on A
only when B uses b'). Four readout-calibration circuits are added for
diagnostics.

No error mitigation, twirling or dynamical decoupling is used.

Rules enforced here (plan record, addenda A1 and A2)
----------------------------------------------------
- The size of every session (rounds and shots) is the one fixed by
  addendum A2.
- A hardware run needs committed, unmodified scripts; the only
  exception is a pilot no larger than the planned pilot.
- A job is never submitted twice. After a submission error the server
  is asked for a job with the tags of that round; exactly one is
  adopted, none or several stop the submission of further rounds.
- After the session the server's job list is compared with the
  manifest.
- A replication session needs --reference-run (the primary session
  first, then every earlier replication session) and --kind; the
  scripts and the plan must have the hashes of the primary session,
  and the qubit pair follows from the plan.
- A session that stored fewer than 80 percent of its rounds is void and
  may be rerun once (--rerun-of).

Examples
--------
  python chsh_ibm_run.py --mode ideal --role primary --out runs/ideal
  python chsh_ibm_run.py --mode fake --backend FakeBoston \
      --role primary --rounds 10 --out runs/fake_boston
  python chsh_ibm_run.py --mode ibm --backend ibm_boston --role pilot \
      --session-index 9 --out runs/P0 --confirm
  python chsh_ibm_run.py --mode ibm --backend ibm_boston --role primary \
      --session-index 0 --out runs/A1 --confirm
  python chsh_ibm_run.py --mode ibm --backend ibm_boston --role replication \
      --kind pair --reference-run runs/A1 --session-index 1 --out runs/A2 --confirm
  python chsh_ibm_run.py --fetch --out runs/A1
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, qpy
from qiskit.transpiler import generate_preset_pass_manager

SCHEMA = "chsh_ibm_run_manifest_v2"
DEFAULT_SEED = 20261128

ANGLES = {
    "a": 0.0,
    "a_prime": math.pi / 4,
    "b": math.pi / 8,
    "b_prime": -math.pi / 8,
}

# (setting label, Alice angle name, Bob angle name)
SETTINGS = (
    ("ab", "a", "b"),
    ("ab_prime", "a", "b_prime"),
    ("a_prime_b", "a_prime", "b"),
    ("a_prime_b_prime", "a_prime", "b_prime"),
)

STATES = ("phi_plus", "prod_00", "prod_11", "prod_0plus")
POS_CONTROL = "pos_control"
POS_CONTROL_THETA = 0.2
CAL_STATES = ("cal_00", "cal_01", "cal_10", "cal_11")  # A bit, B bit

# Pre-registered size per role (rounds, shots per circuit per round).
# Addendum A2 reduced the primary session from 30 x 4000 to 15 x 2000 and
# the replication sessions from 10 x 2000 to 10 x 1000.
PLAN = {
    "pilot": {"rounds": 3, "shots": 1000, "pos_control": True},
    "primary": {"rounds": 15, "shots": 2000, "pos_control": True},
    "replication": {"rounds": 10, "shots": 1000, "pos_control": False},
}

# Plan record and addenda implemented by these scripts (immutable
# documents in the private hub repository). The hashes are pinned so
# that every manifest states which version of the plan the run followed.
PLAN_RECORDS = (
    ("2026-11-28_1548_bell_confounding_ibm_run_plan.md",
     "5b17df5c698978cdbb6bd363af53f3dedb57acf423e4967005073d9edee4a00b"),
    ("2026-11-29_2328_bell_confounding_ibm_run_plan_addendum_A1.md",
     "e0eda42517b3f6d96bb08797764c402d483e84732d523fc0a4fa46ecaa6267ee"),
    ("2026-12-06_2022_bell_confounding_ibm_run_plan_addendum_A2.md",
     "cf5a28d01a0b89f5c87d5008fb4d341a981fb889e45b1c5899736a2cb6278f11"),
)

TWO_QUBIT_GATES = ("cz", "ecr", "cx", "rzz")
SCRIPT_FILES = ("chsh_ibm_run.py", "chsh_ibm_analyze.py", "selectivity_gate.py")

# A session is void when stored rounds < 4/5 of planned rounds (integers
# on purpose: 0.8 * 30 is not exactly 24 in floating point).
VALID_NUM, VALID_DEN = 4, 5

PILOT_RATIO_MAX = 1.2          # pilot rule of the plan, section 4.5
LOOKUP_ATTEMPTS = 6            # tag lookups after a submission error
LOOKUP_WAIT_S = 10.0
USAGE_ATTEMPTS = 20            # polls for the final job usage
USAGE_WAIT_S = 15.0

FINISHED = ("COMPLETED", "COMPLETED_WITH_FAILURES")
TERMINAL_ROUND = ("DONE", "JOB_FAILED", "NOT_SUBMITTED")
UNRESOLVED_ROUND = ("SUBMITTING", "SUBMISSION_UNCERTAIN", "SUBMISSION_DUPLICATE")


class RuleError(Exception):
    """The requested session would break a rule of the plan."""


# ----------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------
def stamps() -> dict:
    utc = dt.datetime.now(dt.timezone.utc)
    kst = utc.astimezone(dt.timezone(dt.timedelta(hours=9)))
    return {
        "utc": utc.isoformat(timespec="seconds"),
        "kst": kst.isoformat(timespec="seconds"),
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="ascii") as fh:
        json.dump(obj, fh, indent=2, default=str, ensure_ascii=True)
        fh.write("\n")
    os.replace(tmp, path)


def read_json(path: Path):
    with open(path, encoding="ascii") as fh:
        return json.load(fh)


def package_versions() -> dict:
    out = {"python": platform.python_version()}
    for name in ("qiskit", "qiskit-ibm-runtime", "qiskit-aer", "numpy", "scipy"):
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def script_freeze_info() -> dict:
    """sha256 of the three scripts and the git state of their folder."""
    here = Path(__file__).resolve().parent
    info = {"files": {}, "git_commit": None, "git_dirty_scripts": None}
    for name in SCRIPT_FILES:
        path = here / name
        info["files"][name] = sha256_file(path) if path.exists() else None
    try:
        head = subprocess.run(
            ["git", "-C", str(here), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(here), "status", "--porcelain", "--", *SCRIPT_FILES],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        info["git_commit"] = head
        info["git_dirty_scripts"] = bool(dirty)
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass
    # One digest for the three files. It is the freeze criterion compared
    # across sessions (the git commit changes when run data are committed)
    # and its first characters go into the IBM job tags.
    parts = [f"{name}:{info['files'][name]}" for name in SCRIPT_FILES]
    info["digest"] = hashlib.sha256("\n".join(parts).encode("ascii")).hexdigest()
    return info


def plan_record_info() -> dict:
    """Pinned plan documents; checked against the files when on disk."""
    here = Path(__file__).resolve().parent
    records = []
    for name, digest in PLAN_RECORDS:
        rec = {"file": name, "sha256": digest, "verified": None}
        for base in (here, *here.parents[:3]):
            path = base / "docs" / "investigations" / name
            if path.exists():
                rec["verified"] = sha256_file(path) == digest
                break
        records.append(rec)
    joined = "\n".join(f"{r['file']}:{r['sha256']}" for r in records)
    return {
        "records": records,
        "digest": hashlib.sha256(joined.encode("ascii")).hexdigest(),
    }


def safe_call(fn):
    try:
        return fn()
    except Exception as exc:  # metadata only; never fatal
        return {"unavailable": repr(exc)}


def dump_options(options) -> dict:
    for attr in ("model_dump", "dict"):
        if hasattr(options, attr):
            try:
                return json.loads(json.dumps(getattr(options, attr)(), default=str))
            except Exception:
                continue
    return {"repr": repr(options)}


def parse_time(text):
    try:
        return dt.datetime.fromisoformat(str(text))
    except (TypeError, ValueError):
        return None


# ----------------------------------------------------------------------
# circuits
# ----------------------------------------------------------------------
def build_circuit(state: str, setting) -> QuantumCircuit:
    """One circuit. setting is a SETTINGS entry, or None for calibration."""
    qr = QuantumRegister(2, "q")
    ca = ClassicalRegister(1, "ca")
    cb = ClassicalRegister(1, "cb")
    label = state if setting is None else f"{state}__{setting[0]}"
    qc = QuantumCircuit(qr, ca, cb, name=label)

    # state preparation
    if state == "phi_plus":
        qc.h(0)
        qc.cx(0, 1)
    elif state == "prod_00":
        pass
    elif state == "prod_11":
        qc.x(0)
        qc.x(1)
    elif state == "prod_0plus":
        qc.h(1)
    elif state == POS_CONTROL:
        # deliberate signaling: A's preparation depends on B's setting
        if setting[2] == "b_prime":
            qc.ry(POS_CONTROL_THETA, 0)
    elif state in CAL_STATES:
        if state[4] == "1":
            qc.x(0)
        if state[5] == "1":
            qc.x(1)
    else:
        raise ValueError(f"unknown state {state}")

    # The barrier keeps the preparation identical for all four settings;
    # only the basis change after it differs.
    qc.barrier(0, 1)

    if setting is not None:
        qc.ry(-2.0 * ANGLES[setting[1]], 0)
        qc.ry(-2.0 * ANGLES[setting[2]], 1)

    qc.measure(0, ca[0])
    qc.measure(1, cb[0])
    qc.metadata = {
        "label": label,
        "state": state,
        "setting": None if setting is None else setting[0],
    }
    return qc


def build_logical_circuits(include_pos_control: bool) -> list:
    """Canonical circuit order: states x settings, control, calibration."""
    circuits = []
    states = list(STATES) + ([POS_CONTROL] if include_pos_control else [])
    for state in states:
        for setting in SETTINGS:
            circuits.append(build_circuit(state, setting))
    for state in CAL_STATES:
        circuits.append(build_circuit(state, None))
    return circuits


# ----------------------------------------------------------------------
# qubit pair selection (calibration data only)
# ----------------------------------------------------------------------
def _usable(value) -> bool:
    return value is not None and math.isfinite(value) and 0.0 < value < 0.5


def rank_pairs(target) -> tuple[str, list]:
    """All coupled pairs sorted by 2q error + readout error of both qubits."""
    names = [n for n in TWO_QUBIT_GATES if n in target.operation_names]
    if not names:
        raise RuntimeError("no known two-qubit gate in the backend target")
    gate = names[0]
    by_pair: dict = {}
    for qargs, props in target[gate].items():
        if qargs is None or len(qargs) != 2:
            continue
        key = tuple(sorted(qargs))
        by_pair.setdefault(key, []).append(None if props is None else props.error)

    def readout(q):
        props = target["measure"].get((q,))
        return None if props is None else props.error

    rows = []
    for (i, j), errors in by_pair.items():
        ro_i, ro_j = readout(i), readout(j)
        if not all(_usable(v) for v in errors + [ro_i, ro_j]):
            continue
        e2 = max(errors)
        rows.append({
            "qubits": [i, j],
            "error_2q": e2,
            "readout_a": ro_i,
            "readout_b": ro_j,
            "score": e2 + ro_i + ro_j,
        })
    rows.sort(key=lambda r: (r["score"], r["qubits"][0], r["qubits"][1]))
    return gate, rows


def disjoint_ranking(rows: list) -> list:
    """Greedy list of mutually disjoint pairs in score order."""
    used: set = set()
    out = []
    for row in rows:
        if used.isdisjoint(row["qubits"]):
            out.append(row)
            used.update(row["qubits"])
    return out


# ----------------------------------------------------------------------
# transpilation
# ----------------------------------------------------------------------
def transpile_circuits(circuits: list, backend, pair: list, seed: int) -> list:
    pm = generate_preset_pass_manager(
        optimization_level=1,
        backend=backend,
        initial_layout=list(pair),
        seed_transpiler=seed,
    )
    return [pm.run(c) for c in circuits]


def check_isa(logical: list, isa: list, pair: list) -> list:
    """Each ISA circuit must touch only the chosen pair and contain the
    expected number of two-qubit gates (1 for phi_plus, 0 otherwise)."""
    report = []
    for src, circ in zip(logical, isa):
        touched: set = set()
        n2q = 0
        for inst in circ.data:
            idx = [circ.find_bit(q).index for q in inst.qubits]
            touched.update(idx)
            if inst.operation.name in TWO_QUBIT_GATES:
                n2q += 1
        expected = 1 if src.metadata["state"] == "phi_plus" else 0
        if not touched <= set(pair):
            raise RuntimeError(f"{src.name}: touches qubits {sorted(touched)}")
        if n2q != expected:
            raise RuntimeError(f"{src.name}: {n2q} two-qubit gates, expected {expected}")
        report.append({
            "label": src.metadata["label"],
            "ops": {k: int(v) for k, v in circ.count_ops().items()},
            "depth": int(circ.depth()),
        })
    return report


# ----------------------------------------------------------------------
# rules between sessions (plan section 4, addendum A1)
# ----------------------------------------------------------------------
def read_run(path: str) -> dict:
    """Manifest and stored pair list of an earlier run directory."""
    run_dir = Path(path)
    manifest = read_json(run_dir / "manifest.json")
    out = {
        "name": run_dir.name,
        "manifest": manifest,
        "manifest_sha256": sha256_file(run_dir / "manifest.json"),
        "disjoint": [],
    }
    selection = run_dir / "pair_selection.json"
    if selection.exists():
        out["disjoint"] = [list(r["qubits"])
                           for r in read_json(selection).get("disjoint_top10", [])]
    return out


def stored_rounds(manifest: dict) -> int:
    return sum(1 for e in manifest.get("rounds", []) if e.get("status") == "DONE")


def is_finished(manifest: dict) -> bool:
    return manifest.get("status") in FINISHED


def is_valid(manifest: dict) -> bool:
    """80 percent rule of addendum A1."""
    return stored_rounds(manifest) * VALID_DEN >= manifest["plan"]["rounds"] * VALID_NUM


def decide_pair(current: dict, refs: list, rerun) -> dict:
    """Check the rules between sessions and return the qubit pair.

    current: role, kind, backend, session_index, scripts_digest,
        plan_digest, calibration_last_update, today_kst, usable (set of
        pair tuples usable now), disjoint (current greedy list),
        pair_arg, pair_rank.
    refs: earlier sessions (read_run), the primary session first.
    rerun: the void session this run repeats (read_run), or None.

    Raises RuleError; nothing has been written or submitted at that
    point. Returns {"pair", "how", "checks"}.
    """
    role, kind = current["role"], current["kind"]
    checks: list = []

    def usable(pair) -> bool:
        return tuple(sorted(pair)) in current["usable"]

    void_pair = None
    if rerun is not None:
        man = rerun["manifest"]
        if man["role"] == "pilot":
            raise RuleError("--rerun-of: the pilot is outside the 80 percent rule")
        if not is_finished(man):
            raise RuleError("--rerun-of: that session is not finished (use --fetch first)")
        if is_valid(man):
            raise RuleError("--rerun-of: that session stored at least 80 percent of its "
                            "rounds; it is not void")
        if man.get("rerun_of"):
            raise RuleError("--rerun-of: that session is itself a rerun; one rerun only")
        if man["role"] != role or man.get("kind") != kind:
            raise RuleError("--rerun-of: role or kind differs from the void session")
        if man.get("backend", {}).get("name") != current["backend"]:
            raise RuleError("--rerun-of: the backend differs from the void session")
        if man["session_index"] == current["session_index"]:
            raise RuleError("--rerun-of: use a new --session-index (original + 10)")
        checks.append(f"rerun of {rerun['name']}: {stored_rounds(man)} of "
                      f"{man['plan']['rounds']} rounds stored, void")
        if usable(man["pair"]["physical_qubits"]):
            void_pair = sorted(man["pair"]["physical_qubits"])

    if role != "replication":
        if refs:
            raise RuleError("--reference-run applies to replication sessions only")
        if kind is not None:
            raise RuleError("--kind applies to replication sessions only")
        if void_pair is not None:
            pair, how = void_pair, "same pair as the void session"
        elif current["pair_arg"] is not None:
            if not usable(current["pair_arg"]):
                raise RuleError(f"--pair {current['pair_arg']} is not a usable coupled pair")
            pair, how = sorted(current["pair_arg"]), "explicit"
        else:
            pair = list(current["disjoint"][current["pair_rank"]])
            how = f"rank {current['pair_rank']} of the greedy disjoint list"
    else:
        if not refs:
            raise RuleError("a replication session needs --reference-run "
                            "(the primary session first)")
        if kind is None:
            raise RuleError("a replication session needs --kind (pair, device or day)")
        primary = refs[0]
        pman = primary["manifest"]
        if pman["role"] != "primary":
            raise RuleError("the first --reference-run must be the primary session")
        for ref in refs:
            if not is_finished(ref["manifest"]):
                raise RuleError(f"reference {ref['name']} is not finished")
        # freeze criterion: the hashes in force when the primary was run
        if pman["scripts"]["digest"] != current["scripts_digest"]:
            raise RuleError("the scripts differ from those of the primary session; "
                            "replication sessions use the code frozen at the primary")
        if pman["plan_record"]["digest"] != current["plan_digest"]:
            raise RuleError("the plan hashes differ from those of the primary session")
        checks.append(f"scripts and plan hashes equal to {primary['name']}")
        if not is_valid(pman):
            checks.append(f"NOTE: {primary['name']} is below 80 percent; it must be "
                          "the session of record under addendum A1")
        p_backend = pman["backend"]["name"]
        p_pair = sorted(pman["pair"]["physical_qubits"])

        if kind == "pair":
            if current["backend"] != p_backend:
                raise RuleError("kind pair: the backend must be that of the primary")
            others = [r for r in refs
                      if rerun is None or r["manifest_sha256"] != rerun["manifest_sha256"]]
            used = set()
            for ref in others:
                if ref["manifest"]["backend"]["name"] == current["backend"]:
                    used.update(ref["manifest"]["pair"]["physical_qubits"])
            if void_pair is not None and used.isdisjoint(void_pair):
                pair, how = void_pair, "same pair as the void session"
            else:
                free = [p for p in primary["disjoint"]
                        if used.isdisjoint(p) and usable(p)]
                if not free:
                    raise RuleError("no unused usable pair is left in the list stored "
                                    "by the primary session")
                pair = sorted(free[0])
                how = (f"first unused usable pair of the list stored by {primary['name']} "
                       f"(its rank {primary['disjoint'].index(free[0])})")
        elif kind == "device":
            if current["backend"] == p_backend:
                raise RuleError("kind device: the backend must differ from the primary")
            if void_pair is not None:
                pair, how = void_pair, "same pair as the void session"
            else:
                pair = list(current["disjoint"][0])
                how = "rank 0 of the greedy disjoint list of this device"
        elif kind == "day":
            if current["backend"] != p_backend:
                raise RuleError("kind day: the backend must be that of the primary")
            if not usable(p_pair):
                raise RuleError("kind day: the pair of the primary session is not usable "
                                "now; this session cannot run")
            pair, how = p_pair, f"same pair as {primary['name']}"
            p_day = str(pman.get("started", {}).get("kst", ""))[:10]
            if not p_day or p_day == current["today_kst"]:
                raise RuleError(f"kind day: today (KST {current['today_kst']}) must differ "
                                f"from the day of the primary session ({p_day})")
            t_now = parse_time(current["calibration_last_update"])
            t_ref = parse_time(pman["backend"].get("calibration_last_update"))
            if t_now is None or t_ref is None:
                raise RuleError("kind day: calibration times cannot be compared")
            if not t_now > t_ref:
                raise RuleError("kind day: the backend has not been recalibrated since "
                                "the primary session")
            checks.append(f"KST day {current['today_kst']} differs from {p_day}; "
                          f"calibration {t_now.isoformat()} is later than {t_ref.isoformat()}")
        else:
            raise RuleError(f"unknown kind {kind}")

    if current["pair_arg"] is not None and sorted(current["pair_arg"]) != pair:
        raise RuleError(f"--pair {current['pair_arg']} differs from the pair "
                        f"required by the plan {pair}")

    checks.append(f"pair {pair}: {how}")
    return {"pair": pair, "how": how, "checks": checks}


# ----------------------------------------------------------------------
# execution
# ----------------------------------------------------------------------
def round_order(n_circuits: int, seed: int, session_index: int, r: int) -> list:
    rng = np.random.default_rng([seed, session_index, r])
    return [int(i) for i in rng.permutation(n_circuits)]


def extract_bits(pub_result) -> tuple:
    data = pub_result.data
    if data.ca.num_bits != 1 or data.cb.num_bits != 1:
        raise RuntimeError("unexpected classical register width")
    a = np.asarray(data.ca.array).reshape(-1).astype(np.uint8)
    b = np.asarray(data.cb.array).reshape(-1).astype(np.uint8)
    if a.max(initial=0) > 1 or b.max(initial=0) > 1:
        raise RuntimeError("non-binary outcome value")
    return a, b


def job_tags(manifest: dict, r: int) -> list:
    """Tags stored by IBM with the job: role, session, round, run id, and
    the hashes of the code and of the plan the run follows."""
    tags = [
        "chsh-exp2",
        manifest["role"],
        f"s{manifest['session_index']}",
        f"r{r:03d}",
        "run-" + manifest["run_uid"],
        "code-" + manifest["scripts"]["digest"][:12],
        "plan-" + manifest["plan_record"]["digest"][:12],
    ]
    commit = manifest["scripts"].get("git_commit")
    if commit:
        tags.append("git-" + commit[:10])
    return tags


def lookup_tags(manifest: dict, r: int) -> list:
    """The two tags that identify one round of one run on the server."""
    return ["run-" + manifest["run_uid"], f"r{r:03d}"]


def tag_list(job) -> list:
    tags = getattr(job, "tags", None)
    if callable(tags):
        tags = tags()
    return list(tags or [])


def find_jobs(service, tags: list, session_id, attempts=None, wait_s=None,
              sleep=None) -> tuple:
    """Jobs on the server that carry all the given tags.

    Asks up to `attempts` times, because a job accepted a moment ago may
    not be listed yet. Returns (jobs, last error or None)."""
    attempts = LOOKUP_ATTEMPTS if attempts is None else attempts
    wait_s = LOOKUP_WAIT_S if wait_s is None else wait_s
    sleep = time.sleep if sleep is None else sleep
    error = None
    for attempt in range(attempts):
        try:
            jobs = list(service.jobs(job_tags=list(tags), session_id=session_id, limit=None))
            error = None
            if jobs:
                return jobs, None
        except Exception as exc:
            error = repr(exc)
        if attempt + 1 < attempts:
            sleep(wait_s)
    return [], error


def submit_round(sampler, pubs: list, shots: int, lookup) -> tuple:
    """Submit one job, never twice.

    If the call fails the job may still have been accepted, so nothing
    is resubmitted: `lookup()` asks the server for jobs with the tags of
    this round. Exactly one job is adopted; none or several leave the
    round unresolved and the caller stops submitting.

    Returns (job or None, status, info) with status SUBMITTED, ADOPTED,
    SUBMISSION_UNCERTAIN or SUBMISSION_DUPLICATE.
    """
    try:
        return sampler.run(pubs, shots=shots), "SUBMITTED", {}
    except Exception as exc:
        info = {"submit_error": repr(exc)}
    jobs, error = lookup()
    info["lookup_error"] = error
    info["lookup_job_ids"] = [safe_call(j.job_id) for j in jobs]
    if len(jobs) == 1:
        return jobs[0], "ADOPTED", info
    if not jobs:
        return None, "SUBMISSION_UNCERTAIN", info
    return None, "SUBMISSION_DUPLICATE", info


def classify_failure(job) -> tuple:
    """Why did job.result() fail: the job itself, or only the retrieval?"""
    if not hasattr(job, "status"):
        return "JOB_FAILED", None            # local jobs: nothing to retrieve later
    try:
        status = str(job.status())
    except Exception:
        return "COLLECT_FAILED", None
    upper = status.upper()
    if "ERROR" in upper or "CANCEL" in upper or "FAIL" in upper:
        return "JOB_FAILED", status
    return "COLLECT_FAILED", status


def job_calibration(run_dir: Path, manifest: dict, entry: dict, job) -> None:
    """Calibration data in force when the job ran (hardware only)."""
    props = job.properties()
    if props is None:
        return
    pair = manifest["pair"]["physical_qubits"]
    gate = manifest["pair"]["two_qubit_gate"]
    last = str(getattr(props, "last_update_date", None))
    info = {
        "last_update": last,
        "error_2q": safe_call(lambda: props.gate_error(gate, pair)),
        "readout_a": safe_call(lambda: props.readout_error(pair[0])),
        "readout_b": safe_call(lambda: props.readout_error(pair[1])),
    }
    if last != manifest["backend"]["calibration_last_update"]:
        name = f"calibration_round_{entry['round']:03d}.json"
        write_json(run_dir / name, props.to_dict())
        info["snapshot"] = name
        info["snapshot_sha256"] = sha256_file(run_dir / name)
    entry["calibration_at_job"] = info


def collect(run_dir: Path, manifest: dict, entry: dict, job) -> None:
    """Wait for one job, store its per-shot bits, update the manifest."""
    labels = manifest["circuits"]["labels"]
    shots = manifest["plan"]["shots"]
    entry["collected"] = stamps()
    try:
        result = job.result()
    except Exception as exc:
        entry["status"], entry["server_status"] = classify_failure(job)
        entry["error"] = repr(exc)
        write_json(run_dir / "manifest.json", manifest)
        print(f"  round {entry['round']:3d}: {entry['status']}")
        return
    try:
        order = entry["order"]
        a_rows, b_rows = [], []
        for k in range(len(order)):
            a, b = extract_bits(result[k])
            if a.size != shots or b.size != shots:
                raise RuntimeError(
                    f"circuit {labels[order[k]]}: {a.size} shots, expected {shots}")
            a_rows.append(a)
            b_rows.append(b)
        name = f"round_{entry['round']:03d}.npz"
        np.savez_compressed(
            run_dir / name,
            labels=np.array([labels[i] for i in order]),
            a=np.stack(a_rows),
            b=np.stack(b_rows),
        )
        entry["file"] = name
        entry["sha256"] = sha256_file(run_dir / name)
        entry["status"] = "DONE"
        entry.pop("error", None)
    except Exception as exc:
        entry["status"] = "JOB_FAILED"
        entry["error"] = "result retrieved but not usable: " + repr(exc)
    if entry["status"] == "DONE" and manifest["mode"] == "ibm":
        if hasattr(job, "metrics"):
            entry["metrics"] = safe_call(job.metrics)
        try:
            job_calibration(run_dir, manifest, entry, job)
        except Exception as exc:  # metadata only; never fatal
            entry["calibration_at_job"] = {"unavailable": repr(exc)}
    write_json(run_dir / "manifest.json", manifest)
    print(f"  round {entry['round']:3d}: {entry['status']}")


def finalize_usage(manifest: dict, get_job, attempts=None, wait_s=None,
                   sleep=None) -> int:
    """Job usage once the server has finished computing it.

    job.usage() is 0 until then. Polls for a limited time; jobs that are
    still not final are marked so. Returns the number still not final."""
    attempts = USAGE_ATTEMPTS if attempts is None else attempts
    wait_s = USAGE_WAIT_S if wait_s is None else wait_s
    sleep = time.sleep if sleep is None else sleep
    todo = [e for e in manifest["rounds"]
            if e.get("status") == "DONE" and isinstance(e.get("job_id"), str)
            and not e.get("usage_final")]
    for attempt in range(attempts):
        still = []
        for entry in todo:
            try:
                value = get_job(entry).usage()
            except Exception:
                value = None
            number = isinstance(value, (int, float)) and not isinstance(value, bool)
            entry["usage_seconds"] = float(value) if number else None
            entry["usage_final"] = bool(number and value > 0)
            if not entry["usage_final"]:
                still.append(entry)
        todo = still
        if not todo:
            break
        if attempt + 1 < attempts:
            sleep(wait_s)
    return len(todo)


def reconcile(manifest: dict, service) -> dict:
    """Compare the server's job list of the session with the manifest.

    Rounds whose submission was unresolved are settled from the server's
    own list: no job with the tags of the round means not submitted, one
    job is adopted, several stay unresolved. Jobs on the server that the
    manifest does not know are reported; they are not analyzed."""
    out: dict = {"performed": stamps(), "ok": None}
    session_id = manifest.get("session", {}).get("session_id")
    try:
        jobs = list(service.jobs(session_id=session_id, limit=None))
        server = {j.job_id(): tag_list(j) for j in jobs}
    except Exception as exc:
        out["error"] = repr(exc)
        return out
    known = {e["job_id"] for e in manifest["rounds"] if isinstance(e.get("job_id"), str)}
    for entry in manifest["rounds"]:
        if entry.get("status") not in UNRESOLVED_ROUND:
            continue
        want = set(lookup_tags(manifest, entry["round"]))
        found = sorted(j for j, tags in server.items() if want <= set(tags) and j not in known)
        if not found:
            entry["status"] = "NOT_SUBMITTED"
            entry["resolved_by"] = "no job with the tags of this round in the session job list"
        elif len(found) == 1:
            entry["job_id"] = found[0]
            entry["status"] = "SUBMITTED"
            entry["resolved_by"] = "the one job with the tags of this round in the session job list"
            known.add(found[0])
        else:
            entry["status"] = "SUBMISSION_DUPLICATE"
            entry["duplicate_job_ids"] = found
    claimed = set(known)
    for entry in manifest["rounds"]:
        claimed.update(entry.get("duplicate_job_ids", []))
    out["server_job_count"] = len(server)
    out["unlisted_job_ids"] = sorted(set(server) - claimed)   # on the server, not in the manifest
    out["missing_job_ids"] = sorted(known - set(server))      # in the manifest, not on the server
    out["ok"] = not out["unlisted_job_ids"] and not out["missing_job_ids"]
    return out


def resolve_duplicates(manifest: dict, service) -> None:
    """Explicit human decision (--resolve-duplicates earliest): the job
    created first is the record of the round. Recorded as a deviation."""
    for entry in manifest["rounds"]:
        if entry.get("status") != "SUBMISSION_DUPLICATE":
            continue
        ids = entry.get("duplicate_job_ids", [])
        dated = []
        for job_id in ids:
            created = service.job(job_id).creation_date
            dated.append((created, job_id))
        dated.sort()
        entry["job_id"] = dated[0][1]
        entry["status"] = "SUBMITTED"
        entry["resolved_by"] = "earliest creation date among duplicate jobs (explicit decision)"
        manifest["deviation_from_plan"].setdefault("duplicate_resolution", []).append(
            {"round": entry["round"], "kept": dated[0][1],
             "not_analyzed": [j for _, j in dated[1:]]})


def configure_sampler(sampler, shots: int) -> None:
    """Everything that could alter raw counts is switched off explicitly."""
    opts = sampler.options
    opts.default_shots = shots
    opts.dynamical_decoupling.enable = False
    opts.twirling.enable_gates = False
    opts.twirling.enable_measure = False
    opts.execution.init_qubits = True
    opts.execution.meas_type = "classified"


def run_ideal(run_dir, manifest, circuits, args) -> None:
    from qiskit.primitives import StatevectorSampler

    plan = manifest["plan"]
    for r in range(plan["rounds"]):
        order = round_order(len(circuits), args.seed, args.session_index, r)
        # A Generator, not an int: with an int seed StatevectorSampler
        # re-seeds every circuit identically, which correlates the
        # samples of the circuits in one job.
        sim_seed = [args.seed, 7, args.session_index, r]
        sampler = StatevectorSampler(seed=np.random.default_rng(sim_seed))
        job = sampler.run([(circuits[i],) for i in order], shots=plan["shots"])
        entry = {"round": r, "order": order, "job_id": None,
                 "status": "SUBMITTED", "submitted": stamps(), "sim_seed": sim_seed}
        manifest["rounds"].append(entry)
        collect(run_dir, manifest, entry, job)


class _LocalRound:
    """One round of already finished single-circuit jobs (fake mode only).

    A simulator seed fixes the random stream of every circuit in a job,
    so circuits in one seeded job are not independent. In fake mode each
    circuit is therefore run as its own job with its own seed, one at a
    time, and the results are presented as one round.
    """

    def __init__(self, pub_results: list) -> None:
        self._pub_results = pub_results

    def result(self) -> list:
        return self._pub_results

    def job_id(self):
        return None


def run_backend(run_dir, manifest, private, isa, backend, service, args) -> None:
    from qiskit_ibm_runtime import SamplerV2, Session

    plan = manifest["plan"]
    on_hardware = args.mode == "ibm"
    pending: list = []
    jobs: dict = {}
    collected: set = set()

    def collect_one(entry, job) -> None:
        collect(run_dir, manifest, entry, job)
        collected.add(entry["round"])

    with Session(backend=backend) as session:
        sampler = SamplerV2(mode=session)
        configure_sampler(sampler, plan["shots"])
        manifest["sampler_options"] = dump_options(sampler.options)
        manifest["session"] = {"session_id": session.session_id}
        for r in range(plan["rounds"]):
            # keep at most max_pending jobs outstanding; store finished
            # rounds as soon as they are available
            while len(pending) >= args.max_pending:
                collect_one(*pending.pop(0))
            order = round_order(len(isa), args.seed, args.session_index, r)
            entry = {"round": r, "order": order}
            if not on_hardware:
                seeds = [int(x) for x in np.random.default_rng(
                    [args.seed, 7, args.session_index, r]).integers(2**31, size=len(order))]
                pub_results = []
                for i, sim_seed in zip(order, seeds):
                    sampler.options.simulator.seed_simulator = sim_seed
                    one = sampler.run([(isa[i],)], shots=plan["shots"])
                    pub_results.append(one.result()[0])
                job = _LocalRound(pub_results)
                entry.update({"sim_seeds": seeds, "job_id": None,
                              "status": "SUBMITTED", "submitted": stamps()})
                manifest["rounds"].append(entry)
            else:
                # the tags are on disk before the job is submitted
                entry["job_tags"] = job_tags(manifest, r)
                entry["status"] = "SUBMITTING"
                entry["submitting"] = stamps()
                manifest["rounds"].append(entry)
                write_json(run_dir / "manifest.json", manifest)
                sampler.options.environment.job_tags = entry["job_tags"]
                job, status, info = submit_round(
                    sampler, [(isa[i],) for i in order], plan["shots"],
                    lambda r=r: find_jobs(service, lookup_tags(manifest, r),
                                          session.session_id))
                entry.update(info)
                if job is None:
                    entry["status"] = status
                    write_json(run_dir / "manifest.json", manifest)
                    print(f"  round {r:3d}: {status}; no further rounds are submitted")
                    break
                entry["job_id"] = safe_call(job.job_id)
                entry["status"] = "SUBMITTED"
                entry["adopted_after_submit_error"] = status == "ADOPTED"
                entry["submitted"] = stamps()
                if args.role == "pilot":
                    # how quickly does a new job show up in a tag lookup?
                    t0 = time.time()
                    seen, error = find_jobs(service, lookup_tags(manifest, r),
                                            session.session_id)
                    entry["lookup_selfcheck"] = {
                        "jobs_found": len(seen), "seconds": round(time.time() - t0, 2),
                        "error": error}
            write_json(run_dir / "manifest.json", manifest)
            pending.append((entry, job))
            jobs[r] = job
    # The session is closed here: it accepts no new jobs, queued jobs
    # still run. Closing early avoids paying for idle session time.
    for entry, job in pending:
        collect_one(entry, job)

    if on_hardware:
        manifest["session"]["reconciliation"] = reconcile(manifest, service)
        for entry in manifest["rounds"]:
            # jobs adopted from the server's list at reconciliation
            if entry.get("status") == "SUBMITTED" and entry["round"] not in collected:
                jobs[entry["round"]] = service.job(entry["job_id"])
                collect_one(entry, jobs[entry["round"]])
        finalize_usage(manifest, lambda e: jobs[e["round"]])
        manifest["session"]["usage_seconds"] = safe_call(session.usage)
        private["session_details"] = safe_call(session.details)


def load_backend(args) -> tuple:
    """(backend, service): (None, None) for ideal mode, a fake backend
    without service, or the real IBM backend with its service."""
    if args.mode == "ideal":
        return None, None
    if args.mode == "fake":
        from qiskit_ibm_runtime import fake_provider
        return getattr(fake_provider, args.backend)(), None
    from qiskit_ibm_runtime import QiskitRuntimeService
    service = QiskitRuntimeService(instance=args.instance) if args.instance \
        else QiskitRuntimeService()
    return service.backend(args.backend), service


# ----------------------------------------------------------------------
# closing a run
# ----------------------------------------------------------------------
def session_status(manifest: dict) -> str:
    """COMPLETED, COMPLETED_WITH_FAILURES or INCOMPLETE (addendum A1, 2.2)."""
    planned = manifest["plan"]["rounds"]
    by_round = {e["round"]: e.get("status") for e in manifest["rounds"]}
    statuses = [by_round.get(r) for r in range(planned)]
    if manifest["mode"] == "ibm":
        rec = manifest.get("session", {}).get("reconciliation")
        if rec is None or rec.get("ok") is None:
            return "INCOMPLETE"          # the server's job list was not compared yet
    if all(s == "DONE" for s in statuses):
        return "COMPLETED"
    if all(s in TERMINAL_ROUND for s in statuses):
        return "COMPLETED_WITH_FAILURES"
    return "INCOMPLETE"


def validity(manifest: dict) -> dict:
    planned = manifest["plan"]["rounds"]
    stored = stored_rounds(manifest)
    applies = manifest["role"] != "pilot"
    return {
        "planned_rounds": planned,
        "stored_rounds": stored,
        "fraction": stored / planned,
        "threshold": f"{VALID_NUM}/{VALID_DEN}",
        "rule_applies": applies,
        "valid": is_valid(manifest) if applies else None,
    }


def pilot_rule(ratio: float) -> dict:
    """Plan section 4.5: shots of the later sessions after the pilot."""
    out = {"ratio": ratio, "threshold": PILOT_RATIO_MAX, "reduce": ratio > PILOT_RATIO_MAX,
           "shots": {}}
    for role in ("primary", "replication"):
        shots = PLAN[role]["shots"]
        if out["reduce"]:
            shots = int(math.floor(shots / ratio / 100.0)) * 100
        out["shots"][role] = shots
    return out


def finish(run_dir: Path, manifest: dict) -> None:
    planned = manifest["plan"]["rounds"]
    have = {e["round"] for e in manifest["rounds"]}
    for r in range(planned):
        if r not in have:
            manifest["rounds"].append({"round": r, "status": "NOT_SUBMITTED",
                                       "error": "not reached"})
    manifest["rounds"].sort(key=lambda e: e["round"])
    counts: dict = {}
    for entry in manifest["rounds"]:
        counts[entry["status"]] = counts.get(entry["status"], 0) + 1
    manifest["round_counts"] = counts
    manifest["status"] = session_status(manifest)
    manifest["validity"] = validity(manifest)
    manifest["finished"] = stamps()

    hardware = [e for e in manifest["rounds"]
                if e["status"] == "DONE" and isinstance(e.get("job_id"), str)]
    if hardware:
        final = all(e.get("usage_final") for e in hardware)
        total = float(sum(e["usage_seconds"] for e in hardware)) if final else None
        estimate = manifest["estimate"]["seconds_per_round"] * len(hardware)
        manifest["usage"] = {
            "jobs_all_final": final,
            "jobs_total_seconds": total,
            "estimate_seconds_for_stored_rounds": estimate,
            "ratio": None if total is None else total / estimate,
            "session_seconds": manifest.get("session", {}).get("usage_seconds"),
            "note": "billing follows the session usage, not the sum over jobs",
        }
        if manifest["role"] == "pilot" and final and len(hardware) == planned:
            manifest["pilot_rule"] = pilot_rule(total / estimate)
    write_json(run_dir / "manifest.json", manifest)

    v = manifest["validity"]
    print(f"status: {manifest['status']}  rounds stored {v['stored_rounds']}/{planned}  {counts}")
    if v["rule_applies"] and manifest["status"] in FINISHED and not v["valid"]:
        print("VOID under the 80 percent rule: rerun once with --rerun-of (addendum A1)")
    if manifest["status"] == "INCOMPLETE":
        print("INCOMPLETE: run --fetch on this folder before anything else")
    if hardware:
        u = manifest["usage"]
        if u["jobs_all_final"]:
            print(f"job usage {u['jobs_total_seconds']:.1f} s, estimate "
                  f"{u['estimate_seconds_for_stored_rounds']:.1f} s, ratio {u['ratio']:.3f}; "
                  f"session usage {u['session_seconds']}")
        else:
            print("job usage is not final yet: run --fetch later to complete it")
        if "pilot_rule" in manifest:
            rule = manifest["pilot_rule"]
            print(f"pilot rule: ratio {rule['ratio']:.3f} -> shots primary "
                  f"{rule['shots']['primary']}, replication {rule['shots']['replication']}")
    rec = manifest.get("session", {}).get("reconciliation")
    if rec and rec.get("ok") is False:
        print(f"job list differs from the manifest: unlisted {rec['unlisted_job_ids']}, "
              f"missing {rec['missing_job_ids']}")


def fetch(args) -> None:
    """Bring a hardware run to a finished state after an interruption:
    retrieve results, settle unresolved rounds from the server's job
    list, complete the usage figures."""
    from qiskit_ibm_runtime import QiskitRuntimeService, Session

    run_dir = Path(args.out)
    manifest = read_json(run_dir / "manifest.json")
    if manifest["mode"] != "ibm":
        raise SystemExit("--fetch applies to hardware runs")
    private_path = run_dir / "manifest_private.json"
    private = read_json(private_path) if private_path.exists() else {}
    service = QiskitRuntimeService(instance=args.instance) if args.instance \
        else QiskitRuntimeService()
    session_id = manifest.get("session", {}).get("session_id")
    session = None
    if session_id:
        try:
            session = Session.from_id(session_id=session_id, service=service)
            session.close()              # no new jobs; queued jobs still run
        except Exception as exc:
            print(f"session {session_id}: {exc!r}")

    cache: dict = {}

    def get_job(entry):
        if entry["job_id"] not in cache:
            cache[entry["job_id"]] = service.job(entry["job_id"])
        return cache[entry["job_id"]]

    def collect_open() -> None:
        for entry in manifest["rounds"]:
            if entry.get("status") in ("SUBMITTED", "COLLECT_FAILED") \
                    and isinstance(entry.get("job_id"), str):
                collect(run_dir, manifest, entry, get_job(entry))

    collect_open()
    manifest.setdefault("session", {"session_id": session_id})
    manifest["session"]["reconciliation"] = reconcile(manifest, service)
    if args.resolve_duplicates == "earliest":
        resolve_duplicates(manifest, service)
    collect_open()
    finalize_usage(manifest, get_job)
    if session is not None:
        manifest["session"]["usage_seconds"] = safe_call(session.usage)
        private["session_details"] = safe_call(session.details)
        write_json(private_path, private)
    finish(run_dir, manifest)


# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--mode", choices=("ideal", "fake", "ibm"))
    p.add_argument("--backend", help="IBM backend name, or fake class name such as FakeBoston")
    p.add_argument("--instance", default=None, help="IBM Cloud instance (CRN or name)")
    p.add_argument("--role", choices=tuple(PLAN), default="primary")
    p.add_argument("--kind", choices=("pair", "device", "day"), default=None,
                   help="replication sessions: another pair (A2, A3), another device (B1) "
                        "or another day (A1_repeat)")
    p.add_argument("--reference-run", nargs="+", default=[], metavar="DIR",
                   help="replication sessions: run folders of the primary session (first) "
                        "and of every earlier replication session")
    p.add_argument("--rerun-of", default=None, metavar="DIR",
                   help="rerun of a void session (fewer than 80 percent of its rounds stored)")
    p.add_argument("--rounds", type=int, default=None, help="override; recorded as a deviation")
    p.add_argument("--shots", type=int, default=None, help="override; recorded as a deviation")
    p.add_argument("--pair-rank", type=int, default=0,
                   help="pilot and primary: rank in the greedy list of disjoint pairs")
    p.add_argument("--pair", default=None, help="explicit physical qubits 'A,B'")
    p.add_argument("--session-index", type=int, default=0,
                   help="distinct integer per session; enters the order seed")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--max-pending", type=int, default=3)
    p.add_argument("--out", required=True)
    p.add_argument("--confirm", action="store_true",
                   help="ibm mode: actually submit (otherwise prepare only)")
    p.add_argument("--allow-unfrozen", action="store_true",
                   help="ibm mode: allow uncommitted scripts, only for a pilot "
                        "no larger than the planned pilot")
    p.add_argument("--fetch", action="store_true",
                   help="hardware runs: retrieve results, compare the job list, "
                        "complete usage figures for an existing run folder")
    p.add_argument("--resolve-duplicates", choices=("earliest",), default=None,
                   help="with --fetch: for a round with several jobs keep the job created "
                        "first (explicit decision, recorded as a deviation)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.fetch:
        fetch(args)
        return 0
    if args.mode is None:
        raise SystemExit("--mode is required")
    if args.mode != "ideal" and not args.backend:
        raise SystemExit("--backend is required for fake and ibm modes")
    if args.mode == "ideal" and (args.reference_run or args.rerun_of or args.kind):
        raise SystemExit("--kind, --reference-run and --rerun-of need a backend "
                         "(fake or ibm mode)")

    plan = dict(PLAN[args.role])
    deviation: dict = {}
    if args.rounds is not None and args.rounds != plan["rounds"]:
        deviation["rounds"] = {"plan": plan["rounds"], "used": args.rounds}
        plan["rounds"] = args.rounds
    if args.shots is not None and args.shots != plan["shots"]:
        deviation["shots"] = {"plan": plan["shots"], "used": args.shots}
        plan["shots"] = args.shots

    freeze = script_freeze_info()
    plan_record = plan_record_info()
    if args.mode == "ibm" and args.confirm:
        frozen = freeze["git_commit"] is not None and freeze["git_dirty_scripts"] is False
        # The only unfrozen hardware run is a pilot no larger than planned.
        pilot_size = (
            args.role == "pilot"
            and plan["rounds"] <= PLAN["pilot"]["rounds"]
            and plan["shots"] <= PLAN["pilot"]["shots"]
        )
        if not frozen and not (args.allow_unfrozen and pilot_size):
            raise SystemExit(
                "scripts are not committed or differ from the commit; only a "
                "pilot of at most the planned pilot size may run unfrozen "
                "(--allow-unfrozen)")
        if any(rec["verified"] is False for rec in plan_record["records"]):
            raise SystemExit("a plan document on disk differs from its pinned sha256")

    run_dir = Path(args.out)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise SystemExit(f"{run_dir} exists and is not empty")

    # Everything that can refuse the run happens before anything is
    # written: connection, pair selection, rules between sessions.
    backend, service = load_backend(args)
    pair = how = gate = rows = disjoint = props = None
    reference: dict = {"runs": [], "checks": []}
    rerun_info = None
    if backend is not None:
        props = safe_call(lambda: backend.properties())
        gate, rows = rank_pairs(backend.target)
        disjoint = disjoint_ranking(rows)
        refs = [read_run(p) for p in args.reference_run]
        rerun = read_run(args.rerun_of) if args.rerun_of else None
        pair_arg = [int(x) for x in args.pair.split(",")] if args.pair else None
        if pair_arg is not None and len(pair_arg) != 2:
            raise SystemExit("--pair needs two qubits 'A,B'")
        try:
            decision = decide_pair({
                "role": args.role,
                "kind": args.kind,
                "backend": backend.name,
                "session_index": args.session_index,
                "scripts_digest": freeze["digest"],
                "plan_digest": plan_record["digest"],
                "calibration_last_update": str(getattr(props, "last_update_date", None)),
                "today_kst": stamps()["kst"][:10],
                "usable": {tuple(r["qubits"]) for r in rows},
                "disjoint": [list(r["qubits"]) for r in disjoint],
                "pair_arg": pair_arg,
                "pair_rank": args.pair_rank,
            }, refs, rerun)
        except RuleError as exc:
            raise SystemExit(f"refused: {exc}")
        pair, how = decision["pair"], decision["how"]

        def brief(ref: dict) -> dict:
            man = ref["manifest"]
            return {
                "name": ref["name"],
                "manifest_sha256": ref["manifest_sha256"],
                "role": man["role"],
                "kind": man.get("kind"),
                "session_index": man["session_index"],
                "backend": man.get("backend", {}).get("name"),
                "pair": man.get("pair", {}).get("physical_qubits"),
                "stored_rounds": stored_rounds(man),
                "planned_rounds": man["plan"]["rounds"],
            }

        reference = {"runs": [brief(r) for r in refs], "checks": decision["checks"]}
        rerun_info = brief(rerun) if rerun is not None else None
        for line in decision["checks"]:
            print("  rule:", line)

    run_dir.mkdir(parents=True, exist_ok=True)
    circuits = build_logical_circuits(plan["pos_control"])
    labels = [c.metadata["label"] for c in circuits]
    with open(run_dir / "circuits_logical.qpy", "wb") as fh:
        qpy.dump(circuits, fh)

    n_exec = len(circuits) * plan["shots"]
    per_round = 2.0 + 0.00035 * n_exec
    manifest = {
        "schema": SCHEMA,
        "status": "PREPARED",
        "created": stamps(),
        "run_uid": uuid.uuid4().hex[:12],
        "mode": args.mode,
        "role": args.role,
        "kind": args.kind,
        "session_index": args.session_index,
        "plan": plan,
        "deviation_from_plan": deviation,
        "reference": reference,
        "rerun_of": rerun_info,
        "seed": args.seed,
        "angles": ANGLES,
        "settings": [s[0] for s in SETTINGS],
        "s_definition": "E(ab) + E(ab_prime) + E(a_prime_b) - E(a_prime_b_prime)",
        "pos_control_theta": POS_CONTROL_THETA,
        "qubit_roles": {"A": "logical qubit 0, register ca", "B": "logical qubit 1, register cb"},
        "circuits": {
            "labels": labels,
            "logical_qpy": "circuits_logical.qpy",
            "logical_qpy_sha256": sha256_file(run_dir / "circuits_logical.qpy"),
        },
        "estimate": {
            "formula": "2 + 0.00035 * circuits * shots seconds per job",
            "executions_per_round": n_exec,
            "seconds_per_round": per_round,
            "seconds_total": per_round * plan["rounds"],
        },
        "versions": package_versions(),
        "scripts": freeze,
        "plan_record": plan_record,
        "args": {
            "backend": args.backend,
            "rounds": args.rounds,
            "shots": args.shots,
            "pair": args.pair,
            "pair_rank": args.pair_rank,
            "seed": args.seed,
            "max_pending": args.max_pending,
            "allow_unfrozen": args.allow_unfrozen,
        },
        "private_file": "manifest_private.json",
        "rounds": [],
    }
    # Items that are withheld at public release live in their own file,
    # so that manifest.json never has to be edited afterwards.
    private = {
        "note": "not referenced by any hash; withheld at public release",
        "host": socket.gethostname(),
        "argv": sys.argv,
        "instance": args.instance,
        "out_dir": str(run_dir.resolve()),
        "reference_dirs": [str(Path(p).resolve()) for p in args.reference_run],
        "rerun_of_dir": str(Path(args.rerun_of).resolve()) if args.rerun_of else None,
    }

    exec_circuits = circuits
    if backend is not None:
        # calibration snapshot, taken before anything is run
        snapshot = props.to_dict() if hasattr(props, "to_dict") else props
        write_json(run_dir / "calibration_snapshot.json", snapshot)
        write_json(run_dir / "pair_selection.json", {
            "rule": "score = two-qubit gate error + readout error of both qubits; "
                    "pairs with a missing, non-positive or >= 0.5 error excluded; "
                    "ascending score; disjoint list built greedily",
            "two_qubit_gate": gate,
            "n_usable_pairs": len(rows),
            "all_pairs_top50": rows[:50],
            "disjoint_top10": disjoint[:10],
        })
        isa = transpile_circuits(circuits, backend, pair, args.seed)
        isa_report = check_isa(circuits, isa, pair)
        with open(run_dir / "circuits_isa.qpy", "wb") as fh:
            qpy.dump(isa, fh)
        exec_circuits = isa
        manifest["backend"] = {
            "name": backend.name,
            "version": safe_call(lambda: backend.backend_version),
            "num_qubits": backend.num_qubits,
            "default_rep_delay": safe_call(lambda: backend.default_rep_delay),
            "calibration_last_update": str(getattr(props, "last_update_date", None)),
            "calibration_snapshot": "calibration_snapshot.json",
            "calibration_snapshot_sha256": sha256_file(run_dir / "calibration_snapshot.json"),
        }
        private["backend_status"] = safe_call(lambda: backend.status().to_dict())
        manifest["pair"] = {
            "physical_qubits": pair,
            "A": pair[0],
            "B": pair[1],
            "two_qubit_gate": gate,
            "selected_by": how,
            "selection_file": "pair_selection.json",
            "selection_file_sha256": sha256_file(run_dir / "pair_selection.json"),
        }
        manifest["transpile"] = {
            "optimization_level": 1,
            "seed_transpiler": args.seed,
            "initial_layout": pair,
        }
        manifest["circuits"]["isa_qpy"] = "circuits_isa.qpy"
        manifest["circuits"]["isa_qpy_sha256"] = sha256_file(run_dir / "circuits_isa.qpy")
        manifest["circuits"]["isa_report"] = isa_report

    # metadata is on disk before any result exists
    write_json(run_dir / "manifest.json", manifest)
    write_json(run_dir / "manifest_private.json", private)
    est = manifest["estimate"]["seconds_total"]
    print(f"{args.mode} / {args.role}: {plan['rounds']} rounds x {len(circuits)} circuits "
          f"x {plan['shots']} shots; estimated {est:.0f} s ({est / 60:.1f} min) of QPU time")
    if backend is not None:
        print(f"backend {backend.name}, qubits A={pair[0]} B={pair[1]} ({how})")

    if args.mode == "ibm" and not args.confirm:
        print("prepared only; add --confirm to submit")
        return 0

    manifest["status"] = "RUNNING"
    manifest["started"] = stamps()
    write_json(run_dir / "manifest.json", manifest)
    if args.mode == "ideal":
        run_ideal(run_dir, manifest, exec_circuits, args)
    else:
        run_backend(run_dir, manifest, private, exec_circuits, backend, service, args)
    write_json(run_dir / "manifest_private.json", private)
    finish(run_dir, manifest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
