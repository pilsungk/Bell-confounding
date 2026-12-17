#!/usr/bin/env python
"""Mock checks of the run-script logic that needs no IBM account.

Stub objects stand in for the sampler, the jobs and the service, so
that every branch of the submission, lookup, retrieval, usage,
reconciliation and session-rule code is exercised:

  - a job is never submitted twice, whatever the lookup returns
  - tag lookup with delays and errors
  - job failure versus retrieval failure
  - job usage that becomes final late, or never
  - comparison of the server's job list with the manifest
  - session status and the 80 percent rule
  - pilot rule arithmetic
  - rules between sessions (pair, device, day, rerun)
  - the hardware loop as a whole, with a stub session, sampler and
    service: normal run, a submission error with the job accepted and
    listed, accepted but listed only later, or not accepted at all
  - recovery of a killed run with --fetch

What these checks cannot show is that the IBM service behaves as the
stubs do. That is what the pilot is for.

Usage:  python check_run_logic_mock.py
"""
from __future__ import annotations

import datetime as dt
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

import chsh_ibm_run as m

CHECKS = 0


def check(condition: bool, label: str) -> None:
    global CHECKS
    CHECKS += 1
    if not condition:
        raise AssertionError(label)


def raises(fn, label: str) -> str:
    try:
        fn()
    except m.RuleError as exc:
        check(True, label)
        return str(exc)
    raise AssertionError(label + " (no RuleError)")


# ----------------------------------------------------------------------
# stubs
# ----------------------------------------------------------------------
class StubJob:
    def __init__(self, job_id="j0", tags=(), status="DONE", result=None, error=None,
                 usage=(1.0,), created=None):
        self._id, self.tags, self._status = job_id, list(tags), status
        self._result, self._error = result, error
        self._usage, self.usage_calls = list(usage), 0
        self.creation_date = created

    def job_id(self):
        return self._id

    def status(self):
        if isinstance(self._status, Exception):
            raise self._status
        return self._status

    def result(self):
        if self._error is not None:
            raise self._error
        return self._result

    def usage(self):
        value = self._usage[min(self.usage_calls, len(self._usage) - 1)]
        self.usage_calls += 1
        if isinstance(value, Exception):
            raise value
        return value

    def metrics(self):
        return {}

    def properties(self):
        return None


class StubSampler:
    def __init__(self, outcome):
        self.outcome, self.calls = outcome, 0

    def run(self, pubs, shots):
        self.calls += 1
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


class StubService:
    """jobs() returns the next item of `answers` on each call (the last
    one repeats); an Exception item is raised."""

    def __init__(self, answers, by_id=None):
        self.answers, self.calls, self.by_id = list(answers), 0, by_id or {}

    def jobs(self, job_tags=None, session_id=None, limit=None):
        answer = self.answers[min(self.calls, len(self.answers) - 1)]
        self.calls += 1
        if isinstance(answer, Exception):
            raise answer
        return answer

    def job(self, job_id):
        return self.by_id[job_id]


class Bits:
    def __init__(self, values):
        self.num_bits = 1
        self.array = np.asarray(values, dtype=np.uint8).reshape(-1, 1)


class Pub:
    def __init__(self, shots):
        class Data:
            pass
        self.data = Data()
        self.data.ca = Bits(np.zeros(shots))
        self.data.cb = Bits(np.ones(shots))


def no_sleep(_seconds) -> None:
    return None


# ----------------------------------------------------------------------
# submission, lookup, retrieval, usage
# ----------------------------------------------------------------------
def test_submit_round() -> None:
    job = StubJob("a")
    sampler = StubSampler(job)
    got, status, info = m.submit_round(sampler, [], 10, lambda: ([], None))
    check(got is job and status == "SUBMITTED" and sampler.calls == 1, "normal submission")

    for found, want in (([StubJob("x")], "ADOPTED"),
                        ([], "SUBMISSION_UNCERTAIN"),
                        ([StubJob("x"), StubJob("y")], "SUBMISSION_DUPLICATE")):
        sampler = StubSampler(RuntimeError("connection lost"))
        got, status, info = m.submit_round(sampler, [], 10, lambda found=found: (found, None))
        check(status == want, f"submission error, {len(found)} job(s) found -> {want}")
        check(sampler.calls == 1, "never submitted twice")
        check((got is not None) == (want == "ADOPTED"), "only a single found job is adopted")
        check("connection lost" in info["submit_error"], "the submission error is recorded")
        check(info["lookup_job_ids"] == [j.job_id() for j in found], "found job ids recorded")


def test_find_jobs() -> None:
    job = StubJob("late")
    service = StubService([[], [], [job]])
    jobs, error = m.find_jobs(service, ["run-x", "r000"], "sess", attempts=6, wait_s=1,
                              sleep=no_sleep)
    check(jobs == [job] and error is None and service.calls == 3, "job listed on the third lookup")

    service = StubService([[]])
    jobs, error = m.find_jobs(service, ["t"], "sess", attempts=4, wait_s=1, sleep=no_sleep)
    check(jobs == [] and error is None and service.calls == 4, "nothing listed: attempts exhausted")

    service = StubService([ConnectionError("down")])
    jobs, error = m.find_jobs(service, ["t"], "sess", attempts=3, wait_s=1, sleep=no_sleep)
    check(jobs == [] and "down" in error and service.calls == 3, "lookup error is returned")


def test_classify_failure() -> None:
    check(m.classify_failure(StubJob(status="ERROR"))[0] == "JOB_FAILED", "job ERROR")
    check(m.classify_failure(StubJob(status="CANCELLED"))[0] == "JOB_FAILED", "job CANCELLED")
    check(m.classify_failure(StubJob(status="RUNNING"))[0] == "COLLECT_FAILED", "job RUNNING")
    check(m.classify_failure(StubJob(status="DONE"))[0] == "COLLECT_FAILED",
          "job DONE but result not received")
    check(m.classify_failure(StubJob(status=ConnectionError("x")))[0] == "COLLECT_FAILED",
          "status unknown")
    check(m.classify_failure(object())[0] == "JOB_FAILED", "local job")


def small_manifest(mode="ibm", rounds=3, shots=5) -> dict:
    return {
        "mode": mode, "role": "primary", "session_index": 0, "run_uid": "abc123abc123",
        "plan": {"rounds": rounds, "shots": shots, "pos_control": False},
        "circuits": {"labels": ["c0", "c1"]},
        "scripts": {"digest": "d" * 64, "git_commit": "c" * 40},
        "plan_record": {"digest": "p" * 64},
        "estimate": {"seconds_per_round": 10.0, "seconds_total": 10.0 * rounds},
        "deviation_from_plan": {},
        "rounds": [],
    }


def test_collect() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp)
        man = small_manifest(mode="fake")
        good = {"round": 0, "order": [1, 0]}
        m.collect(run_dir, man, good, StubJob(result=[Pub(5), Pub(5)]))
        check(good["status"] == "DONE" and (run_dir / good["file"]).exists(), "result stored")
        data = np.load(run_dir / good["file"], allow_pickle=False)
        check([str(x) for x in data["labels"]] == ["c1", "c0"], "labels in executed order")

        short = {"round": 1, "order": [0, 1]}
        m.collect(run_dir, man, short, StubJob(result=[Pub(5), Pub(4)]))
        check(short["status"] == "JOB_FAILED" and "not usable" in short["error"],
              "wrong shot count is a failed job, not a retrieval failure")

        dead = {"round": 2, "order": [0, 1]}
        m.collect(run_dir, man, dead, StubJob(status="ERROR", error=RuntimeError("boom")))
        check(dead["status"] == "JOB_FAILED", "failed job")

        lost = {"round": 2, "order": [0, 1]}
        m.collect(run_dir, man, lost, StubJob(status="RUNNING", error=TimeoutError("net")))
        check(lost["status"] == "COLLECT_FAILED", "retrieval failure stays retrievable")
        m.collect(run_dir, man, lost, StubJob(result=[Pub(5), Pub(5)]))
        check(lost["status"] == "DONE" and "error" not in lost, "second retrieval succeeds")


def test_finalize_usage() -> None:
    man = small_manifest()
    late = StubJob("j0", usage=(0, 0, 12.5))
    never = StubJob("j1", usage=(0,))
    broken = StubJob("j2", usage=(RuntimeError("api"),))
    jobs = {0: late, 1: never, 2: broken}
    man["rounds"] = [{"round": r, "status": "DONE", "job_id": f"j{r}"} for r in range(3)]
    left = m.finalize_usage(man, lambda e: jobs[e["round"]], attempts=4, wait_s=1, sleep=no_sleep)
    e0, e1, e2 = man["rounds"]
    check(e0["usage_final"] and e0["usage_seconds"] == 12.5 and late.usage_calls == 3,
          "usage becomes final on the third poll")
    check(not e1["usage_final"] and e1["usage_seconds"] == 0.0 and never.usage_calls == 4,
          "usage never final: marked so after the last poll")
    check(not e2["usage_final"] and e2["usage_seconds"] is None, "usage call failing")
    check(left == 2, "two jobs still without final usage")


# ----------------------------------------------------------------------
# reconciliation, status, validity, pilot rule
# ----------------------------------------------------------------------
def tags_for(man, r):
    return m.job_tags(man, r)


def test_reconcile() -> None:
    man = small_manifest()
    man["session"] = {"session_id": "sess"}
    man["rounds"] = [{"round": r, "status": "DONE", "job_id": f"j{r}"} for r in range(3)]
    server = [StubJob(f"j{r}", tags_for(man, r)) for r in range(3)]
    rec = m.reconcile(man, StubService([server]))
    check(rec["ok"] is True and rec["server_job_count"] == 3, "job list equals the manifest")

    rec = m.reconcile(man, StubService([server + [StubJob("extra", tags_for(man, 1))]]))
    check(rec["ok"] is False and rec["unlisted_job_ids"] == ["extra"], "unlisted job reported")

    rec = m.reconcile(man, StubService([server[:2]]))
    check(rec["ok"] is False and rec["missing_job_ids"] == ["j2"], "missing job reported")

    rec = m.reconcile(man, StubService([ConnectionError("down")]))
    check(rec["ok"] is None and "down" in rec["error"], "comparison not possible")

    for status in ("SUBMISSION_UNCERTAIN", "SUBMITTING"):
        man["rounds"][2] = {"round": 2, "status": status}
        rec = m.reconcile(man, StubService([server[:2]]))
        check(man["rounds"][2]["status"] == "NOT_SUBMITTED" and rec["ok"] is True,
              f"{status}: no job on the server -> not submitted")

        man["rounds"][2] = {"round": 2, "status": status}
        rec = m.reconcile(man, StubService([server]))
        check(man["rounds"][2]["status"] == "SUBMITTED" and man["rounds"][2]["job_id"] == "j2"
              and rec["ok"] is True, f"{status}: one job on the server -> adopted")

    man["rounds"][2] = {"round": 2, "status": "SUBMISSION_UNCERTAIN"}
    twice = server + [StubJob("j2b", tags_for(man, 2))]
    rec = m.reconcile(man, StubService([twice]))
    check(man["rounds"][2]["status"] == "SUBMISSION_DUPLICATE"
          and man["rounds"][2]["duplicate_job_ids"] == ["j2", "j2b"], "two jobs: not chosen")
    check(m.session_status(dict(man, session={"reconciliation": rec})) == "INCOMPLETE",
          "an unresolved duplicate keeps the session incomplete")

    t0 = dt.datetime(2026, 12, 1, 10, 0, 0)
    by_id = {"j2": StubJob("j2", created=t0 + dt.timedelta(seconds=30)),
             "j2b": StubJob("j2b", created=t0)}
    m.resolve_duplicates(man, StubService([twice], by_id))
    check(man["rounds"][2]["job_id"] == "j2b" and man["rounds"][2]["status"] == "SUBMITTED",
          "explicit resolution keeps the job created first")
    check(man["deviation_from_plan"]["duplicate_resolution"][0]["not_analyzed"] == ["j2"],
          "the resolution is recorded as a deviation")


def test_status_and_validity() -> None:
    def man_with(statuses, mode="fake", role="primary", rec="absent"):
        man = small_manifest(mode=mode, rounds=len(statuses))
        man["role"] = role
        man["rounds"] = [{"round": r, "status": s} for r, s in enumerate(statuses) if s]
        if rec != "absent":
            man["session"] = {"reconciliation": rec}
        return man

    check(m.session_status(man_with(["DONE"] * 3)) == "COMPLETED", "all stored")
    check(m.session_status(man_with(["DONE", "JOB_FAILED", "NOT_SUBMITTED"]))
          == "COMPLETED_WITH_FAILURES", "finished with failures")
    check(m.session_status(man_with(["DONE", "COLLECT_FAILED", "DONE"])) == "INCOMPLETE",
          "a result still to be retrieved")
    check(m.session_status(man_with(["DONE", "SUBMITTED", "DONE"])) == "INCOMPLETE",
          "a job still open")
    check(m.session_status(man_with(["DONE", None, "DONE"])) == "INCOMPLETE",
          "a planned round without entry")
    check(m.session_status(man_with(["DONE"] * 3, mode="ibm")) == "INCOMPLETE",
          "hardware run without job-list comparison")
    check(m.session_status(man_with(["DONE"] * 3, mode="ibm", rec={"ok": None})) == "INCOMPLETE",
          "hardware run, comparison failed")
    check(m.session_status(man_with(["DONE"] * 3, mode="ibm", rec={"ok": True})) == "COMPLETED",
          "hardware run, compared")

    for stored, planned, want in ((12, 15, True), (11, 15, False), (8, 10, True), (7, 10, False),
                                  (24, 30, True), (23, 30, False)):
        man = man_with(["DONE"] * stored + ["NOT_SUBMITTED"] * (planned - stored))
        check(m.validity(man)["valid"] is want, f"{stored}/{planned} valid = {want}")
    check(m.validity(man_with(["DONE"], role="pilot"))["valid"] is None, "pilot: rule not applied")

    rule = m.pilot_rule(1.0)
    check(m.PLAN["primary"] == {"rounds": 15, "shots": 2000, "pos_control": True}
          and m.PLAN["replication"] == {"rounds": 10, "shots": 1000, "pos_control": False}
          and m.PLAN["pilot"] == {"rounds": 3, "shots": 1000, "pos_control": True},
          "sizes of addendum A2")
    check(not rule["reduce"] and rule["shots"] == {"primary": 2000, "replication": 1000},
          "pilot ratio 1.0: shots unchanged")
    check(not m.pilot_rule(1.2)["reduce"], "pilot ratio exactly 1.2: unchanged")
    rule = m.pilot_rule(1.5)
    check(rule["reduce"] and rule["shots"] == {"primary": 1300, "replication": 600},
          "pilot ratio 1.5: shots 1300 and 600")


def test_finish_adds_missing_rounds() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        man = small_manifest(mode="fake", rounds=4)
        man["rounds"] = [{"round": 0, "status": "DONE"}, {"round": 1, "status": "JOB_FAILED"}]
        m.finish(Path(tmp), man)
        check([e["status"] for e in man["rounds"]]
              == ["DONE", "JOB_FAILED", "NOT_SUBMITTED", "NOT_SUBMITTED"],
              "rounds that were never reached are listed")
        check(man["status"] == "COMPLETED_WITH_FAILURES" and man["validity"]["valid"] is False,
              "1 of 4 rounds: finished, void")
        check(man["round_counts"] == {"DONE": 1, "JOB_FAILED": 1, "NOT_SUBMITTED": 2},
              "round counts")


# ----------------------------------------------------------------------
# rules between sessions
# ----------------------------------------------------------------------
P = [[10, 11], [20, 21], [30, 31], [40, 41]]      # list stored by the primary session
DAY1, DAY2 = "2026-12-01", "2026-12-02"
CAL1, CAL2 = "2026-12-01 03:00:00+00:00", "2026-12-02 03:10:00+00:00"


def run_stub(name, role="primary", kind=None, backend="dev_a", pair=None, index=0,
             stored=15, planned=15, status="COMPLETED", digest="d", plan="p",
             day=DAY1, cal=CAL1, rerun_of=None) -> dict:
    rounds = [{"round": r, "status": "DONE" if r < stored else "NOT_SUBMITTED"}
              for r in range(planned)]
    return {
        "name": name,
        "manifest_sha256": "sha-" + name,
        "disjoint": [list(p) for p in P],
        "manifest": {
            "role": role, "kind": kind, "session_index": index, "status": status,
            "plan": {"rounds": planned}, "rounds": rounds, "rerun_of": rerun_of,
            "scripts": {"digest": digest}, "plan_record": {"digest": plan},
            "backend": {"name": backend, "calibration_last_update": cal},
            "pair": {"physical_qubits": pair or P[0]},
            "started": {"kst": day + "T10:00:00+09:00"},
        },
    }


def cur(role="replication", kind="pair", backend="dev_a", index=1, usable=None, disjoint=None,
        pair_arg=None, today=DAY1, cal=CAL1, digest="d", plan="p") -> dict:
    usable = P if usable is None else usable
    return {
        "role": role, "kind": kind, "backend": backend, "session_index": index,
        "scripts_digest": digest, "plan_digest": plan,
        "calibration_last_update": cal, "today_kst": today,
        "usable": {tuple(p) for p in usable},
        "disjoint": [list(p) for p in (disjoint or usable)],
        "pair_arg": pair_arg, "pair_rank": 0,
    }


def test_rules_basic() -> None:
    a1 = run_stub("A1")
    check(m.decide_pair(cur(role="primary", kind=None, index=0), [], None)["pair"] == P[0],
          "primary: rank 0")
    check(m.decide_pair(cur(role="pilot", kind=None, index=9), [], None)["pair"] == P[0],
          "pilot: rank 0")
    raises(lambda: m.decide_pair(cur(role="primary", kind=None), [a1], None),
           "primary with a reference refused")
    raises(lambda: m.decide_pair(cur(), [], None), "replication without reference refused")
    raises(lambda: m.decide_pair(cur(kind=None), [a1], None), "replication without kind refused")
    raises(lambda: m.decide_pair(cur(), [run_stub("A2", role="replication", kind="pair")], None),
           "first reference must be the primary session")
    raises(lambda: m.decide_pair(cur(), [run_stub("A1", status="INCOMPLETE")], None),
           "unfinished primary refused")
    raises(lambda: m.decide_pair(cur(digest="other"), [a1], None),
           "scripts changed since the primary session: refused")
    raises(lambda: m.decide_pair(cur(plan="other"), [a1], None), "plan hash changed: refused")


def test_rules_pair_device_day() -> None:
    a1 = run_stub("A1")
    a2 = run_stub("A2", role="replication", kind="pair", pair=P[1], index=1, planned=10, stored=10)
    check(m.decide_pair(cur(), [a1], None)["pair"] == P[1], "A2: first unused pair of the A1 list")
    check(m.decide_pair(cur(index=2), [a1, a2], None)["pair"] == P[2], "A3: next unused pair")
    check(m.decide_pair(cur(usable=[P[0], P[2], P[3]]), [a1], None)["pair"] == P[2],
          "A2: rank 1 unusable now -> rank 2")
    a2_fallback = run_stub("A2", role="replication", kind="pair", pair=P[2], index=1,
                           planned=10, stored=10)
    check(m.decide_pair(cur(index=2, usable=[P[0], P[2], P[3]]), [a1, a2_fallback], None)["pair"]
          == P[3], "A3 does not reuse the pair A2 fell back to")
    raises(lambda: m.decide_pair(cur(usable=[P[0]]), [a1], None), "no unused usable pair left")
    raises(lambda: m.decide_pair(cur(backend="dev_b"), [a1], None),
           "kind pair on another device refused")
    raises(lambda: m.decide_pair(cur(pair_arg=[30, 31]), [a1], None),
           "explicit pair that differs from the plan refused")
    check(m.decide_pair(cur(pair_arg=[21, 20]), [a1], None)["pair"] == P[1],
          "explicit pair equal to the plan accepted")

    other = [[5, 6], [7, 8]]
    check(m.decide_pair(cur(kind="device", backend="dev_b", index=3, usable=other), [a1], None)
          ["pair"] == [5, 6], "B1: rank 0 of the other device")
    raises(lambda: m.decide_pair(cur(kind="device", index=3), [a1], None),
           "kind device on the same device refused")

    day = dict(kind="day", index=4)
    check(m.decide_pair(cur(today=DAY2, cal=CAL2, **day), [a1], None)["pair"] == P[0],
          "A1_repeat: same pair, another day, later calibration")
    raises(lambda: m.decide_pair(cur(today=DAY1, cal=CAL2, **day), [a1], None),
           "A1_repeat on the same KST day refused")
    raises(lambda: m.decide_pair(cur(today=DAY2, cal=CAL1, **day), [a1], None),
           "A1_repeat without recalibration refused")
    raises(lambda: m.decide_pair(cur(today=DAY2, cal="None", **day), [a1], None),
           "A1_repeat with unknown calibration time refused")
    raises(lambda: m.decide_pair(cur(today=DAY2, cal=CAL2, usable=P[1:], **day), [a1], None),
           "A1_repeat when the A1 pair is unusable refused")
    raises(lambda: m.decide_pair(cur(today=DAY2, cal=CAL2, backend="dev_b", **day), [a1], None),
           "A1_repeat on another device refused")


def test_rules_rerun() -> None:
    a1 = run_stub("A1")
    void_a1 = run_stub("A1", stored=10, status="COMPLETED_WITH_FAILURES")
    primary = dict(role="primary", kind=None)
    check(m.decide_pair(cur(index=10, **primary), [], void_a1)["pair"] == P[0],
          "rerun of a void A1: same pair")
    check(m.decide_pair(cur(index=10, usable=P[1:], **primary), [], void_a1)["pair"] == P[1],
          "rerun of a void A1 whose pair is unusable: rank 0 now")
    raises(lambda: m.decide_pair(cur(index=10, **primary), [], a1), "rerun of a valid session refused")
    raises(lambda: m.decide_pair(cur(index=0, **primary), [], void_a1),
           "rerun with the same session index refused")
    raises(lambda: m.decide_pair(cur(index=10, **primary), [],
                                 run_stub("A1", stored=10, status="INCOMPLETE")),
           "rerun of an unfinished session refused")
    raises(lambda: m.decide_pair(
        cur(index=20, **primary), [],
        run_stub("A1_rerun", stored=10, status="COMPLETED_WITH_FAILURES", index=10,
                 rerun_of={"name": "A1"})), "rerun of a rerun refused")
    raises(lambda: m.decide_pair(cur(index=10, backend="dev_b", **primary), [], void_a1),
           "rerun on another device refused")
    raises(lambda: m.decide_pair(cur(role="pilot", kind=None, index=19), [],
                                 run_stub("P0", role="pilot", stored=1, planned=3,
                                          status="COMPLETED_WITH_FAILURES", index=9)),
           "the pilot is not rerun under the rule")

    void_a2 = run_stub("A2", role="replication", kind="pair", pair=P[1], index=1,
                       planned=10, stored=7, status="COMPLETED_WITH_FAILURES")
    check(m.decide_pair(cur(index=11), [a1], void_a2)["pair"] == P[1],
          "rerun of a void A2: same pair")
    check(m.decide_pair(cur(index=11), [a1, void_a2], void_a2)["pair"] == P[1],
          "rerun of a void A2 listed among the references: same pair")
    check(m.decide_pair(cur(index=11, usable=[P[0], P[2], P[3]]), [a1], void_a2)["pair"] == P[2],
          "rerun of a void A2 whose pair is unusable: next unused pair")
    raises(lambda: m.decide_pair(cur(index=11, kind="device", backend="dev_b",
                                     usable=[[5, 6]]), [a1], void_a2),
           "rerun with another kind refused")
    valid_8 = run_stub("A2", role="replication", kind="pair", pair=P[1], index=1,
                       planned=10, stored=8, status="COMPLETED_WITH_FAILURES")
    raises(lambda: m.decide_pair(cur(index=11), [a1], valid_8), "8 of 10 rounds is not void")


def test_tags() -> None:
    man = small_manifest()
    tags = m.job_tags(man, 7)
    check("run-abc123abc123" in tags and "r007" in tags and "s0" in tags, "run and round tags")
    check("code-" + "d" * 12 in tags and "plan-" + "p" * 12 in tags, "code and plan hash tags")
    check(set(m.lookup_tags(man, 7)) <= set(tags), "lookup tags are among the job tags")
    check(max(len(t) for t in tags) <= 24, "tags are short")


# ----------------------------------------------------------------------
# the hardware loop with a stub service
# ----------------------------------------------------------------------
class Server:
    """What the stub IBM side has accepted. `fail_at` is the submission
    whose response is lost; `accept` says what happened to that job:
    "listed" (accepted, visible to lookups), "hidden" (accepted, visible
    only after the session is closed) or None (not accepted)."""

    def __init__(self, fail_at=None, accept=None):
        self.fail_at, self.accept = fail_at, accept
        self.jobs, self.hidden, self.submissions = [], [], 0


SERVER = Server()


def namespace_options():
    ns = types.SimpleNamespace
    return ns(default_shots=None, dynamical_decoupling=ns(enable=None),
              twirling=ns(enable_gates=None, enable_measure=None),
              execution=ns(init_qubits=None, meas_type=None),
              environment=ns(job_tags=None), simulator=ns(seed_simulator=None))


class FlowSampler:
    def __init__(self, mode):
        self.options = namespace_options()

    def run(self, pubs, shots):
        index = SERVER.submissions
        SERVER.submissions += 1
        job = StubJob(f"job{index}", self.options.environment.job_tags,
                      result=[Pub(shots) for _ in pubs], usage=(0, 3.0))
        if SERVER.fail_at == index:
            if SERVER.accept == "listed":
                SERVER.jobs.append(job)
            elif SERVER.accept == "hidden":
                SERVER.hidden.append(job)
            raise ConnectionError("no response to the submission")
        SERVER.jobs.append(job)
        return job


class FlowSession:
    def __init__(self, backend):
        self.session_id = "sess-1"

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        SERVER.jobs += SERVER.hidden
        SERVER.hidden = []
        return False

    def usage(self):
        return 42.0

    def details(self):
        return {"id": self.session_id}


class FlowService:
    def jobs(self, job_tags=None, session_id=None, limit=None):
        return [j for j in SERVER.jobs if set(job_tags or []) <= set(j.tags)]

    def job(self, job_id):
        return next(j for j in SERVER.jobs if j.job_id() == job_id)


def run_flow(role="primary", rounds=4, fail_at=None, accept=None) -> tuple:
    global SERVER
    import qiskit_ibm_runtime
    SERVER = Server(fail_at, accept)
    saved = (qiskit_ibm_runtime.SamplerV2, qiskit_ibm_runtime.Session,
             m.LOOKUP_WAIT_S, m.USAGE_WAIT_S)
    qiskit_ibm_runtime.SamplerV2, qiskit_ibm_runtime.Session = FlowSampler, FlowSession
    m.LOOKUP_WAIT_S = m.USAGE_WAIT_S = 0.0
    try:
        with tempfile.TemporaryDirectory() as tmp:
            man = small_manifest(mode="ibm", rounds=rounds)
            man["role"] = role
            man["backend"] = {"calibration_last_update": "x"}
            man["pair"] = {"physical_qubits": [0, 1], "two_qubit_gate": "cz"}
            args = types.SimpleNamespace(mode="ibm", role=role, max_pending=3, seed=1,
                                         session_index=0)
            private: dict = {}
            m.run_backend(Path(tmp), man, private, ["c0", "c1"], None, FlowService(), args)
            m.finish(Path(tmp), man)
            return man, private
    finally:
        (qiskit_ibm_runtime.SamplerV2, qiskit_ibm_runtime.Session,
         m.LOOKUP_WAIT_S, m.USAGE_WAIT_S) = saved


def statuses(man) -> list:
    return [e["status"] for e in man["rounds"]]


def test_hardware_loop() -> None:
    man, private = run_flow()
    check(statuses(man) == ["DONE"] * 4 and man["status"] == "COMPLETED", "normal run")
    check(len(SERVER.jobs) == 4 and SERVER.submissions == 4, "one job per round")
    check(man["session"]["reconciliation"]["ok"] is True, "job list equals the manifest")
    check(man["usage"]["jobs_all_final"] and man["usage"]["jobs_total_seconds"] == 12.0
          and man["usage"]["session_seconds"] == 42.0, "usage final; session usage recorded")
    check(private["session_details"] == {"id": "sess-1"}, "session details go to the private file")
    check(all("run-abc123abc123" in e["job_tags"] for e in man["rounds"]), "tags stored per round")

    man, _ = run_flow(fail_at=2, accept="listed")
    check(statuses(man) == ["DONE"] * 4, "lost response, job accepted and listed: adopted")
    check(man["rounds"][2]["adopted_after_submit_error"] is True, "adoption is recorded")
    check(SERVER.submissions == 4 and len(SERVER.jobs) == 4, "no duplicate job was created")
    check(man["session"]["reconciliation"]["ok"] is True, "job list equals the manifest")

    man, _ = run_flow(fail_at=2, accept=None)
    check(statuses(man) == ["DONE", "DONE", "NOT_SUBMITTED", "NOT_SUBMITTED"],
          "lost response, job not accepted: submission stops")
    check(SERVER.submissions == 3, "nothing was resubmitted")
    check(man["status"] == "COMPLETED_WITH_FAILURES" and man["validity"]["valid"] is False,
          "2 of 4 rounds: finished and void")

    man, _ = run_flow(fail_at=2, accept="hidden")
    check(statuses(man) == ["DONE", "DONE", "DONE", "NOT_SUBMITTED"],
          "job accepted but listed late: found when the job list is compared")
    check(SERVER.submissions == 3 and len(SERVER.jobs) == 3, "no duplicate job was created")
    check("session job list" in man["rounds"][2]["resolved_by"], "the resolution is recorded")
    check(man["session"]["reconciliation"]["ok"] is True, "job list equals the manifest")
    check(man["validity"]["valid"] is False, "3 of 4 rounds is below 80 percent")

    man, _ = run_flow(role="pilot", rounds=3)
    check(all(e["lookup_selfcheck"]["jobs_found"] == 1 for e in man["rounds"]),
          "pilot: every new job is found by its tags")
    check(man["pilot_rule"]["reduce"] is False and abs(man["pilot_rule"]["ratio"] - 0.3) < 1e-12,
          "pilot rule evaluated from final usage")


class RecoverySession(FlowSession):
    closed = 0

    @classmethod
    def from_id(cls, session_id, service):
        return cls(None)

    def close(self):
        RecoverySession.closed += 1


def test_fetch_recovery() -> None:
    """A run that was killed: one round stored, one job submitted, one
    job accepted while the manifest still says SUBMITTING, one round
    never reached. --fetch must bring it to a finished state."""
    global SERVER
    import json
    import qiskit_ibm_runtime
    SERVER = Server()
    saved = (qiskit_ibm_runtime.QiskitRuntimeService, qiskit_ibm_runtime.Session,
             m.LOOKUP_WAIT_S, m.USAGE_WAIT_S)
    qiskit_ibm_runtime.QiskitRuntimeService = lambda *a, **k: FlowService()
    qiskit_ibm_runtime.Session = RecoverySession
    m.LOOKUP_WAIT_S = m.USAGE_WAIT_S = 0.0
    try:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            man = small_manifest(mode="ibm", rounds=4)
            man.update(status="RUNNING", session={"session_id": "sess-1"},
                       backend={"calibration_last_update": "x"},
                       pair={"physical_qubits": [0, 1], "two_qubit_gate": "cz"})
            for r in range(3):
                SERVER.jobs.append(StubJob(f"job{r}", m.job_tags(man, r),
                                           result=[Pub(5), Pub(5)], usage=(0, 3.0)))
            first = {"round": 0, "order": [0, 1], "job_id": "job0",
                     "job_tags": m.job_tags(man, 0)}
            man["rounds"].append(first)
            m.collect(run_dir, man, first, SERVER.jobs[0])
            man["rounds"].append({"round": 1, "order": [1, 0], "job_id": "job1",
                                  "status": "SUBMITTED", "job_tags": m.job_tags(man, 1)})
            man["rounds"].append({"round": 2, "order": [0, 1], "status": "SUBMITTING",
                                  "job_tags": m.job_tags(man, 2)})
            m.write_json(run_dir / "manifest.json", man)
            check(m.session_status(man) == "INCOMPLETE", "killed run is incomplete")

            m.fetch(types.SimpleNamespace(out=str(run_dir), instance=None,
                                          resolve_duplicates=None))
            with open(run_dir / "manifest.json", encoding="ascii") as fh:
                got = json.load(fh)
            check(statuses(got) == ["DONE", "DONE", "DONE", "NOT_SUBMITTED"],
                  "fetch: open job collected, accepted job adopted, unreached round listed")
            check(got["status"] == "COMPLETED_WITH_FAILURES", "fetch: run is finished")
            check(got["session"]["reconciliation"]["ok"] is True, "fetch: job list compared")
            check(got["usage"]["jobs_all_final"] and got["usage"]["jobs_total_seconds"] == 9.0,
                  "fetch: usage completed")
            check(RecoverySession.closed == 1, "fetch: the session is closed")
            check((run_dir / "manifest_private.json").exists(), "fetch: private file written")
            check(got["validity"]["valid"] is False, "3 of 4 rounds: void")
    finally:
        (qiskit_ibm_runtime.QiskitRuntimeService, qiskit_ibm_runtime.Session,
         m.LOOKUP_WAIT_S, m.USAGE_WAIT_S) = saved


def main() -> int:
    tests = [test_submit_round, test_find_jobs, test_classify_failure, test_collect,
             test_finalize_usage, test_reconcile, test_status_and_validity,
             test_finish_adds_missing_rounds, test_rules_basic, test_rules_pair_device_day,
             test_rules_rerun, test_tags, test_hardware_loop, test_fetch_recovery]
    for test in tests:
        test()
    print(f"{len(tests)} groups, {CHECKS} checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
