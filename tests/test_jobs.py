"""the job table: every job builds into one valid file and only reads what another job writes"""

import csv
import json

import jobs


def test_every_job_builds():
    for name in jobs.JOBS:
        code = jobs.script(name)
        assert 'if __name__ == "__main__":' in code and "from common import" not in code


def test_needs_exist_and_there_is_no_circle():
    done, left = set(), dict(jobs.JOBS)
    while left:
        ready = [k for k, j in left.items() if set(j["needs"]) <= done]
        assert ready, f"these jobs wait for each other or for a missing job: {list(left)}"
        done |= set(ready)
        [left.pop(k) for k in ready]


def test_model1_never_receives_s5p():
    ns = {"__name__": "x"}
    code = jobs.script("final-model1")
    exec(code[: code.rindex("if __name__")], ns)
    one, two, world = ns["model_jobs"]("m1"), ns["model_jobs"]("m2", s5=True), ns["country_jobs"]()
    assert [len(q) for q in (one, two, world)] == [12, 12, 15]
    assert not any(j.get("s5") for j in one + world) and all(j["s5"] for j in two)
    assert "final-s5-inputs" not in jobs.JOBS["final-model1"]["needs"] + jobs.JOBS["final-countries"]["needs"]


def test_settings():
    m = json.load(open(jobs.build("final-model1") + "/kernel-metadata.json"))
    assert m["enable_gpu"] and m["is_private"] and not m["enable_internet"]


def test_documented_places():
    a, b = list(csv.DictReader(open("places/held_out_random.csv"))), list(csv.reader(open("places/new_places.csv")))
    assert len(a) == 499 and len(b) > 1500
