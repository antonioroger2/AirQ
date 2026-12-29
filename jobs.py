"""All Kaggle jobs of the project.

    python3 jobs.py list              what exists and what each job needs
    python3 jobs.py build             writes build/<job>/run.py and its settings (nothing is uploaded)
    python3 jobs.py push <job>        builds one job and starts it on Kaggle

A Kaggle script is a single file, so the files a job imports are joined into one run.py, in the right order."""

import ast
import json
import os
import re
import subprocess
import sys

ME = os.environ.get("KAGGLE_USERNAME", "antonioroger2")  # the Kaggle account that runs the jobs
DATA = os.environ.get("AIRQ_DATA_OWNER", "antonioroger2")  # the account that holds the collected data
MODELS = os.environ.get("AIRQ_MODEL_OWNER", ME)  # whose finished model jobs to read from
HERE = os.path.dirname(os.path.abspath(__file__))
W = '"/kaggle/working"'


def job(file, call, needs=(), gpu=False, internet=False, dataset=False):
    return dict(file=file, call=call, needs=list(needs), gpu=gpu, internet=internet, dataset=dataset)


n = lambda name, k: [f"{name}-{i}" for i in range(k)]
get = lambda file, call, needs=(), **k: job(f"collect/{file}.py", call, needs, internet=True, **k)

# ---------- 1. data collection: already done, needed only to rebuild the data from nothing ----------
COLLECT = {}
COLLECT |= {f"world-{i}": get("first_places", f"world_main({W}, {i}, 3, 10, 10.5)") for i in range(3)}
FIRST = n("world", 3)
COLLECT |= {f"series-images-{i}": get("images", f"images_main({W}, {i}, 4, 120, 11)", FIRST) for i in range(4)}
COLLECT |= {f"series-labels-{i}": get("labels", f"labels_main({W}, {i}, 4, 11)", FIRST) for i in range(4)}
COLLECT |= {f"series-modis-{i}": get("heat", f"modis_main({W}, {i}, 6)", [f"series-images-{i}"]) for i in range(2)}
COLLECT["series-modis-2"] = get("heat", f"modis_again({W})", n("series-images", 2) + n("series-modis", 2))
COLLECT["series-fix"] = get("repair", f"fix_main({W}, 8)", n("series-images", 4))
PARTS = FIRST + n("series-images", 4) + n("series-labels", 4) + n("series-modis", 3) + ["series-fix"]
COLLECT["series-data"] = job("collect/pack_first.py", "main(need=(499, 250, 4))", PARTS)
COLLECT |= {f"series-fine-{i}": get("detail", f"fine_main({W}, {i}, 4, 10)", dataset=True) for i in range(4)}
COLLECT |= {f"series-more-images-{i}": get("images", f"more_images({W}, {i}, 4, 11)") for i in range(4)}
COLLECT |= {f"series-more-labels-{i}": get("labels", f"more_labels({W}, {i}, 10, 11)") for i in range(10)}
for i in range(4):
    COLLECT[f"series-more-modis-{i}"] = get("heat", f"modis_main({W}, {i}, 9)", [f"series-more-images-{i}"])
    COLLECT[f"series-more-fine-{i}"] = get("detail", f"fine_more({W}, 11)", [f"series-more-images-{i}"])
COLLECT["series-more-fix"] = get("repair", f"fix_main({W}, 10)", n("series-more-images", 4))
NEW = [q for k in ("images", "modis", "fine") for q in n(f"series-more-{k}", 4)] + n("series-more-labels", 10)
COUNTS = "dict(images=1517, thermal=1517, blocks=60, fine=1517, fine_old=499)"
COLLECT["series-more-data"] = job(
    "collect/pack_new.py",
    f'pack_more({W}, "/tmp/airq", need={COUNTS})',
    NEW + ["series-more-fix"] + n("series-fine", 4) + ["final-so2"],
    dataset=True,
)

# ---------- 2. models ----------
INPUTS = ["series-more-data", "final-prepare", "final-so2"]
MODEL = {
    "final-so2": job("collect/so2.py", "so2_labels()", dataset=True),
    "final-prepare": job("model/prepare.py", "prepare()", ["series-more-data"], dataset=True),
    "final-s5-inputs": job(
        "model/s5_inputs.py",
        f'prep_final({W}, "/tmp/airq")',
        ["series-more-data", "final-so2"] + n("series-more-labels", 10),
        dataset=True,
    ),
    "final-model1": job("model/train.py", 'run(model_jobs("m1"), hours=5.5)', INPUTS, gpu=True, dataset=True),
    "final-countries": job("model/train.py", "run(country_jobs(), hours=6)", INPUTS, gpu=True, dataset=True),
    "final-model2": job(
        "model/train.py",
        'run(model_jobs("m2", s5=True), hours=5.5)',
        INPUTS + ["final-s5-inputs"],
        gpu=True,
        dataset=True,
    ),
    "final-simple": job("model/simple.py", "simple_model()", ["series-more-data", "final-so2"], dataset=True),
    "final-score": job(
        "model/score.py",
        "score()",
        ["final-simple", "final-model1", "final-countries", "final-model2", "final-s5-inputs"],
        dataset=True,
    ),
}
JOBS = COLLECT | MODEL


# ---------- building ----------
def joined(file, done=None):
    """the file with everything it imports from this project in front of it"""
    done = [] if done is None else done
    name = os.path.basename(file)[:-3]
    if name in done:
        return ""
    done.append(name)
    text, before, cut = open(f"{HERE}/{file}").read(), "", set()
    local = {f[:-3]: f"{d}/{f}" for d in ("collect", "model") for f in os.listdir(f"{HERE}/{d}") if f.endswith(".py")}
    for s in ast.parse(text).body:
        if isinstance(s, ast.ImportFrom) and s.module in local:
            before += joined(local[s.module], done)
            cut |= set(range(s.lineno - 1, s.end_lineno))
    text = "\n".join(q for i, q in enumerate(text.splitlines()) if i not in cut) + "\n"
    embed = lambda m: repr(open(f"{HERE}/{m[1]}").read())
    text = re.sub(r'open\("(places/[\w.]+)"\)\.read\(\)', embed, text)
    return before + text + "\n\n"


def script(name):
    j = JOBS[name]
    code = joined(j["file"]) + f'if __name__ == "__main__":\n    {j["call"]}\n'
    compile(code, name, "exec")
    return code


def build(name):
    j, d = JOBS[name], f"{HERE}/build/{name}"
    os.makedirs(d, exist_ok=True)
    open(f"{d}/run.py", "w").write(script(name))
    owner = lambda q: DATA if q in COLLECT else MODELS
    slug = lambda q: f"airq-{q}" if q in COLLECT else f"airq-worldnet-{q}"
    settings = dict(
        id=f"{ME}/{slug(name)}",
        title=slug(name),
        code_file="run.py",
        language="python",
        kernel_type="script",
        is_private=True,
        enable_gpu=j["gpu"],
        enable_internet=j["internet"],
        dataset_sources=[f"{DATA}/airq-world-series"] if j["dataset"] else [],
        kernel_sources=[f"{owner(q)}/{slug(q)}" for q in j["needs"]],
        competition_sources=[],
        model_sources=[],
    )
    if j["gpu"]:
        settings["machine_shape"] = "NvidiaTeslaT4"  # two GPUs
    json.dump(settings, open(f"{d}/kernel-metadata.json", "w"), indent=1)
    return d


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "list"
    if what == "list":
        for title, part in (("DATA COLLECTION (already done)", COLLECT), ("MODELS", MODEL)):
            print(f"\n{title}")
            for k, j in part.items():
                print(f"  {k:24s}{'2 GPUs' if j['gpu'] else 'CPU':8s}needs: {', '.join(j['needs']) or '-'}")
    elif what == "build":
        print(len([build(k) for k in JOBS]), "jobs written to build/")
    elif what == "push" and len(sys.argv) > 2 and sys.argv[2] in JOBS:
        subprocess.run(["kaggle", "kernels", "push", "-p", build(sys.argv[2])], check=True)
    else:
        sys.exit(__doc__)
