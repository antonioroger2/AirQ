"""builds and pushes the worldwide collection kernels: python3 make_world.py smoke | full"""
import json, os, subprocess, sys
a = open("s2_bands13_extract.py").read().split('if __name__ == "__main__"')[0]; b = open("world_extract.py").read(); smoke = sys.argv[1] == "smoke"
for s in ([0] if smoke else [0, 1, 2]):
    d = f"kaggle_world/{'smoke' if smoke else s}"; os.makedirs(d, exist_ok=True); k = "airq-world-smoke" if smoke else f"airq-world-{s}"; src = a + f"\nSHARD, LIMIT = {s}, {10 if smoke else None}\n" + (b.replace("LIMIT)", "LIMIT)") if not smoke else b.replace("SHARD, 3, 10, 10.5", "SHARD, 3, 5, 10.5")); compile(src, k, "exec"); open(f"{d}/world.py", "w").write(src)
    json.dump(dict(id=f"antonioroger2/{k}", title=k.replace("-", " ").replace("airq", "AirQ"), code_file="world.py", language="python", kernel_type="script", is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=True, dataset_sources=[], competition_sources=[], kernel_sources=[], model_sources=[]), open(f"{d}/kernel-metadata.json", "w"))
    print(subprocess.run(["kaggle", "kernels", "push", "-p", d], capture_output=True, text=True).stdout.strip()[-160:])
