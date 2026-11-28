import json, os
for f in sorted(os.listdir("notebooks")):
    if not f.endswith(".ipynb"):
        continue
    try:
        with open(f"notebooks/{f}", encoding="utf-8") as fh:
            nb = json.load(fh)
        print(f"OK {f}: {len(nb['cells'])} cells")
    except Exception as e:
        print(f"ERR {f}: {e}")
