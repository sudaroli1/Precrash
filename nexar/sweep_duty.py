import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import pandas as pd
import controls, duty
from train_eval import build_metadata_only, build_sighted, OUT, FEAT

man = pd.read_csv(OUT / "manifest.csv", dtype={"id": str})
have = {p.stem for p in FEAT.glob("*.npz")}
man = man[(man.split != "unused") & (man.id.isin(have))].reset_index(drop=True)
te = man[man.split == "test"].reset_index(drop=True)

subs = {n: controls.build(n, te) for n in
        ("constant_0.51", "ramp_0_to_1", "step_at_50pct", "never_crosses_0.49")}
subs["metadata_only"] = build_metadata_only(man)
_, subs["sighted_causal"] = build_sighted(man)

CAPS = [0.002, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20]
print(f"{'submission':24s}" + "".join(f"{c*100:7.1f}%" for c in CAPS))
print(f"{'  (alarm min/hour)':24s}" + "".join(f"{c*60:7.2f} " for c in CAPS))
print("-" * (24 + 8*len(CAPS)))
for name, cur in subs.items():
    row = f"{name:24s}"
    for c in CAPS:
        d = duty.evaluate(cur, te, duty_cap=c)
        row += f"{d[f'coverage@duty{int(c*100)}']:7.3f}" if f'coverage@duty{int(c*100)}' in d \
               else f"{list(d.values())[1]:7.3f}"
    print(row)
