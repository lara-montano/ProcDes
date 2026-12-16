"""Re-corre SOLO differential evolution con la poblacion corregida y actualiza
`results/baselines.csv`. Ver el docstring de `run_de` para la causa."""
import time
import pandas as pd
from la1.portfolio import batch, column, flash, hen, reactor, sthe
from run_baselines import RESULTS, N_SEEDS, budget_for, run_de

instances = []
for mod in (sthe, hen, column, reactor, flash, batch):
    instances += mod.load_all()
    keep, _ = mod.load_variants(8)
    instances += keep

rows, t0 = [], time.time()
for k, inst in enumerate(instances, 1):
    b = budget_for(inst.d)
    for seed in range(N_SEEDS):
        rows.append({"instance": inst.name, "domain": inst.domain, "d": inst.d,
                     "budget": b, "optimizer": "DE", "seed": seed,
                     "best": run_de(inst, b, seed)})
    if k % 20 == 0:
        print(f"  [{k}/{len(instances)}] {(time.time()-t0)/60:.1f} min", flush=True)

new = pd.DataFrame(rows)
old = pd.read_csv(RESULTS / "baselines.csv")
merged = pd.concat([old[old.optimizer != "DE"], new], ignore_index=True)
merged.to_csv(RESULTS / "baselines.csv", index=False)
print(f"DE re-corrido: {len(new)} filas. Total {len(merged)}.")
