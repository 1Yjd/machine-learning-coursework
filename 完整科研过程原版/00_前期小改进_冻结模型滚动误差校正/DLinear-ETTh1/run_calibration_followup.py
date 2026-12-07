"""Follow-up robustness check for the two datasets with the largest pilot gains."""
import json
import pandas as pd
from run_main_table import ROOT,settings,load_series,run
from run_phase_calibration import experiment
if __name__=="__main__":
    out=ROOT/"phase_calibration"/"followup"
    rows=[]
    for name in ("exchange_rate","ili"):
        configs=list(settings(name))
        data,ends=load_series(configs[0])
        for c in configs:
            for seed in (2022,2023):
                root=out/str(seed)
                folder=root/f"{name}_{c.pred_len}"
                path=folder/"result.json"
                if not path.exists():
                    run(name,c,data,ends,seed,root)
                info=json.loads(path.read_text())
                records=experiment(name,c,data,ends,[info["mse"],info["mae"]],folder/"checkpoint.pth",root)
                rows.extend(dict(row,seed=seed) for row in records)
    pd.DataFrame(rows).to_csv(out/"results.csv",index=False)
