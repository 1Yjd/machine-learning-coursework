"""Apply the same calibration gains and selection rule to raw-history baselines."""
import pandas as pd
from run_phase_calibration import DEST,PERIOD,ROOT,experiment,load_series,settings
if __name__=="__main__":
    folder=DEST/"level_control"
    folder.mkdir(exist_ok=True)
    refs=pd.read_csv(ROOT/"main_table_results.csv").set_index(["dataset","horizon"])
    rows=[]
    for name in PERIOD:
        configs=list(settings(name))
        data,ends=load_series(configs[0])
        for c in configs:
            line=refs.loc[(name,c.pred_len)]
            rows.extend(experiment(name,c,data,ends,line[["MSE","MAE"]].values,dest=folder,use_levels=True))
            print(name,c.pred_len,flush=True)
    pd.DataFrame(rows).to_csv(folder/"results.csv",index=False)
