"""Exploratory post-hoc fixed 50/50 forecast blend; choices stay locked."""
import json
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from run_structured_forecast import RESULT,DEST,REPO,PERIOD,settings,load_model,load_series,digest,score

@torch.inference_mode()
def main():
    choices=json.loads((RESULT/"locked_choices.json").read_text())
    rows=[]
    for name,period in PERIOD.items():
        configs=list(settings(name))
        data,ends=load_series(configs[0])
        periods=[("standard",data,ends[1],ends[2])]
        if name.startswith("ett"):
            frame=pd.read_csv(REPO/"dataset"/configs[0].file)
            raw=frame.drop(columns="date").to_numpy(float)
            normalized=StandardScaler().fit(raw[:ends[0]]).transform(raw)
            periods.append(("later",torch.from_numpy(normalized.astype("float32")).cuda(),ends[2],len(frame)))
        for c in configs:
            key=f"{name}_{c.pred_len}"
            path=RESULT/f"{key}.pt"
            assert choices[key]["sha256"]==digest(path)
            chosen=choices[key]["method"]
            weights=torch.load(path,map_location="cpu",weights_only=True)
            old=torch.load(DEST/f"{key}.pt",map_location="cpu",weights_only=True)
            model=load_model(name,c)
            for period_name,s,start,stop in periods:
                _,v=score(s,c,start,stop,period,model,weights,old,["blend"],blend_with=chosen)
                rows.append(dict(dataset=name,horizon=c.pred_len,period=period_name,mse=v[0,0],mae=v[0,1]))
            print(key,flush=True)
    pd.DataFrame(rows).to_csv(RESULT/"blend.csv",index=False)
if __name__=="__main__":
    main()
