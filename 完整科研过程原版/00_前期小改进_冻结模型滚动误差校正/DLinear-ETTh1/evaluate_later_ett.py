"""Evaluate the locked choices on later ETT timestamps outside the paper split."""
import json
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from run_structured_forecast import RESULT,DEST,REPO,PERIOD,settings,score,load_model,digest

@torch.inference_mode()
def main():
    choices=json.loads((RESULT/"locked_choices.json").read_text())
    rows=[]
    for name in ("etth1","etth2","ettm1","ettm2"):
        scale=4 if name.startswith("ettm") else 1
        start=14400*scale
        configs=list(settings(name))
        frame=pd.read_csv(REPO/"dataset"/configs[0].file)
        vals=frame.drop(columns="date").to_numpy(dtype="float64")
        scaler=StandardScaler().fit(vals[:8640*scale])
        data=torch.from_numpy(scaler.transform(vals).astype("float32")).cuda()
        assert np.isfinite(vals).all() and len(vals)>start+720
        for c in configs:
            key=f"{name}_{c.pred_len}"
            info=choices[key]
            path=RESULT/f"{key}.pt"
            assert digest(path)==info["sha256"]
            methods=list(dict.fromkeys(["base","previous",info["method"]]))
            weights=torch.load(path,weights_only=True,map_location="cpu")
            prev=torch.load(DEST/f"{key}.pt",weights_only=True,map_location="cpu")
            _,metrics=score(data,c,start,len(vals),PERIOD[name],load_model(name,c),weights,prev,methods)
            for method,(mse,mae) in zip(methods,metrics):
                rows.append(dict(dataset=name,horizon=c.pred_len,start=frame.date.iloc[start],end=frame.date.iloc[-1],
                                 windows=len(frame)-start-c.pred_len+1,method=method,chosen=info["method"],mse=mse,mae=mae))
            print(key,flush=True)
    pd.DataFrame(rows).to_csv(RESULT/"later_ett.csv",index=False)

if __name__=="__main__":
    main()
