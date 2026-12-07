"""Re-evaluate the selected rolling calibration without rewriting saved results."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from run_structured_forecast import (
    DEST, PERIOD, RESULT, load_model, load_series, score, settings
)

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"shared_benchmark"))
from device import check_binding, require_capacity, verify_process_memory


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu",required=True,type=int,choices=(2,3))
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(2)
    require_capacity(args.gpu)
    check_binding(args.gpu,torch)
    choices=json.loads((RESULT/"locked_choices.json").read_text(encoding="utf-8"))
    locked=pd.read_csv(RESULT/"标准测试逐项结果.csv").set_index(["dataset","horizon"])
    rows=[]
    with torch.inference_mode():
        for name,period in PERIOD.items():
            configs=list(settings(name))
            values,ends=load_series(configs[0])
            for c in configs:
                require_capacity(args.gpu)
                key=f"{name}_{c.pred_len}"
                method=choices[key]["method"]
                paths=(RESULT/f"{key}.pt",DEST/f"{key}.pt")
                weights,previous=[torch.load(p,weights_only=True,map_location="cpu") for p in paths]
                model=load_model(name,c)
                methods=list(dict.fromkeys(("base",method)))
                _,obs=score(values,c,ends[1],ends[2],period,model,weights,previous,methods)
                ref=locked.loc[(name,c.pred_len)]
                expected=np.array([[ref["base_mse"],ref["base_mae"]],[ref["new_mse"],ref["new_mae"]]])
                paired=np.vstack((obs[0],obs[-1]))
                np.testing.assert_allclose(paired,expected,rtol=0,atol=3e-5,err_msg=key)
                record=dict(case=key,method=method,model_MSE=float(obs[-1,0]),model_MAE=float(obs[-1,1]),
                            max_abs_error=float(np.abs(paired-expected).max()),peak_mib=verify_process_memory())
                rows.append(record)
                print(json.dumps(record),flush=True)
                del model
                torch.cuda.empty_cache()
            del values
    assert len(rows)==36
    if args.output:
        args.output.write_text(json.dumps(rows,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
