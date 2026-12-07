"""Verify saved checkpoints with the upstream test dataset and write the Table 2 comparison."""
import csv
import json
from pathlib import Path
import re

import numpy as np
import torch

from run_main_table import ROOT, REPO, OUT, Model, settings
from data_provider.data_factory import data_dict

PAPER = {
    "etth1": [(0.375,.399),(.405,.416),(.439,.443),(.472,.490)],
    "etth2": [(.289,.353),(.383,.418),(.448,.465),(.605,.551)],
    "ettm1": [(.299,.343),(.335,.365),(.369,.386),(.425,.421)],
    "ettm2": [(.167,.260),(.224,.303),(.281,.342),(.397,.421)],
    "electricity": [(.140,.237),(.153,.249),(.169,.267),(.203,.301)],
    "exchange_rate": [(.081,.203),(.157,.293),(.305,.414),(.643,.601)],
    "traffic": [(.410,.282),(.423,.287),(.436,.296),(.466,.315)],
    "weather": [(.176,.237),(.220,.282),(.265,.319),(.323,.362)],
    "ili": [(2.215,1.081),(1.963,.963),(2.130,1.024),(2.368,1.096)],
}

def verify(name,c):
    h = c.pred_len
    dset = data_dict[c.data](root_path=str(REPO/"dataset"),data_path=c.file,
        flag="test",size=(c.seq_len,18 if name=="ili" else 48,h),features="M",timeenc=1)
    if name == "etth1":
        log = (ROOT/("baseline.log" if h==96 else f"baseline_{h}.log")).read_text(encoding="utf-8-sig")
        mse,mae = map(float,re.search(r"mse:([\d.]+), mae:([\d.]+)",log).groups())
        ckpt = next((REPO/"checkpoints").glob(f"ETTh1_336_{h}_*/checkpoint.pth"))
    else:
        folder = OUT / f"{name}_{h}"
        info = json.loads((folder/"result.json").read_text())
        mse,mae = info["mse"],info["mae"]
        ckpt = folder / "checkpoint.pth"
    model = Model(c).cuda().eval()
    model.load_state_dict(torch.load(ckpt,weights_only=True))
    total_square = total_abs = count = 0
    # Read the official test windows in batches; accumulate independently in NumPy.
    with torch.inference_mode():
        for first in range(0,len(dset),c.batch):
            batch = [dset[i] for i in range(first,min(first+c.batch,len(dset)))]
            x = torch.from_numpy(np.stack([v[0] for v in batch])).float().cuda()
            y = np.stack([v[1][-h:] for v in batch]).astype(np.float32)
            residual = model(x).cpu().numpy()-y
            total_square += np.square(residual).sum(dtype=np.float64)
            total_abs += np.abs(residual).sum(dtype=np.float64)
            count += residual.size
    assert count == len(dset)*h*c.enc_in
    assert np.allclose((total_square/count,total_abs/count),(mse,mae),rtol=0,atol=2e-5), (name,h,total_square/count,mse)
    return mse,mae,len(dset)

if __name__ == "__main__":
    rows = []
    for name,reference in PAPER.items():
        for c,(ref_mse,ref_mae) in zip(settings(name),reference):
            mse,mae,windows = verify(name,c)
            rows.append((name,c.seq_len,c.pred_len,windows,mse,mae,ref_mse,ref_mae,mse-ref_mse,mae-ref_mae))
            print(name,c.pred_len,"verified",flush=True)
    assert len(rows) == 36
    with (ROOT/"main_table_results.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.writer(f)
        writer.writerow(["dataset","lookback","horizon","test_windows","MSE","MAE","paper_MSE","paper_MAE","delta_MSE","delta_MAE"])
        writer.writerows(rows)

