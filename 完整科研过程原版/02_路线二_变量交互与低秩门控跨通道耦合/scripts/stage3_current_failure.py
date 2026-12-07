"""Post-hoc validation failure decomposition, with train-standardized units."""
import csv
import json
from pathlib import Path
import torch
from stage3_channel_cases import SHARED, ROOT, V3, record, read_series, version, load, write


@torch.inference_mode()
def main():
    ds,h,L="traffic",96,336
    m=record(V3,f"{ds}_{h}")
    reference=record(SHARED/"stage2_v0/full",f"{ds}_{h}")
    # Explicit selection: worst macro cell on the full 36-case main validation table.
    cases=json.loads((SHARED/"data_contract.json").read_text())
    scores={(d,k):record(V3,f"{d}_{k}")["MSE"]/record(SHARED/"stage2_v0/full",f"{d}_{k}")["MSE"]
            for d,item in cases.items() for k in item["horizons"]}
    assert max(scores,key=scores.get)==(ds,h)
    values,_,first,end,names=read_series(SHARED,ds)
    x=torch.from_numpy(values)
    c=len(names)
    model=load(version("v3_lag_stabilized",L,h,c),V3/"weights"/f"{ds}_{h}.pt",m["checkpoint_sha256"])
    # Columns: base error squared, model error squared, signed alignment cost,
    # correction energy, proportion of strictly opposed oracle corrections.
    sums=torch.zeros(h,c,5,dtype=torch.float64)
    with torch.inference_mode():
        for origin in torch.arange(first,end-h+1).split(2):
            batch=x[origin[:,None]+torch.arange(-L,0)]
            y=x[origin[:,None]+torch.arange(h)]
            base,delta,_,_,_=model.components(batch)
            e=(base.transpose(1,2)-y).double()
            d=delta.transpose(1,2).double()
            sums[:,:,0]+=e.square().sum(0)
            sums[:,:,1]+=(e+d).square().sum(0)
            sums[:,:,2]+=(2*e*d).sum(0)
            sums[:,:,3]+=d.square().sum(0)
            sums[:,:,4]+=(e*d>0).sum(0)
    origins=end-h-first+1
    means=sums.mean((0,1))/origins
    assert abs(float(means[0])-reference["MSE"])<2e-5
    assert abs(float(means[1])-m["MSE"])<2e-5
    assert torch.allclose(means[1]-means[0],means[2]+means[3])
    damaged=(sums[:,:,1].sum(0)>sums[:,:,0].sum(0))
    summary=[]
    for name,a,b in (("all",0,h),("near",0,32),("middle",32,64),("far",64,96)):
        arr=sums[a:b].mean((0,1))/origins
        summary.append(dict(dataset=ds,H=h,segment=name,first_lead=a+1,last_lead=b,
                            windows=origins,channels=c,anchor_mse=float(arr[0]),v3_mse=float(arr[1]),
                            change_mse=float(arr[1]-arr[0]),signed_alignment_term=float(arr[2]),
                            correction_energy=float(arr[3]),wrong_direction_fraction=float(arr[4]),
                            harmed_channels=int((sums[a:b,:,1].sum(0)>sums[a:b,:,0].sum(0)).sum())))
    write(ROOT/"results/stage3_validation_traffic_failure.csv",summary)
    print(summary)


if __name__=="__main__":
    torch.set_num_threads(2)
    main()
