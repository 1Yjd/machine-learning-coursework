"""Produce validation-only summaries for the frozen Stage 4 policies."""
import argparse
import json
from statistics import mean

from stage4_runner import (SHARED, TRAIN_ARMS, STD_ARMS, DESIGNS, metric_path, required, r3_choose)
from stage2_runner import read_json, write_json
from stage3_runner import out_dir

CASES={
    1:("electricity_96","ettm1_192","weather_96","etth2_720","exchange_rate_720"),
    2:("traffic_96","traffic_336","exchange_rate_336","exchange_rate_720","ili_60"),
    3:("etth2_192","exchange_rate_720","traffic_720","electricity_96","weather_96")
}


def summarize(i,contract):
    found={}
    arms=TRAIN_ARMS[i]
    for seed in (2021,2022,2023):
        found[seed]={}
        for key in sorted(required(contract,seed)):
            paths={l:metric_path(l,seed,"validation",key) for l in arms}
            if not all(p.exists() for p in paths.values()):
                continue
            vals={l:read_json(p) for l,p in paths.items()}
            if i==3:
                label,reason=r3_choose(vals["r3_mse"],vals["r3_s11"])
            else:
                label=STD_ARMS[i]
                reason=vals[label]["gate"]
            r=vals[label]
            prior_label=("r1_v3","r2_v3","r3_s11")[i-1]
            v3=read_json(out_dir(prior_label,seed,"full")/"validation"/f"{key}.json")
            v0=read_json(out_dir("v0_mse",seed,"full")/"validation"/f"{key}.json")
            row=dict(candidate=label,reason=reason,weights=r["weights"],mse=r["MSE"],mae=r["MAE"],
                     baseline=v0["MSE"],v3=v3["MSE"],baseline_mae=v0["MAE"],
                     mse_gain=100*(1-r["MSE"]/v0["MSE"]),mae_gain=100*(1-r["MAE"]/v0["MAE"]),
                     params=r["params"],trainable_params=r["trainable_params"],
                     peak=r["physical_peak_mib"],trained_s=r["train_seconds"],calibration_s=r["calibration_seconds"],
                     summary=r["summary"])
            if i==3:
                a,b=vals["r3_mse"],vals["r3_s11"]
                row["mse_arm"]={"MSE":a["MSE"],"MAE":a["MAE"],"shape":a["summary"]["full"]["stats"]}
                row["joint_arm"]={"MSE":b["MSE"],"MAE":b["MAE"],"shape":b["summary"]["full"]["stats"]}
            found[seed][key]=row
    full=list(found[2021].values())
    if i==1:
        enabled=lambda x:any(x["weights"])
    elif i==2:
        enabled=lambda x:x["weights"]>0
    else:
        enabled=lambda x:x["candidate"]=="r3_s11"
    digest={"size":{s:len(found[s]) for s in found},
            "main_active":sum(enabled(x) for x in full),
            "main_purged_support":sum("early" in x["summary"] and "late" in x["summary"] for x in full)}
    if full:
        digest.update({name:mean(x[name] for x in full) for name in ("mse","mae","mse_gain","mae_gain")})
        digest["versus_v3_pct"]=mean(100*(1-x["mse"]/x["v3"]) for x in full)
        digest["by_dataset_mse_gain"]={d:mean(found[2021][k]["mse_gain"] for k in found[2021]
            if k.rsplit("_",1)[0]==d) for d in sorted({k.rsplit("_",1)[0] for k in found[2021]})}
        digest["peak_mib"]=max(x["peak"] for x in full)
    digest["same_seed_panel"]={}
    reps=required(contract,2022)
    for seed,res in found.items():
        selected=[res[k] for k in sorted(reps&res.keys())]
        digest["same_seed_panel"][seed]=dict(coverage=len(selected),
            mse_gain=mean(x["mse_gain"] for x in selected) if selected else None,
            mae_gain=mean(x["mae_gain"] for x in selected) if selected else None)
    digest["fixed_cases"]={k:{n:v for n,v in found[2021][k].items()
                                if n in ("mse","baseline","v3","weights","candidate","summary","reason")} 
                            for k in CASES[i] if k in found[2021]}
    return digest,found


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    contract=read_json(SHARED/"data_contract.json")
    payload={}
    for i in DESIGNS:
        summary,full=summarize(i,contract)
        pending=sum(summary["size"].values())<84
        if args.write and pending:
            raise ValueError((i,summary["size"]))
        payload[str(i)]={"summary":summary,"cases":full}
        print(i,json.dumps({k:v for k,v in summary.items() if k!="fixed_cases"}))
    if args.write:
        write_json(SHARED/"stage4_validation_only.json",payload)


if __name__=="__main__":
    main()
