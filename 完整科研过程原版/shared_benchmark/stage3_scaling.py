"""Measure route-two v3 inference scaling at fixed lookback and horizon."""
import argparse
import csv
import statistics
from pathlib import Path
import torch
from probe_cuda import check_binding, require_capacity, verify_process_memory
import stage2_runner as b
import stage3_runner as r


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu",type=int,choices=(2,3),default=2)
    args=p.parse_args()
    require_capacity(args.gpu)
    check_binding(args.gpu,torch)
    torch.set_num_threads(2)
    contract=b.read_json(r.SHARED/"data_contract.json")
    records=[]
    for dataset in ("etth1","weather","electricity","traffic"):
        spec=contract[dataset]
        require_capacity(args.gpu)
        raw=b.series(spec,"train")
        H,L,C=720,336,raw.shape[1]
        midpoint=(spec["train_end"]+spec["val_end"]-H)//2
        val_dir=r.out_dir("r2_v3",2021,"full")
        checkpoint=val_dir/"weights"/f"{dataset}_{H}.pt"
        receipt=b.read_json(val_dir/"validation"/f"{dataset}_{H}.json")
        assert receipt["checkpoint_sha256"]==b.file_sha(checkpoint)
        for name,id,ckpt in (("v0",None,b.checkpoint_for(b.ARCHIVE,dataset,H)),
                             ("v3",r.version_dir("r2"),checkpoint)):
            model=b.load_model(id,L,H,C,"full")
            model.load_state_dict(torch.load(ckpt,map_location="cpu",weights_only=True))
            model.cuda().eval()
            for batch in (1,8):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                x=torch.stack([raw[midpoint+i-L:midpoint+i] for i in range(batch)]).cuda()
                with torch.inference_mode():
                    for _ in range(8):
                        model(x)
                    events=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True))
                            for _ in range(36)]
                    for start,end in events:
                        start.record()
                        model(x)
                        end.record()
                    torch.cuda.synchronize()
                samples=sorted(s.elapsed_time(e) for s,e in events)
                records.append(dict(dataset=dataset,channels=C,batch=batch,lookback=L,horizon=H,
                                    version=name,params=sum(p.numel() for p in model.parameters()),
                                    training_trainable_params=(receipt["trainable_params"] if name=="v3"
                                                               else sum(p.numel() for p in model.parameters())),
                                    latency_p50_ms=statistics.median(samples),
                                    latency_p95_ms=samples[int(.95*len(samples))],
                                    allocated_peak_mib=torch.cuda.max_memory_allocated()/2**20,
                                    physical_process_mib=verify_process_memory(),gpu=args.gpu,
                                    source_checkpoint_sha256=b.file_sha(ckpt)))
                del x
            del model
        del raw
    route,=r.ROOT.glob("02_路线*")
    path=route/"results"/"gpu_scaling.csv"
    with path.open("x",newline="",encoding="utf-8-sig") as f:
        out=csv.DictWriter(f,fieldnames=list(records[0]))
        out.writeheader()
        out.writerows(records)
    print(path,len(records))

if __name__=="__main__":
    main()
