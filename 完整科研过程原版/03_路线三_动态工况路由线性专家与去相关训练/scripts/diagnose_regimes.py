"""CPU-only validation diagnostics; no training, no test read.

Run: python scripts/diagnose_regimes.py --shared ../shared_benchmark
--cache ../shared_benchmark/validation_cache --output results --figures figures
The shared validation_v0.read_series helper must return train-only standardized
values THROUGH validation, dates, train_end, val_end, channel_names.
"""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import numpy as np

CANONICAL = {'etth1':'ETTh1','etth2':'ETTh2','ettm1':'ETTm1','ettm2':'ETTm2',
             'electricity':'Electricity','traffic':'Traffic','weather':'Weather',
             'exchange':'Exchange','exchange_rate':'Exchange','ili':'ILI'}
PERIOD = {'ETTh1':24,'ETTh2':24,'ETTm1':96,'ETTm2':96,'Electricity':24,
          'Traffic':24,'Weather':144,'Exchange':0,'ILI':52}

def finite_mean(x):
    x = np.asarray(x); x = x[np.isfinite(x)]
    return float(x.mean()) if x.size else None

def corr(a,b):
    a=a-a.mean(axis=0); b=b-b.mean(axis=0)
    den=np.sqrt(np.sum(a*a,axis=0)*np.sum(b*b,axis=0))
    good=den>1e-12
    return finite_mean(np.sum(a*b,axis=0)[good]/den[good])

def dynamics(p,y):
    # Shared windowed spectrum; HF is >=0.25 cycles/sample, not a dataset period.
    h=p.shape[1]; win=np.hanning(h)[None,:,None]
    fp=np.fft.rfft((p-p.mean(axis=1,keepdims=True))*win,axis=1)
    fy=np.fft.rfft((y-y.mean(axis=1,keepdims=True))*win,axis=1)
    band=np.fft.rfftfreq(h)>=.25
    yp=float(np.mean(np.abs(fy[:,band,:])**2))
    yd=float(np.mean(np.diff(y,axis=1)**2))
    return {'hf_power_ratio':float(np.mean(np.abs(fp[:,band,:])**2)/yp) if yp>1e-12 else None,
            'diff_power_ratio':float(np.mean(np.diff(p,axis=1)**2)/yd) if yd>1e-12 else None,
            'diff_mse':float(np.mean((np.diff(p,axis=1)-np.diff(y,axis=1))**2)),
            'hf_complex_mse':float(np.mean(np.abs(fp[:,band,:]-fy[:,band,:])**2)),
            'adjacent_horizon_residual_corr':corr((p-y)[:,:-1,:],(p-y)[:,1:,:])}

def block_ratio_interval(err,groups,seed=20261204):
    # Descriptive moving-block resampling. Sparse/overlapping origins do not yield
    # formal independence or significance; use only as stability interval.
    n=len(err); block=max(2,int(np.ceil(np.sqrt(n))))
    rng=np.random.default_rng(seed); ratios=[]
    for _ in range(500):
        ii=np.concatenate([(s+np.arange(block))%n for s in rng.integers(n,size=int(np.ceil(n/block)))])[:n]
        lo=err[ii][groups[ii]==0]; hi=err[ii][groups[ii]==2]
        if lo.size and hi.size and lo.mean()>0: ratios.append(hi.mean()/lo.mean())
    return np.quantile(ratios,[.025,.975]).tolist() if ratios else [None,None]

def write_csv(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--shared',type=Path,required=True)
    ap.add_argument('--cache',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--figures',type=Path,required=True);a=ap.parse_args()
    for d in [a.output,a.figures]:d.mkdir(parents=True,exist_ok=True)
    spec=importlib.util.spec_from_file_location('validation_v0',a.shared/'validation_v0.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    sums=[];strata=[];origins=[];issues=[];series_cache={}
    paths=sorted(a.cache.glob('*.npz'),key=lambda p:(p.stem.rsplit('_',1)[0],int(p.stem.rsplit('_',1)[1])))
    if not paths:raise FileNotFoundError('No validation NPZ cache: '+str(a.cache))
    for path in paths:
        dataset_key,hs=path.stem.rsplit('_',1)
        if not hs.isdigit():continue
        dataset=CANONICAL.get(dataset_key.lower(),dataset_key);h=int(hs);l=104 if dataset=='ILI' else 336
        if dataset not in series_cache:series_cache[dataset]=module.read_series(a.shared,dataset_key.lower())
        z,dates,train_end,val_end,names=series_cache[dataset]
        z=np.asarray(z,dtype=np.float64);dates=np.asarray(dates)
        if len(z)>val_end:raise ValueError('Helper exposed test rows: '+dataset)
        with np.load(path,allow_pickle=False) as f:
            starts=f['starts'].astype(int);p=f['preds'].astype(np.float64);y=f['truth'].astype(np.float64)
            checkpoint_hash=str(f['checkpoint_sha256']) if 'checkpoint_sha256' in f else 'unknown'
        if p.shape!=y.shape or p.shape[1]!=h or p.shape[2]!=z.shape[1]:raise ValueError('Shape: '+path.name)
        if np.any(starts<train_end) or np.any(starts+h>val_end):raise ValueError('Non-validation origin')
        if not np.all(np.diff(starts)>0):raise ValueError('Origins must be chronological and unique')
        # This verifies cache alignment; cannot certify the checkpoint training history.
        aligned=np.stack([z[t:t+h] for t in starts])
        if not np.allclose(aligned,y,rtol=1e-4,atol=1e-4):raise ValueError('Truth/scaler alignment: '+path.name)
        x=np.stack([z[t-l:t] for t in starts])
        # Thresholds exclusively from admissible training windows; fixed <=1024 grid.
        train_origins=np.unique(np.linspace(l,train_end,min(1024,train_end-l+1),dtype=int))
        train_vol=np.array([np.sqrt(np.mean(np.diff(z[t-l:t],axis=0)**2)) for t in train_origins])
        q1,q3=np.quantile(train_vol,[.25,.75])
        vol=np.sqrt(np.mean(np.diff(x,axis=1)**2,axis=(1,2)))
        groups=np.where(vol<q1,0,np.where(vol>q3,2,1));e=np.mean((p-y)**2,axis=(1,2))
        persist=np.repeat(x[:,-1:,:],h,axis=1)
        mean=np.repeat(x.mean(axis=1,keepdims=True),h,axis=1)
        models={'DLinear':p,'LastValue':persist,'InputMean':mean}
        period=PERIOD.get(dataset,0)
        if 0<period<=l:
            models['SeasonalNaive']=np.stack([z[t-period+(np.arange(h)%period)] for t in starts])
        for model,pred in models.items():
            row={'dataset':dataset,'horizon':h,'input_length':l,'model':model,'origins':len(starts),
                 'channels':p.shape[2],'checkpoint_sha256':checkpoint_hash if model=='DLinear' else '',
                 'mse':float(np.mean((pred-y)**2)),'mae':float(np.mean(np.abs(pred-y)))}
            row.update(dynamics(pred,y));sums.append(row)
            for g,label in enumerate(['low','middle','high']):
                mask=groups==g
                strata.append({'dataset':dataset,'horizon':h,'model':model,'stratum_type':'input_vol',
                               'stratum':label,'n':int(mask.sum()),'mse':float(np.mean((pred[mask]-y[mask])**2)) if mask.any() else None,
                               'train_q25':q1,'train_q75':q3})
        low=e[groups==0];high=e[groups==2]
        ratio=float(high.mean()/low.mean()) if low.size and high.size and low.mean()>0 else None
        ci=block_ratio_interval(e,groups)
        sums[-len(models)].update({'high_low_vol_mse_ratio':ratio,'ratio_stability_lo':ci[0],'ratio_stability_hi':ci[1],
                                  'n_low_vol':len(low),'n_high_vol':len(high),'adequate_vol_tails':min(len(low),len(high))>=8})
        if min(len(low),len(high))<8:issues.append({'case':path.stem,'issue':'input-vol tail has fewer than 8 origins; ratio unstable'})
        # Calendar group assigned from forecast origin; hour is meaningful only subdaily.
        from pandas import to_datetime
        dts=[to_datetime(str(dates[t])).to_pydatetime() for t in starts]
        calendar={'weekday':np.array([d.weekday() for d in dts])}
        if dataset in ['ETTh1','ETTh2','ETTm1','ETTm2','Electricity','Traffic','Weather']:
            calendar['hour']=np.array([d.hour for d in dts])
        for typ,labels in calendar.items():
            for label in np.unique(labels):
                mask=labels==label
                strata.append({'dataset':dataset,'horizon':h,'model':'DLinear','stratum_type':typ,
                               'stratum':int(label),'n':int(mask.sum()),'mse':float(e[mask].mean())})
        for i,t in enumerate(starts):
            origins.append({'dataset':dataset,'horizon':h,'origin':int(t),'date':str(dates[t]),
                            'input_vol':vol[i],'input_vol_group':['low','middle','high'][groups[i]],'mse':e[i]})
    write_csv(a.output/'validation_regime_summary.csv',sums)
    write_csv(a.output/'validation_regime_strata.csv',strata)
    write_csv(a.output/'validation_origin_metrics.csv',origins)
    (a.output/'diagnostic_metadata.json').write_text(json.dumps({'split':'validation only','training':False,
        'gpu':False,'cache_cases':len(paths),'limitations':['uniform <=48 origins per case; descriptive sample',
        'overlapping targets induce dependence','HF attenuation can be optimal conditional-mean behavior',
        'adjacent-horizon residual correlation is unconditional and descriptive, not partial correlation given X'],
        'issues':issues},ensure_ascii=False,indent=2),encoding='utf-8')
    try:
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        rows=[r for r in sums if r['model']=='DLinear'];labels=[f"{r['dataset']}/{r['horizon']}" for r in rows]
        fig,ax=plt.subplots(1,2,figsize=(15,5),layout='constrained')
        xx=np.arange(len(rows))
        for key,name in [('hf_power_ratio','HF power'),('diff_power_ratio','First-difference power')]:
            ax[0].plot(xx,[r[key] if r[key] is not None else np.nan for r in rows],'.-',label=name)
        ax[0].axhline(1,color='gray',ls='--');ax[0].set_ylabel('Prediction / truth power');ax[0].legend()
        adequate=np.array([r['adequate_vol_tails'] for r in rows])
        yy=np.array([r.get('high_low_vol_mse_ratio') or np.nan for r in rows])
        ax[1].plot(xx[adequate],yy[adequate],'.',label='Both tails n >= 8')
        ax[1].plot(xx[~adequate],yy[~adequate],'x',color='gray',label='Sparse tails: unstable')
        ax[1].legend()
        ax[1].axhline(1,color='gray',ls='--');ax[1].set_ylabel('High / low input-volatility MSE')
        for aa in ax:aa.set_xticks(xx,labels,rotation=90,fontsize=7);aa.grid(alpha=.2)
        fig.suptitle('Frozen DLinear: sampled chronological validation origins (descriptive)')
        fig.savefig(a.figures/'validation_regime_diagnostics.png',dpi=160);plt.close(fig)
    except ImportError:pass
    print(json.dumps({'cases':len(paths),'summary_rows':len(sums),'issues':len(issues)}))

if __name__=='__main__':main()
