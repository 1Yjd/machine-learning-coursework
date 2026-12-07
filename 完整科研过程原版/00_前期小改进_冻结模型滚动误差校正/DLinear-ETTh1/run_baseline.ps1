param([ValidateSet(96,192,336,720)][int]$Horizon = 96, [string]$Python = 'E:\Users\anaconda3\envs\smart-ship\python.exe')
$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath $Python)) { throw "Python executable missing: $Python" }
$env:MPLBACKEND = 'Agg'
Push-Location (Join-Path $PSScriptRoot 'LTSF-Linear')
try {
    & $Python -u -c "import runpy, sys, torch, time; start=time.perf_counter(); sys.argv[0]='run_longExp.py'; runpy.run_path(sys.argv[0],run_name='__main__'); print('Elapsed seconds:', round(time.perf_counter()-start,2)); print('PyTorch peak allocated MiB:', round(torch.cuda.max_memory_allocated()/1024**2,2))" --is_training 1 --root_path ./dataset/ --data_path ETTh1.csv --model_id "ETTh1_336_$Horizon" --model DLinear --data ETTh1 --features M --seq_len 336 --pred_len $Horizon --enc_in 7 --des Exp --itr 1 --batch_size 32 --learning_rate 0.005 --num_workers 0 2>&1 | Tee-Object -FilePath (Join-Path $PSScriptRoot $(if ($Horizon -eq 96) { "baseline.log" } else { "baseline_$Horizon.log" }))
    if ($LASTEXITCODE -ne 0) { throw "Training exited with code $LASTEXITCODE" }
} finally {
    Pop-Location
}

