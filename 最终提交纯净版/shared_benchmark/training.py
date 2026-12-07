"""Fixed-shape CUDA Graph acceleration for the unchanged training loop with injected training-only objective."""
import inspect

import numpy as np
import torch

from device import verify_process_memory


def train_graph(model, values, case, horizon, batch, lr, micro, past, future, benchmark, gpu, objective):
    from benchmark import EPOCHS, PATIENCE, loader

    train_end, val_end = case["train_end"], case["val_end"]
    train_iter = loader(case["lookback"], train_end - horizon, batch, shuffle=True)
    val_iter = loader(train_end, val_end - horizon, batch, shuffle=True)
    train_size = min(batch, train_end - horizon - case["lookback"] + 1)
    val_size = min(batch, val_end - horizon - train_end + 1)
    rate = torch.tensor(lr, device="cuda")
    optimizer = torch.optim.Adam(model.parameters(), lr=rate, capturable=True)
    train_origins = torch.full((train_size,), case["lookback"], device="cuda", dtype=torch.int64)
    val_origins = torch.full((val_size,), train_end, device="cuda", dtype=torch.int64)
    total = torch.zeros((), dtype=torch.float64, device="cuda")

    def update():
        optimizer.zero_grad(set_to_none=False)
        for group in train_origins.split(micro):
            x = values[group[:, None] + past]
            y = values[group[:, None] + future]
            loss = objective(x, y)
            (loss * (len(group) / train_size)).backward()
        optimizer.step()

    @torch.inference_mode()
    def score():
        for group in val_origins.split(micro):
            x = values[group[:, None] + past]
            y = values[group[:, None] + future]
            total.add_((model(x) - y).square().mean() * (len(group) / val_size))

    initial = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    warm = torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        model.train()
        for _ in range(3):
            update()
        model.eval()
        score()
    torch.cuda.current_stream().wait_stream(warm)
    with torch.no_grad():
        model.load_state_dict(initial)
        for per_param in optimizer.state.values():
            for tensor in per_param.values():
                if isinstance(tensor, torch.Tensor):
                    tensor.zero_()
    optimizer.zero_grad(set_to_none=False)
    torch.cuda.synchronize()
    training = torch.cuda.CUDAGraph()
    validating = torch.cuda.CUDAGraph()
    model.train()
    with torch.cuda.graph(training):
        update()
    model.eval()
    with torch.cuda.graph(validating):
        score()
    torch.cuda.synchronize()

    physical_peak = verify_process_memory()
    state, best, best_epoch, history = None, float("inf"), 0, []
    for epoch in range(1, EPOCHS + 1):
        batches = torch.stack(list(train_iter)).cuda()
        model.train()
        for origins in batches.unbind():
            train_origins.copy_(origins)
            training.replay()
        del batches
        model.eval()
        total.zero_()
        batches = torch.stack(list(val_iter)).cuda()
        for origins in batches.unbind():
            val_origins.copy_(origins)
            validating.replay()
        del batches
        iter(torch.utils.data.DataLoader(range(1), batch_size=1, num_workers=0))
        validation_loss = total.item() / len(val_iter)
        if not np.isfinite(validation_loss):
            raise ValueError("Nonfinite early stopping validation loss")
        history.append(validation_loss)
        if validation_loss <= best:
            best, best_epoch = validation_loss, epoch
            state = {path: value.detach().to("cpu", copy=True) for path, value in model.state_dict().items()}
        physical_peak = max(physical_peak, verify_process_memory())
        print("EPOCH", benchmark, epoch, f"{validation_loss:.7f}", "NVML_MiB", physical_peak, "cuda_graph", flush=True)
        if epoch - best_epoch >= PATIENCE:
            break
        rate.fill_(lr * 0.5 ** (epoch - 1))
    model.load_state_dict(state)
    torch.cuda.synchronize()
    return history, best_epoch, physical_peak


def spectral_mean(error):
    horizon=error.shape[1]
    amp=torch.fft.rfft(error.transpose(1,2).contiguous(),norm="ortho").abs()
    pairs=amp[...,1:-1] if horizon%2==0 else amp[...,1:]
    return (amp.sum()+pairs.sum())/error.numel()


@torch.no_grad()
def loss_scales(values,end,lookback,horizon,micro):
    starts=torch.linspace(lookback,end-horizon,min(128,end-horizon-lookback+1),
                         device=values.device).long()
    future=torch.arange(horizon,device=values.device)
    sf=values.new_zeros(())
    sd=values.new_zeros(())
    for group in starts.split(micro):
        y=values[group[:,None]+future]
        sf+=spectral_mean(y)*len(group)
        sd+=y.diff(dim=1).abs().mean()*len(group)
    return (sf/len(starts)).clamp_min(1e-3),(sd/len(starts)).clamp_min(1e-3)


def training_objective(model,args,sf,sd):
    n_penalty=len(inspect.signature(model.training_penalty).parameters) if hasattr(model,"training_penalty") else 0
    combined=hasattr(model,"training_step")
    def evaluate(x,y):
        if combined:
            prediction,penalty=model.training_step(x,y)
        else:
            prediction=model(x)
            penalty=model.training_penalty(x,y) if n_penalty==2 else (model.training_penalty(x) if n_penalty else 0.0)
        error=prediction-y
        term=error.square().mean()+penalty
        if args.freq:
            term=term+args.freq*spectral_mean(error)/sf
        if args.diff:
            term=term+args.diff*error.diff(dim=1).abs().mean()/sd
        return term
    return evaluate
