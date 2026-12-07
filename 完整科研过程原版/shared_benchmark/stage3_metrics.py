"""Validation diagnostics for the Stage 3 mechanism and objective controls."""
import torch
from stage2_runner import batch_parts, origin_features

def full_metrics(model, iterator, cuda, past, future, microbatch, diagnostic, spectral, boundaries):
    channels = cuda.shape[1]
    horizon = future.numel()
    first = 6 if past.numel() == 104 else 24
    sums = torch.zeros(11, dtype=torch.float64, device="cuda")
    per_channel = torch.zeros(channels, dtype=torch.float64, device="cuda")
    strata = torch.zeros((2, 2, 5), dtype=torch.float64, device="cuda")
    diag_sums = {}
    origins = 0
    with torch.inference_mode():
        for starts in iterator:
            for x, y in batch_parts(starts, microbatch, cuda, past, future):
                pred = model(x)
                residual = pred - y
                sq = residual.square()
                batch_size = x.shape[0]
                sums[0] += sq.sum(dtype=torch.float64)
                sums[1] += residual.abs().sum(dtype=torch.float64)
                origins += batch_size
                if not diagnostic:
                    continue
                first_sq = sq[:, :first].mean(dim=(1, 2))
                late_sq = sq[:, -first:].mean(dim=(1, 2))
                mse = sq.mean(dim=(1, 2))
                bias = residual.mean(dim=(1, 2))
                last = (x[:, -1:] - y).square().mean(dim=(1, 2))
                sums[2] += first_sq.sum(dtype=torch.float64)
                sums[3] += late_sq.sum(dtype=torch.float64)
                sums[4] += pred.diff(dim=1).square().sum(dtype=torch.float64)
                sums[5] += y.diff(dim=1).square().sum(dtype=torch.float64)
                sums[6] += last.sum(dtype=torch.float64)
                sums[9] += residual.diff(dim=1).square().sum(dtype=torch.float64)
                per_channel += sq.sum(dim=(0, 1), dtype=torch.float64)
                if spectral:
                    spectral_sq = torch.fft.rfft(residual.transpose(1, 2).contiguous(), norm="ortho").abs().square()
                    sums[7] += spectral_sq[..., (horizon // 8 + 1):].sum(dtype=torch.float64)
                    sums[8] += spectral_sq.sum(dtype=torch.float64)
                    sums[10] += spectral_sq[..., (horizon // 8 + 1):].sqrt().sum(dtype=torch.float64)
                for axis, values in enumerate(origin_features(x)):
                    data = torch.stack((torch.ones_like(mse), mse, first_sq, bias, last), dim=1).double()
                    strata[axis, 0] += (data * (values <= boundaries[axis][0])[:, None]).sum(dim=0)
                    strata[axis, 1] += (data * (values >= boundaries[axis][1])[:, None]).sum(dim=0)
                if hasattr(model, "diagnostics"):
                    for name, value in model.diagnostics(x).items():
                        if value.numel() != batch_size:
                            raise ValueError((name, value.shape))
                        diag_sums[name] = diag_sums.get(name, 0) + value.sum(dtype=torch.float64)
    items = origins * horizon * channels
    sums = sums.tolist()
    metrics = {"MSE": sums[0] / items, "MAE": sums[1] / items, "windows": origins}
    if not diagnostic:
        return metrics
    metrics.update(first_mse=sums[2] / origins, late_mse=sums[3] / origins,
                   diff_power_ratio=sums[4] / max(sums[5], 1e-18), last_value_mse=sums[6] / origins,
                   spectral_high_error_fraction=sums[7] / max(sums[8], 1e-18) if spectral else None,
                   diff_mse=sums[9] / (origins * (horizon-1) * channels),
                   high_complex_l1=sums[10] / (origins * channels * (horizon//2 - horizon//8)) if spectral else None,
                   channel_mse=(per_channel / (origins * horizon)).tolist())
    if diag_sums:
        metrics["model_diagnostics"] = {name: val.item() / origins for name, val in diag_sums.items()}
    for axis, label in enumerate(("high_J", "volatility")):
        for category, side in enumerate(("low", "high")):
            n, *v = strata[axis, category].tolist()
            metrics[f"{label}_{side}"] = {"n": int(n), **dict(
                zip(("mse", "first_mse", "bias", "last_mse"), (x / n if n else None for x in v)))}
    return metrics

