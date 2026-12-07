"""Out-of-time ridge probes fit and evaluated strictly inside official training."""
import torch


def buckets(horizon):
    return [(i * horizon // 3, (i + 1) * horizon // 3) for i in range(3)]


def sample(lo, hi, cap, seed):
    """One deterministically jittered sample from each nonempty time stratum."""
    n = min(cap, hi - lo + 1)
    if n <= 0:
        raise ValueError("No legal forecast origins for the calibration partition")
    boundaries = lo + torch.arange(n + 1, dtype=torch.long) * (hi - lo + 1) // n
    rng = torch.Generator().manual_seed(seed)
    offset = torch.rand(n, generator=rng) * (boundaries[1:] - boundaries[:-1])
    return boundaries[:-1] + offset.long()


def ridge_predict(features, target, fit_count):
    """Per-channel ridge with shared design across three lead buckets."""
    features = features.transpose(0, 1)
    target = target.transpose(0, 1)
    train = features[:, :fit_count]
    y = target[:, :fit_count]
    std, mean = torch.std_mean(train, dim=1, unbiased=False, keepdim=True)
    z = (features - mean) / std.clamp_min(1e-5)
    a = z[:, :fit_count]
    y_mean = y.mean(1, keepdim=True)
    identity = torch.eye(a.size(-1), dtype=a.dtype)
    gram = a.transpose(1, 2) @ a / fit_count + .05 * identity
    rhs = a.transpose(1, 2) @ (y - y_mean) / fit_count
    estimate = z[:, fit_count:] @ torch.linalg.solve(gram, rhs) + y_mean
    return estimate.transpose(0, 1)


@torch.no_grad()
def measure(series, lookback, horizon, channels):
    series = torch.as_tensor(series).detach().cpu()
    if series.ndim != 2 or series.size(1) != channels or horizon < 3:
        raise ValueError("Expected complete chronological [training time, channels] series and H >= 3")
    n = len(series)
    # Two label-disjoint holdout blocks; every early fitted label ends at cut.
    tail = max(2 * horizon, round(.30 * n))
    cut = n - tail
    middle = cut + tail // 2
    ranges = ((lookback, cut - horizon), (cut, middle - horizon), (middle, n - horizon))
    index = [sample(lo, hi, cap, 2041 + i + horizon)
             for i, ((lo, hi), cap) in enumerate(zip(ranges, (192, 64, 64)))]
    origins = torch.cat(index)
    nfit, nfirst = len(index[0]), len(index[1])
    count = len(origins)
    own = torch.empty(count, channels, 4, dtype=torch.float64)
    means = torch.empty(count, channels, 3, dtype=torch.float64)
    variance = torch.empty_like(means)
    intervals = buckets(horizon)
    # Bounded temporary prefix sums. At 862 channels this never makes an
    # [origin, H, C] label tensor or a [C, C] affinity/normal-equation matrix.
    for start in range(0, channels, 64):
        cols = slice(start, min(channels, start + 64))
        x = series[:, cols].double()
        std, mean = torch.std_mean(x[:cut], dim=0, unbiased=False)
        x = (x - mean) / std.clamp_min(1e-6)
        zero = torch.zeros_like(x[:1])
        prefix = torch.cat((zero, x.cumsum(0)), dim=0)
        square = torch.cat((zero, x.square().cumsum(0)), dim=0)
        period = min(24, lookback)
        short = min(4, lookback)
        own[:, cols] = torch.stack((
            x[origins - 1], (prefix[origins] - prefix[origins - short]) / short,
            x[origins - period], (prefix[origins] - prefix[origins - period]) / period
        ), dim=-1)
        for k, (lo, hi) in enumerate(intervals):
            avg = (prefix[origins + hi] - prefix[origins + lo]) / (hi - lo)
            second = (square[origins + hi] - square[origins + lo]) / (hi - lo)
            means[:, cols, k] = avg
            variance[:, cols, k] = (second - avg.square()).clamp_min(0)

    groups = torch.arange(channels) % 4
    sizes = torch.bincount(groups, minlength=4)
    pooled = torch.stack([own[:, groups == g].sum(1) for g in range(4)], dim=1)
    gains = torch.zeros(2, channels, 3, dtype=torch.float64)
    for start in range(0, channels, 64):
        cols = slice(start, min(start + 64, channels))
        member = torch.nn.functional.one_hot(groups[cols], num_classes=4).double()
        # Exclude the target's own four values from its group before prediction.
        peers = pooled[:, None] - member[None, :, :, None] * own[:, cols, None]
        peers /= (sizes - member).clamp_min(1)[None, :, :, None]
        y = means[:, cols]
        own_pred = ridge_predict(own[:, cols], y, nfit)
        peer_pred = ridge_predict(torch.cat((own[:, cols], peers.flatten(2)), dim=2), y, nfit)
        y, noise = y[nfit:], variance[nfit:, cols]
        for j, interval in enumerate((slice(0, nfirst), slice(nfirst, None))):
            def mse(pred):
                return ((y[interval] - pred[interval]).square() + noise[interval]).mean(0)
            a, b = mse(own_pred), mse(peer_pred)
            gains[j, cols] = torch.where(a > 1e-10, (a - b) / a.clamp_min(1e-10), 0)
    metadata = {"train_rows": n, "fit_label_end_exclusive": cut,
                "holdout_label_edges": [cut, middle, n],
                "origin_ranges_inclusive": [list(pair) for pair in ranges],
                "sampled_origin_counts": [len(i) for i in index],
                "first_last_sampled_origins": [[int(i[0]), int(i[-1])] for i in index]}
    if not torch.isfinite(gains).all():
        raise ValueError("Invalid train-only probe score")
    return gains.float(), metadata
