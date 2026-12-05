from __future__ import annotations


def beta_for_epoch(
    epoch: int,
    total_epochs: int,
    beta_start: float,
    beta_end: float,
    *,
    beta_mid: float | None = None,
    beta_mid_fraction: float = 0.5,
) -> float:
    if total_epochs <= 1:
        return beta_end
    t = min(max(epoch / (total_epochs - 1), 0.0), 1.0)
    if beta_mid is None:
        return beta_start + (beta_end - beta_start) * t

    split = min(max(beta_mid_fraction, 1e-6), 1.0 - 1e-6)
    if t <= split:
        local_t = t / split
        return beta_start + (beta_mid - beta_start) * local_t

    local_t = (t - split) / (1.0 - split)
    return beta_mid + (beta_end - beta_mid) * local_t
