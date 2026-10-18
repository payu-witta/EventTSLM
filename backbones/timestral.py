import numpy as np
import timestral

ROWS = 256


class Timestral:
    name = "Timestral"
    # no hidden-state site yet, so only zero-shot and covariate fusion apply
    sites = ()

    def __init__(self, checkpoint="mistralai/Timestral-5M", device="cpu", revision=None):
        self.fc = timestral.TimestralForecaster.from_pretrained(checkpoint, device=device, revision=revision)
        self.levels = np.array(self.fc.quantile_levels)

    def predict(self, context, horizon, past_covariates=None):
        ctx = np.asarray(context, dtype=np.float32)
        cov = None
        k = 0
        if past_covariates is not None:
            cov = np.asarray(past_covariates, dtype=np.float32)
            if cov.ndim != 3 or cov.shape[0] != ctx.shape[0] or cov.shape[2] != ctx.shape[1]:
                raise ValueError(f"past_covariates must be (N, K, L) = ({ctx.shape[0]}, K, {ctx.shape[1]}), got {cov.shape}")
            k = cov.shape[1]
        # variate attention is quadratic in the rows of a batch (N * (1 + K)), so cap the rows
        step = max(1, ROWS // (1 + k))
        out = []
        for i in range(0, len(ctx), step):
            kw = {} if cov is None else {"past_covariates": cov[i:i + step]}
            out.append(self.fc.forecast(ctx[i:i + step], horizon, **kw).quantiles[:, 0].cpu().numpy())
        q = np.concatenate(out)
        # the model returns finite garbage near 0 for a row with no observation at all
        q[~np.isfinite(ctx).any(1)] = np.nan
        return self.levels, q
