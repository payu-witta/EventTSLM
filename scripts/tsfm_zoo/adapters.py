"""One adapter per foundation model: load(device), then predict(list of 1-d contexts) -> (rows, 5, 9) deciles.

Each adapter imports its own package lazily, so this file loads in any model's environment.
Every model sees each stock's history alone (univariate), with the same trimmed contexts from volrisk/zoo.py.
"""
import numpy as np

LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
H = 5
# pinned Hugging Face revisions, so a cache can always be traced to the exact weights
REVISIONS = {'chronos2': '29ec3766d36d6f73f0696f85560a422f50e8498c', 'chronos_bolt': '772f3d25d38aec6d914c8949dab4462e2d46f5d8', 'timestral': '49b26409ac87b5935539a5d8ffe7f397b720db47', 'tirex': '43ebaaff068c1390785c387b3e5178df3f4c92ca', 'timesfm': '1d952420fba87f3c6dee4f240de0f1a0fbc790e3', 'moirai2': '30f43ff08c8494f4943ae1521e9d4e94a0fbb389', 'toto': '0411ceb27bdf7fc3e4892e99edc8ad08192dc3c5'}


def _pick(q, levels):
    """(rows, H, L) on the model's own levels -> (rows, H, 9) on the shared deciles."""
    levels = [round(float(x), 4) for x in levels]
    idx = [levels.index(lv) for lv in LEVELS]
    return np.sort(np.asarray(q, dtype=np.float32)[:, :, idx], axis=-1)


class Chronos:
    """Chronos-2 and Chronos-Bolt through the chronos package's quantile API."""

    def __init__(self, repo, revision=None):
        self.repo, self.revision = repo, revision

    def load(self, device):
        import torch
        from chronos import BaseChronosPipeline
        self.pipe = BaseChronosPipeline.from_pretrained(self.repo, revision=self.revision, device_map=device, dtype=torch.float32)
        self.torch = torch
        return self

    def predict(self, ctxs):
        q, _ = self.pipe.predict_quantiles([self.torch.tensor(c) for c in ctxs], prediction_length=H, quantile_levels=LEVELS)
        # bolt returns one (rows, H, L) tensor, chronos-2 a list of (1, H, L) tensors, one per series
        q = np.concatenate([t.float().cpu().numpy().reshape(-1, H, len(LEVELS)) for t in (q if isinstance(q, list) else [q])])
        return np.sort(q, axis=-1)


class RandomChronos2:
    """Control: Chronos-2's architecture with random weights, to separate pretraining from architecture."""

    def __init__(self, seed=0):
        self.seed = seed

    def load(self, device):
        import sys
        from pathlib import Path
        import torch
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from volrisk import tsfm
        self.pipe, self.torch = tsfm.random_chronos2(device, self.seed), torch
        return self

    def predict(self, ctxs):
        preds = self.pipe.predict([self.torch.tensor(c) for c in ctxs], prediction_length=H)
        q = np.stack([p[0].float().cpu().numpy() for p in preds]).transpose(0, 2, 1)
        return _pick(q, self.pipe.quantiles)


class Timestral:
    def __init__(self, repo="mistralai/Timestral-28M"):
        self.repo = repo

    def load(self, device):
        import timestral
        self.fc = timestral.TimestralForecaster.from_pretrained(self.repo, device=device, revision=REVISIONS["timestral"])
        self.levels = list(self.fc.quantile_levels)
        return self

    def predict(self, ctxs):
        # scored one series at a time so the result can't depend on batch padding; quantiles come back as (B, V, H, Q)
        out = []
        for c in ctxs:
            q = self.fc.forecast(np.asarray(c, dtype=np.float32)[None], H).quantiles[0, 0].cpu().numpy()
            out.append(q.reshape(1, H, len(self.levels)))
        return _pick(np.concatenate(out), self.levels)


class Exaone:
    def load(self, device):
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from volrisk import tsfm
        self.tsfm, self.model = tsfm, tsfm.load_exaone(device)
        return self

    def predict(self, ctxs):
        # exaone pads a batch to its longest context, so score one series at a time
        out = [self.tsfm.exaone_quantiles(self.model, [c], H, batch=1)[0] for c in ctxs]
        return _pick(np.concatenate(out), self.tsfm.exaone_levels(self.model))


class TiRex:
    def load(self, device):
        import torch
        from tirex import load_model
        self.model, self.torch = load_model("NX-AI/TiRex", device=device, backend="torch", hf_kwargs={"revision": REVISIONS["tirex"]}), torch
        return self

    def predict(self, ctxs):
        q, _ = self.model.forecast(context=[self.torch.tensor(c) for c in ctxs], prediction_length=H, output_type="numpy")
        return _pick(q, self.model.config.quantiles)


class TimesFM:
    """TimesFM 2.5 returns NaN when a whole 32-step input patch is padding, so a history shorter than 512 days is
    cut to the longest multiple of 32 it covers (losing under 32 days) and run with that window."""

    PATCH = 32

    def load(self, device):
        import timesfm
        self.timesfm = timesfm
        self.model = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch", revision=REVISIONS["timesfm"])
        self.window = None
        return self

    def _compile(self, window):
        if window != self.window:
            self.model.compile(self.timesfm.ForecastConfig(max_context=window, max_horizon=128, normalize_inputs=True, per_core_batch_size=32,
                                                           use_continuous_quantile_head=True, fix_quantile_crossing=True))
            self.window = window

    def predict(self, ctxs):
        win = [max(self.PATCH, min(512, len(c) // self.PATCH * self.PATCH)) for c in ctxs]
        out = np.full((len(ctxs), H, len(LEVELS)), np.nan, dtype=np.float32)
        for w in sorted(set(win)):
            rows = [i for i, x in enumerate(win) if x == w]
            self._compile(w)
            _, q = self.model.forecast(horizon=H, inputs=[np.asarray(ctxs[i], dtype=np.float32)[-w:] for i in rows])
            # channel 0 is the mean, channels 1..9 are the deciles 0.1..0.9
            out[rows] = np.asarray(q, dtype=np.float32)[:, :H, 1:10]
        return np.sort(out, axis=-1)


class Moirai2:
    def __init__(self, repo="Salesforce/moirai-2.0-R-small", context=512):
        self.repo, self.context = repo, context

    def load(self, device):
        import torch
        from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module
        module = Moirai2Module.from_pretrained(self.repo, revision=REVISIONS["moirai2"])
        self.model = Moirai2Forecast(module=module, prediction_length=H, context_length=self.context, target_dim=1, feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0).to(device).eval()
        self.torch, self.device, self.levels = torch, device, list(module.quantile_levels)
        return self

    def predict(self, ctxs):
        n, T = len(ctxs), self.context
        x = np.zeros((n, T, 1), dtype=np.float32)
        obs = np.zeros((n, T, 1), dtype=bool)
        pad = np.ones((n, T), dtype=bool)
        for i, c in enumerate(ctxs):
            c = np.asarray(c, dtype=np.float32)[-T:]
            ok = np.isfinite(c)
            x[i, T - len(c):, 0] = np.where(ok, c, 0.0)
            obs[i, T - len(c):, 0] = ok
            pad[i, T - len(c):] = False
        t = lambda a: self.torch.from_numpy(a).to(self.device)
        with self.torch.no_grad():
            q = self.model(past_target=t(x), past_observed_target=t(obs), past_is_pad=t(pad)).float().cpu().numpy()
        q = q.reshape(n, len(self.levels), -1)[:, :, :H].transpose(0, 2, 1)
        return _pick(q, self.levels)


class Toto:
    """Toto samples future paths, so each series is scored alone with a fixed seed and the deciles come from the samples."""

    def __init__(self, samples=1024, seed=0):
        self.samples, self.seed = samples, seed

    def load(self, device):
        import torch
        from toto.data.util.dataset import MaskedTimeseries
        from toto.inference.forecaster import TotoForecaster
        from toto.model.toto import Toto as TotoModel
        self.fc = TotoForecaster(TotoModel.from_pretrained("Datadog/Toto-Open-Base-1.0", revision=REVISIONS["toto"]).to(device).model)
        self.torch, self.MT, self.device = torch, MaskedTimeseries, device
        return self

    def predict(self, ctxs):
        torch, out = self.torch, []
        for c in ctxs:
            c = np.asarray(c, dtype=np.float32)
            ok = np.isfinite(c)
            s = torch.from_numpy(np.where(ok, c, 0.0)).to(self.device)[None, None]
            inp = self.MT(series=s, padding_mask=torch.from_numpy(ok).to(self.device)[None, None], id_mask=torch.zeros_like(s, dtype=torch.int),
                          timestamp_seconds=torch.zeros_like(s, dtype=torch.int), time_interval_seconds=torch.full((1, 1), 86400, device=self.device))
            torch.manual_seed(self.seed)
            f = self.fc.forecast(inp, prediction_length=H, num_samples=self.samples, samples_per_batch=self.samples)
            out.append(np.stack([f.quantile(lv).float().cpu().numpy().reshape(H) for lv in LEVELS], axis=-1)[None])
        return np.sort(np.concatenate(out), axis=-1)


ADAPTERS = {
    "tirex": lambda: TiRex(),
    "timesfm": lambda: TimesFM(),
    "moirai2": lambda: Moirai2(),
    "toto": lambda: Toto(),
    "chronos2": lambda: Chronos("amazon/chronos-2", REVISIONS["chronos2"]),
    "chronos2rand": lambda: RandomChronos2(0),
    "chronos_bolt": lambda: Chronos("amazon/chronos-bolt-small", REVISIONS["chronos_bolt"]),
    "timestral": lambda: Timestral(),
    "exaone": lambda: Exaone(),
}

# what each model was pretrained on matters: a model that saw these stocks' 2017-2021 prices has seen the answer
TRAINING_DATA = {
    "chronos2": "public and synthetic series per the Amazon model card; check whether equities are included",
    "chronos2rand": "none (random weights)",
    "chronos_bolt": "public and synthetic series per the Amazon model card; check whether equities are included",
    "timestral": "see the Mistral model card",
    "exaone": "finance series (EXAONE-Forecast-for-Finance); likely overlaps US equities in 2017-2021, treat as suspect",
    "tirex": "see the NX-AI model card",
    "timesfm": "see the Google model card (TimesFM 2.5 pretraining corpus)",
    "moirai2": "see the Salesforce model card (LOTSA-style corpus may include finance)",
    "toto": "observability metrics plus public series per the Datadog model card",
}
