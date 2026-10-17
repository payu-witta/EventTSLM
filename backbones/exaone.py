import numpy as np
import torch
from einops import rearrange
from exaone_forecast.finance import from_pretrained


class Exaone:
    name = "EXAONE"
    # the hidden states entering the last encoder block, before its temporal conv
    sites = ("last_block_input",)

    def __init__(self, checkpoint="LG-AI-Research/EXAONE-Finance-1.0", revision=None, device="cpu", native=True):
        self.fc = from_pretrained(device=device, repo_id=checkpoint, revision=revision)
        self.model = self.fc.model
        self.device = device
        self.native = native
        self.levels = np.array(self.fc.quantiles)
        self.patch = self.model.forecasting_config.output_patch_size
        self.d_model = self.model.config.d_model
        self.last = self.model.encoder.block[-1]
        self.last.register_forward_pre_hook(self._hook, with_kwargs=True)
        self.edit = None
        self.grab = None

    def _hook(self, mod, args, kwargs):
        if self.grab is not None:
            self.grab.append(args[0].detach())
        if self.edit is None:
            return None
        return (self.edit(args[0]),) + args[1:], kwargs

    def n_op(self, horizon):
        return -(-horizon // self.patch)

    @torch.no_grad()
    def predict(self, context, horizon):
        ctx = np.asarray(context, dtype=np.float32)
        # one inf turns every row of its batch into nan through the group mixer
        ctx = np.where(np.isfinite(ctx), ctx, np.nan)
        if self.native:
            q = np.concatenate([self.forward(torch.from_numpy(ctx[i:i + 256]).to(self.device), horizon).cpu().numpy() for i in range(0, len(ctx), 256)])
        else:
            # vendor wrapper, which left-pads every context to 512 with nan
            q = self.fc.predict(ctx, horizon)
        q = np.sort(q.transpose(0, 2, 1), axis=-1)
        # the model returns junk near 2.0 for a row with no observations
        q[np.isnan(ctx).all(axis=1)] = np.nan
        return self.levels, q

    def tokens(self, context, horizon):
        valid = self.model._prepare_patched_context(context)[1].float()
        rest = valid.new_ones(len(valid), int(self.model.forecasting_config.use_reg_token) + self.n_op(horizon))
        return torch.cat([valid, rest], 1)

    def forward(self, context, horizon, edit=None):
        self.edit = edit
        try:
            q = self.model(context=context, num_output_patches=self.n_op(horizon)).quantile_preds
        finally:
            self.edit = None
        return q[..., :horizon]

    @torch.no_grad()
    def prefix(self, context, horizon):
        self.grab = []
        try:
            self.model(context=context, num_output_patches=self.n_op(horizon))
            h = self.grab[0]
        finally:
            self.grab = None
        _, _, (loc, scale) = self.model._prepare_patched_context(context)
        return {"h": h, "loc": loc, "scale": scale, "tokens": self.tokens(context, horizon)}

    def tail(self, state, horizon, h):
        m, n = self.model, self.n_op(horizon)
        h = self.last(h, group_ids=torch.arange(len(h), device=h.device)).hidden_states
        h = m.encoder.dropout(m.encoder.final_layer_norm(h))
        q = rearrange(m.output_patch_embedding(h[:, -n:]), "b n (q p) -> b (q n p)", n=n, q=m.num_quantiles)
        q = m.instance_norm.inverse(q, (state["loc"], state["scale"]))
        return rearrange(q, "b (q h) -> b q h", q=m.num_quantiles)[..., :horizon]
