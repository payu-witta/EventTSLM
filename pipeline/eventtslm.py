import torch

from fusion import FUSIONS


def build(registry, cfg, **kw):
    return registry[cfg["name"]](**{k: v for k, v in cfg.items() if k != "name"}, **kw)


def mask(tokens, event):
    return (tokens * event[:, None])[..., None]


class EventTSLM:
    def __init__(self, backbone, fusion_cfg, d_text, d_meta):
        # frozen here, not at load: requires_grad changes the backbone's kernels slightly even under no_grad
        backbone.model.eval().requires_grad_(False)
        self.backbone = backbone
        self.cfg = fusion_cfg
        self.dims = {"d_text": d_text, "d_meta": d_meta, "d_model": backbone.d_model}
        self.reset(0)
        if getattr(self.fusion, "site", None) not in backbone.sites:
            raise ValueError(f"{backbone.name} has no site for {self.fusion.name}")
        self.name = f"{backbone.name}-EventTSLM-{self.fusion.name}"

    def reset(self, seed):
        torch.manual_seed(seed)
        self.fusion = build(FUSIONS, self.cfg, **self.dims).to(self.backbone.device)

    # kw goes to the fusion untouched, e.g. text_mask and age for cross attention
    def tail(self, state, z, u, event, horizon, **kw):
        return self.backbone.tail(state, horizon, self.fusion(state["h"], z, u, mask(state["tokens"], event), **kw))

    def forward(self, context, z, u, event, horizon, **kw):
        m = mask(self.backbone.tokens(context, horizon), event)
        return self.backbone.forward(context, horizon, lambda h: self.fusion(h, z, u, m, **kw))
