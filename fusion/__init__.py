from fusion.covariates import Covariates
from fusion.cross_attention import CrossAttention
from fusion.film import FiLM

# kind "hidden": an nn.Module built from (d_text, d_meta, d_model), identity at init, forward(h, z, u, mask) -> h at backbone site `site`;
# cross_attention also takes z as (B, L, d_text) chunk vectors from any encoder (d_text comes from the data) with
# keywords text_mask (B, L), meta_mask (B,) and age; z must hold representation vectors, not classifier scores
# kind "covariates": built from context_len, called as (events, vectors, sessions, tickers, windows) -> past covariates (N, K, L)
FUSIONS = {"film": FiLM, "covariates": Covariates, "cross_attention": CrossAttention}
