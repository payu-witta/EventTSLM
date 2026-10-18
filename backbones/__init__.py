from backbones.exaone import Exaone
from backbones.timestral import Timestral

# a backbone has name, levels, sites and predict(context, horizon[, past_covariates]) -> (levels, q (N, H, Q));
# one with a site also has model (the torch module), d_model, device, tokens, forward, prefix and tail (see exaone.py)
BACKBONES = {"exaone": Exaone, "timestral": Timestral}
