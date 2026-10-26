# Encoder cosines, full cohort

50 tickers, 2,769 earnings 8-Ks, from `scripts/encoder_cosines.py` on cohorts built with `build_earnings.py`. cross is every different-ticker pair, same is each release vs the same ticker's previous one, gap is same minus cross.

```
runs/full_bge/cohort, dim 384
split  examples  donor  cross   same    gap  n_donor  n_cross  n_same
train      1083 0.8590 0.8546 0.9742 0.1195     1083   574299    1033
  val       416 0.8653 0.8627 0.9781 0.1154      415    84759     366
 test       997 0.8735 0.8719 0.9802 0.1083      996   486866     947
```

```
runs/full_finlang/cohort, dim 768
split  examples  donor  cross   same    gap  n_donor  n_cross  n_same
train      1083 0.7206 0.7186 0.9339 0.2153     1083   574299    1033
  val       416 0.7316 0.7298 0.9405 0.2107      415    84759     366
 test       997 0.7518 0.7508 0.9482 0.1975      996   486866     947
```

```
runs/full_finbert/cohort, dim 768
split  examples  donor  cross   same    gap  n_donor  n_cross  n_same
train      1083 0.9504 0.9501 0.9810 0.0308     1083   574299    1033
  val       416 0.9571 0.9560 0.9864 0.0304      415    84759     366
 test       997 0.9585 0.9590 0.9883 0.0293      996   486866     947
```
