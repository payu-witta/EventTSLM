# EventTSLM

Forecasting five-minute S&P 500 OHLC bars from macroeconomic announcement text with HYPPER.

The announcement and the price history are encoded separately, fused into one token, and passed through GPT-2 to forecast the next 35, 70 or 140 bars after the last bar at or before 08:30 on each announcement date. Inputs and targets are standardized.

## Question

Does adding the announcement text lower MSE compared with the same model with text removed?

## Model

RoBERTa
- encodes the announcement text

MOMENT
- encodes the price history, plus a residual path

MLP
- fuses the two into one token

GPT-2
- runs the fused token, and a regression head turns it into the OHLC forecast

## Results

| setup | full MSE | no-text MSE | change |
|---|---|---|---|
| 140 bars, 30 epochs, 3 paired seeds | 0.00122750 | 0.00129229 | -5.01% |
| 35 bars, shuffled split, 10 epochs, 3 seeds | 0.00060486 | 0.00080954 | -25.28% |
| 70 bars, 30 epochs, seed 1 only | 0.00078196 | 0.00118234 | -33.86% |

Change is 100 x (full MSE / no-text MSE - 1), so negative means lower error with text. The size of the effect still depends on seed and checkpoint.
