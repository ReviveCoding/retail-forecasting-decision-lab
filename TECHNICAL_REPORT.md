# Residual demand forecasts and the direction of inventory error

Technical report · retail-forecasting-decision-lab

A lower absolute error does not guarantee fewer shortfalls. In the integrated retail experiment, the learned correction improves WAPE and RMSE but increases the fraction of observations on which the forecast falls below demand.

## Four time windows

The integrated PyTorch study allocates 16,127 rows to the base model, 4,033 to residual fitting, 1,680 to guard selection and 1,680 to test. The residual network learns from errors outside the base fit. A separate validation window selects shrinkage and clipping. The final test cannot determine either setting.

For demand $y_t$ and forecast $f_t$, WAPE divides the sum of absolute errors by total demand. The underforecast rate counts observations with $f_t<y_t$ and divides by the number of observations. One large overprediction and several small underpredictions can push the two metrics in opposite directions.

## Integrated test

| Forecast | WAPE | RMSE | Underforecast rate |
| --- | ---: | ---: | ---: |
| Base tree | 0.754965 | 2.80524 | 35.77% |
| Raw residual | 0.743067 | 3.04435 | 52.02% |
| Guarded residual | 0.734004 | 2.80080 | 41.49% |
| Learned ABC correction | 0.722877 | 2.75485 | 42.68% |

The last row cuts WAPE by 4.25% relative to this table's base tree, while underforecast frequency increases by 6.90 percentage points using unrounded rates.

## Policy decision

The separate release comparison uses `tree_ensemble` as its control. Its WAPE improvement is 7.75%, with a relative increase in underforecast frequency of 26.46%. The latter fails its guard. Simulated stockouts decline slightly while total cost rises about 0.66%. The recorded decision remains `ITERATE`. Match the control names and test windows before recomputing either percentage. The offline policy replay cannot identify realized intervention effects.

## Source record

- [Project documentation at 4d446fbd6](https://github.com/ReviveCoding/retail-forecasting-decision-lab/blob/4d446fbd6372af6fd50527aa00ff05ddc0000922/README.md)
- [reports/gpu_integrated_guarded_residual_report.md](https://github.com/ReviveCoding/retail-forecasting-decision-lab/blob/4d446fbd6372af6fd50527aa00ff05ddc0000922/reports/gpu_integrated_guarded_residual_report.md)
- [outputs/forecast_metrics.csv](https://github.com/ReviveCoding/retail-forecasting-decision-lab/blob/4d446fbd6372af6fd50527aa00ff05ddc0000922/outputs/forecast_metrics.csv)
- [outputs/gpu_guarded_release_gate.json](https://github.com/ReviveCoding/retail-forecasting-decision-lab/blob/4d446fbd6372af6fd50527aa00ff05ddc0000922/outputs/gpu_guarded_release_gate.json)
- [outputs/ab_test_gpu_guarded_summary.csv](https://github.com/ReviveCoding/retail-forecasting-decision-lab/blob/4d446fbd6372af6fd50527aa00ff05ddc0000922/outputs/ab_test_gpu_guarded_summary.csv)
