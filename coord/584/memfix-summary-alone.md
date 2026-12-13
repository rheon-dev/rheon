### rss budgets (darwin, Python 3.12) -- measuring run

Tolerance instructions 2%, memory 2%, rss 30% (tightened rss past 7.5% under); drift since release 2.0.0 (its budgets-baseline.json), sign-off past 10%.

| case | budget | measured | vs budget | since release |  |
|---|---|---|---|---|---|
| rss.bars_5m.darwin |  | 110.5781 |  |  | new |
| rss.bocpd_runs.darwin | 18.25 | 23.625 | +29.45% | +28.03% |  |
| rss.ew_cov_wide.darwin | 410.0938 | 420.7188 | +2.59% | +4.02% |  |
| rss.ewridge_10_targets.darwin | 104.1407 | 118.2344 | +13.53% | +13.74% |  |
| rss.ewridge_window.darwin | 127.3907 | 137.5938 | +8.01% | +5.22% |  |
| rss.predict_wide.darwin | 146.7969 | 164 | +11.72% | +6.94% |  |
| rss.streaming_5m.darwin | 117.8438 | 132.9375 | +12.81% | -1.87% |  |

