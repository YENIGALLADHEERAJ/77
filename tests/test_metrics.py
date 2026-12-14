import numpy as np
import pandas as pd

from sevenhills.metrics import block_bootstrap, pr_auc


def test_block_bootstrap_interval_brackets_estimate_and_resamples_whole_blocks():
    rng = np.random.default_rng(0)
    n = 4000
    df = pd.DataFrame({"district": rng.integers(0, 20, n), "month": rng.integers(1, 13, n)})
    df["p"] = rng.random(n)
    df["y"] = (rng.random(n) < df["p"] * 0.3).astype(float)
    est, lo, hi = block_bootstrap(df, lambda d: pr_auc(d["y"].values, d["p"].values), n=50)
    assert lo <= est <= hi and hi - lo > 0
    # a statistic that is constant within blocks is reproduced exactly by whole-block resampling
    df["blockmean"] = df.groupby(["district", "month"])["p"].transform("mean")
    est2, lo2, hi2 = block_bootstrap(df, lambda d: d.groupby(["district", "month"])["blockmean"].nunique().max(), n=10)
    assert est2 == lo2 == hi2 == 1
