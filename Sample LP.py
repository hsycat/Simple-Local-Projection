import numpy as np
import pandas as pd
import statsmodels.api as sm

def local_projection(df, shock_col, response_col, horizons, lags=2, controls=None):
    controls = controls or []
    results = []

    for h in horizons:
        # align response h steps ahead
        y = df[response_col].shift(-h).dropna()
        X = pd.concat([df[shock_col], df[controls]], axis=1).iloc[:len(y)]

        # add lags of both shock and response
        for lag in range(1, lags + 1):
            X[f"{shock_col}_lag{lag}"] = df[shock_col].shift(lag)
            X[f"{response_col}_lag{lag}"] = df[response_col].shift(lag)
        X = X.iloc[:len(y)].dropna()
        y = y.iloc[-len(X):]

        X = sm.add_constant(X)
        model = sm.OLS(y, X).fit()
        results.append({"h": h, "beta": model.params[shock_col], "stderr": model.bse[shock_col]})

    return pd.DataFrame(results)

# quick synthetic demo
np.random.seed(0)
n = 200
shock = np.random.normal(size=n)
response = np.zeros(n)
for t in range(1, n):
    response[t] = 0.7 * response[t-1] + 0.5 * shock[t-1] + np.random.normal()
df = pd.DataFrame({"shock": shock, "response": response})

horizons = range(0, 10)
lp_irf = local_projection(df, "shock", "response", horizons, lags=2)
print(lp_irf)

import matplotlib.pyplot as plt

# ... keep the local_projection definition from before ...

lp_irf = local_projection(df, "shock", "response", horizons, lags=2)

fig, ax = plt.subplots()
ax.plot(lp_irf["h"], lp_irf["beta"], marker="o", label="IRF")
ci = 1.96 * lp_irf["stderr"]
ax.fill_between(lp_irf["h"], lp_irf["beta"] - ci, lp_irf["beta"] + ci,
                color="tab:blue", alpha=0.2, label="95% CI")
ax.axhline(0, color="black", linewidth=0.8)
ax.set_xlabel("Horizon")
ax.set_ylabel("Response")
ax.set_title("Local Projection Impulse Response")
ax.legend()
plt.show()