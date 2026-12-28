"""Compare LightGBM with simple baselines on the same walk-forward months."""
import pandas as pd
from sklearn.linear_model import Ridge

from src import model
from src.evaluate import (compute_rank_ic, backtest, apply_transaction_costs,
                          compute_performance)


def evaluate(predictions):
    ic = compute_rank_ic(predictions)
    returns = apply_transaction_costs(backtest(predictions), predictions)
    gross = compute_performance(returns, net=False)
    net = compute_performance(returns, net=True)
    return {
        "mean_ic": ic.mean(),
        "ic_t_stat": ic.mean() / ic.std() * len(ic) ** 0.5,
        "gross_sharpe": gross["sharpe"],
        "net_sharpe": net["sharpe"],
        "net_annual_return": net["annual_return"],
        "net_max_drawdown": net["max_drawdown"],
    }


if __name__ == "__main__":
    table = pd.read_csv("features/factors.csv", parse_dates=["date"])

    lgbm = model.walk_forward(table)

    lgbm_factory = model.get_model
    model.get_model = lambda: Ridge(alpha=1.0)
    ridge = model.walk_forward(table)
    model.get_model = lgbm_factory

    # momentum only: rank stocks by the momentum factor, no model
    momentum = lgbm.drop(columns="predicted").merge(
        table[["date", "ticker", "momentum"]].rename(columns={"momentum": "predicted"}),
        on=["date", "ticker"])

    results = pd.DataFrame({
        "LightGBM": evaluate(lgbm),
        "Ridge regression": evaluate(ridge),
        "Momentum only": evaluate(momentum),
    }).T
    results.to_csv("outputs/comparison.csv")
    print(results.round(4).to_string())
