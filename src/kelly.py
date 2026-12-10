import numpy as np
import pandas as pd
from scipy import stats

# Here, we can play around with the betting criteria
def select_bet_slip(
    df: pd.DataFrame,
    min_ev: float = 0.01,
    max_american_odds: float = 400.0,
    max_bets_per_day: int | None = 3,
    exclude_books: tuple[str, ...] = ("pinnacle",),
    window: str | None = None,
) -> pd.DataFrame:
    """
    Filter to a realistic, deduplicated bet slip:
      1. Exclude sharp benchmark books (e.g., Pinnacle) and optional window filter.
      2. Keep only bets meeting min_ev and max_american_odds thresholds.
      3. Keep at most 1 bet per game (event_id) — the highest EV line.
      4. Optionally cap to the top N highest-EV bets per slate_date.
    """
    work = df.copy()

    if exclude_books:
        work = work[~work["book_key"].isin(exclude_books)]
    if window is not None:
        work = work[work["window"] == window]

    work = work[
        (work["ev_pct"] >= min_ev) & (work["american_odds"] <= max_american_odds)
    ].copy()

    if work.empty:
        return work

    # 1. One bet type per game bet: keep highest EV. We want to make sure we don't deal with betting on the same game with multiple bet types. 
    # It can skew the data if a team loses, its more likely you lose both bets.
    work = (
        work.sort_values("ev_pct", ascending=False)
        .drop_duplicates(subset=["event_id"], keep="first")
    )

    # 2. Top N bets per day. Accounted for in def select_bet_slip
    if max_bets_per_day is not None:
        work = (
            work.sort_values(["slate_date", "ev_pct"], ascending=[True, False])
            .groupby("slate_date", as_index=False)
            .head(max_bets_per_day)
        )

    return work.sort_values(["slate_date", "commence_time", "event_id"]).reset_index(drop=True)

# We establish the Kelly Criterion funtion here. We will be using Quarter Kelly, however this is adjustable if you wanted to go
# .5 Kelly or .333 Kelly.
def calc_kelly_stake_pct(
    p: np.ndarray,
    decimal_odds: np.ndarray,
    kelly_fraction: float = 0.25,
    max_bet_pct: float = 0.05,
) -> np.ndarray:
    """
    Compute fractional Kelly stake as a fraction of current bankroll:
        f* = (p * d - 1) / (d - 1)
    Clamped to [0, max_bet_pct].
    """
    full_kelly = (p * decimal_odds - 1.0) / (decimal_odds - 1.0)
    frac_kelly = kelly_fraction * full_kelly
    return np.clip(frac_kelly, 0.0, max_bet_pct)


def run_realized_kelly(
    df_slip: pd.DataFrame,
    initial_bankroll: float = 1000.0,
    kelly_fraction: float = 0.25,
    max_bet_pct: float = 0.05,
) -> np.ndarray:
    """
    Simulate the actual chronological bankroll curve using realized bet outcomes.
    Returns an array of length len(df_slip) + 1 starting at initial_bankroll.
    """
    p = df_slip["p_consensus"].to_numpy(dtype=float)
    d = df_slip["decimal_odds"].to_numpy(dtype=float)
    results = df_slip["result"].to_numpy()

    f = calc_kelly_stake_pct(p, d, kelly_fraction=kelly_fraction, max_bet_pct=max_bet_pct)

    bankroll = np.empty(len(df_slip) + 1, dtype=float)
    bankroll[0] = initial_bankroll

    for i in range(len(df_slip)):
        if results[i] == "win":
            bankroll[i + 1] = bankroll[i] * (1.0 + f[i] * (d[i] - 1.0))
        elif results[i] == "loss":
            bankroll[i + 1] = bankroll[i] * (1.0 - f[i])
        else:  # push
            bankroll[i + 1] = bankroll[i]

    return bankroll


def run_monte_carlo_kelly(
    df_slip: pd.DataFrame,
    n_sims: int = 2000,
    initial_bankroll: float = 1000.0,
    kelly_fraction: float = 0.25,
    max_bet_pct: float = 0.05,
    seed: int = 42,
) -> dict:
    """
    Vectorized Monte Carlo simulation of fractional Kelly betting assuming each bet
    wins independently with probability p_consensus.
    """
    rng = np.random.default_rng(seed)

    p = df_slip["p_consensus"].to_numpy(dtype=float)
    d = df_slip["decimal_odds"].to_numpy(dtype=float)
    f = calc_kelly_stake_pct(p, d, kelly_fraction=kelly_fraction, max_bet_pct=max_bet_pct)

    n_bets = len(df_slip)
    # Draw (n_sims, n_bets) Bernoulli outcomes
    wins = rng.random((n_sims, n_bets)) < p

    # Per-bet multiplicative growth factors
    multipliers = np.where(wins, 1.0 + f * (d - 1.0), 1.0 - f)

    # Cumulative bankroll paths: shape (n_sims, n_bets + 1)
    paths = np.empty((n_sims, n_bets + 1), dtype=float)
    paths[:, 0] = initial_bankroll
    paths[:, 1:] = initial_bankroll * np.cumprod(multipliers, axis=1)

    # Max drawdown per simulation
    running_max = np.maximum.accumulate(paths, axis=1)
    drawdowns = (paths - running_max) / running_max
    max_drawdowns = drawdowns.min(axis=1)  # negative values, e.g., -0.25 = -25%

    ending_bankrolls = paths[:, -1]

    return {
        "paths": paths,
        "ending_bankrolls": ending_bankrolls,
        "max_drawdowns": max_drawdowns,
        "mcse_mean_ending": ending_bankrolls.std(ddof=1) / np.sqrt(n_sims),
    }



def evaluate_ev_thresholds(
    df: pd.DataFrame,
    ev_col: str = "ev_pct",
    thresholds: tuple[float, ...] = (0.005, 0.01, 0.015, 0.02, 0.03),
    dedupe: bool = True,
) -> pd.DataFrame:
    """
    Evaluate flat-bet ROI across EV thresholds and odds windows.
    If dedupe=True, keeps only the single highest-EV book per game/market/outcome/window
    and runs a one-sided t-test (H1: mean realized_profit > 0).
    """
    work = df.copy()
    if dedupe:
        work = (
            work.sort_values(ev_col, ascending=False)
            .drop_duplicates(
                subset=["slate_date", "matchup_key", "market_key", "outcome_name", "window"]
            )
        )

    rows = []
    for t in thresholds:
        sub = work[work[ev_col] >= t]
        for win, grp in sub.groupby("window"):
            profits = grp["realized_profit"]
            t_stat, p_two = stats.ttest_1samp(profits, 0.0)
            p_one = p_two / 2 if t_stat > 0 else 1.0 - (p_two / 2)
            rows.append({
                "min_ev": f">={t:.1%}",
                "window": win,
                "bets": len(grp),
                "win_rate": grp["result"].eq("win").mean(),
                "avg_ev": grp[ev_col].mean(),
                "profit_u": profits.sum(),
                "roi": profits.mean(),
                "p_value": p_one,
            })

    return pd.DataFrame(rows).round(4)


def add_pinnacle_ev(df: pd.DataFrame) -> pd.DataFrame:
    """
    Devig complete 2-way Pinnacle markets and merge Pinnacle's fair probability
    onto bettable US books to compute Pinnacle-referenced EV (`ev_pin`).
    """
    work = df.copy()
    work["point_key"] = work["point"].fillna(0.0)
    group_cols = ["sport_key", "slate_date", "matchup_key", "window", "market_key", "point_key"]

    pin = work[work["book_key"] == "pinnacle"].copy()
    pin["imp_prob"] = 1.0 / pin["decimal_odds"]
    pin = pin[pin.groupby(group_cols)["outcome_name"].transform("count") == 2].copy()
    pin["p_pin"] = pin["imp_prob"] / pin.groupby(group_cols)["imp_prob"].transform("sum")

    merge_cols = group_cols + ["outcome_name"]
    df_pin = work[work["book_key"] != "pinnacle"].merge(
        pin[merge_cols + ["p_pin"]], on=merge_cols, how="inner"
    )
    df_pin["ev_pin"] = (df_pin["p_pin"] * df_pin["decimal_odds"]) - 1.0
    return df_pin