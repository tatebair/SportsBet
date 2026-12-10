import numpy as np
import pandas as pd

#------------------------------------
# Function for initial step for devig
#------------------------------------
def american_to_decimal(series: pd.Series) -> pd.Series:
    """Convert American odds to decimal payout multipliers."""
    odds = series.astype(float)
    return np.where(odds > 0, (odds / 100.0) + 1.0, (100.0 / np.abs(odds)) + 1.0)

#-----------------------------------------------------------------------
# Take average of Devigged odds (minimum books need for calculation = 3)
#-----------------------------------------------------------------------
def calculate_consensus_ev(
    df: pd.DataFrame,
    min_books: int = 3,
    consensus_method: str = "mean",
) -> pd.DataFrame:
    """
    Calculate devigged consensus probabilities, EV, and variance
    across h2h, spreads, and totals.
    """
    if df.empty:
        return df.copy()

    work = df.copy()


    # 1. Strip any previous calculation columns to guarantee idempotency
    calc_cols = [
        "decimal_odds",
        "raw_implied_prob",
        "book_overround",
        "p_devigged_book",
        "book_count",
        "p_consensus",
        "ev_pct",
        "bet_variance",
    ]
    work = work.drop(columns=[c for c in calc_cols if c in work.columns])
#-----------------------------------------------------------------------
# Standardize missing points (h2h moneylines) to 0.0 for clean grouping
#-----------------------------------------------------------------------
    work["point"] = work["point"].fillna(0.0).astype(float)
#-----------------------------------------------------------------------
# 2. Decimal odds & raw implied probability
#-----------------------------------------------------------------------
    work["decimal_odds"] = american_to_decimal(work["american_odds"])
    work["raw_implied_prob"] = 1.0 / work["decimal_odds"]
#-----------------------------------------------------------------------
# 3. De-vig each bookmaker's two-way market individually
#-----------------------------------------------------------------------
    book_group = ["event_id", "market_key", "book_key"]
    work["book_overround"] = work.groupby(book_group)["raw_implied_prob"].transform("sum")
#-----------------------------------------------------------------------
# Keep only valid two-way lines (overround > 1.0)
#-----------------------------------------------------------------------
    valid = work[work["book_overround"] > 1.0].copy()
    valid["p_devigged_book"] = valid["raw_implied_prob"] / valid["book_overround"]
#-----------------------------------------------------------------------
# 4. Consensus across books pricing the same outcome AND point
#-----------------------------------------------------------------------
    exact_group = ["event_id", "market_key", "outcome_name", "point"]
    agg_func = "median" if consensus_method == "median" else "mean"

    consensus = (
        valid.groupby(exact_group)["p_devigged_book"]
        .agg(p_consensus_raw=agg_func, book_count="count")
        .reset_index()
    )

# For h2h, normalize probabilities so both sides sum to exactly 1.0
# (For spreads/totals, exact-point groups already reflect de-vigged probabilities)
    h2h_mask = consensus["market_key"] == "h2h"
    if h2h_mask.any():
        h2h_sums = consensus.loc[h2h_mask].groupby("event_id")["p_consensus_raw"].transform("sum")
        consensus.loc[h2h_mask, "p_consensus"] = (
            consensus.loc[h2h_mask, "p_consensus_raw"] / h2h_sums
        )
    consensus.loc[~h2h_mask, "p_consensus"] = consensus.loc[~h2h_mask, "p_consensus_raw"]
    consensus = consensus.drop(columns=["p_consensus_raw"])
#-----------------------------------------------------------------------
# 5. Merge consensus back and filter by minimum book support via concat
#-----------------------------------------------------------------------
    merged = pd.merge(valid, 
                      consensus, 
                      on=exact_group, 
                      how="inner")
    
    merged = merged[merged["book_count"] >= min_books].copy()
#-----------------------------------------------------------------------
# 6. Expected Value and per-$1 Variance: Var(y) = p(1 - p) * d^2
    # p = (p_consensus) d = (decimal_odds) this is the per $1 payout %
    # Var(y) = p(n-p) for a single trial.
    # y = 1 , you collect "d" dollars minus your stake which is 1 dollar = d(1) - 1
    # y = 0 , you collect 0 dollars minus your stake which = d(0) -1 = -1

    #suppose X = d(Y) -1 , then Var((d*y)-1) = Var(d*y) => d^2 * Var(y)
    #Thus Var(y) d^2 * p(1-p)
#-----------------------------------------------------------------------
    merged["ev_pct"] = (merged["p_consensus"] * merged["decimal_odds"]) - 1.0
    merged["bet_variance"] = (
        merged["p_consensus"] * (1.0 - merged["p_consensus"]) * (merged["decimal_odds"] ** 2)
    )

    return merged.sort_values(by="ev_pct", ascending=False).reset_index(drop=True)