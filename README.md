## Positive EV Sports Betting Backtest and Fractional Kelly Simulation

This project evaluates whether a positive expected-value (+EV) sports betting strategy, built from devigged market consensus odds across 10 US sportsbooks, generates sustainable bankroll growth under fractional Kelly sizing. Using 709,588 graded pregame odds quotes across 7 sports (November 20, 2025 to November 20, 2026), the notebook explores realized ROI by market, odds buckets, and snapshot window, then runs 10,000 Monte Carlo simulations to compare realized bankroll paths against simulated uncertainty.

### Note: 

Sports Book Selection:
Pinnacle, DraftKings, Fanduel, BetMGM, Cesars, Betrivers, Fanatics, Hardrockbet, ESPNBet, Bovada

Target Sports:
High Liquidity - NFL , NBA, MLB
Lower Liquidity - NHL, WNBA, UFC, NCAAF

Bet TYPES:
h2h = Moneyline
Spreads = Spreads
Total = Over / Under

## How to Run the Notebook

No API keys are required to run the main analysis—the cleaned and graded dataset is already included in this repository. However, if you are interested, I am happy to share my API keys with you if you would like to run this on your personal computer ofline from the Github.

1. Install the required Python packages:
   pip install pandas numpy scipy matplotlib pyarrow jupyter python-donenv

2. Open and run all cells from top to bottom in:
    historic_odds.ipynb - This goes over how the data was collected and put together. This will cover part 2 along with the SRC funtions.
    notebooks/final_notebook.ipynb - This will cover parts 3-5. You will find analysis of the data, monte carlo simulations, and different visualizations.


## Project Structure

- data/processed/backtest_all_sports.parquet: Final cleaned and graded dataset (709,588 rows across NBA, NHL, MLB, WNBA, NFL, NCAAF, and UFC).
- notebooks/final_notebook.ipynb: Main analysis notebook (exploratory diagnostics, Monte Carlo simulations, and figures).
- src/kelly.py: Bet-slip filtering, fractional Kelly sizing, vectorized Monte Carlo simulation, and EV threshold diagnostics.
- src/api_pull.py: Odds API fetching and JSON parsing.
- src/ev_math.py: Odds conversion, proportional devigging, consensus probability, and EV calculations.
- src/scores.py: ESPN scoreboard fetching, matchup matching, and bet grading.
- figures/: Saved exploratory plots and Monte Carlo fan charts.

## Data Sources and Reproducibility

- Odds Data: Historical pregame odds snapshots from The Odds API at two daily windows (10:00 PM MST the night before and 7:00 AM MST game day).
- Score Data: Final game results from the ESPN Scoreboard API.
- Raw JSON files are excluded from GitHub due to file size and paid API key limits. To rebuild the Parquet file from scratch, add your ODDS_API_KEY & ODDS_API_SUB_KEY (subscrption API) to a local .env file, install requests and python-dotenv, and run notebooks/historic_odds.ipynb for your sepcified data inquiries.