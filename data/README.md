# Data

| Problem | Data | Where |
|---|---|---|
| Reward-to-risk ratio, safety-first portfolio | monthly returns of 463 stocks, November 2012 to October 2022 | not in this repository, see below |
| Supply planning | simulated | `poe/supply.py` creates the instances from their seeds |
| Training of the networks | simulated | `poe/data.py`, function `simulated_returns` |
| Classification, digits and breast cancer | public | installed with scikit-learn |
| Classification, KEEL sets | public | package `keel-ds`, see below |

## Monthly stock returns

The returns were computed from the adjusted closing prices of Yahoo Finance (https://finance.yahoo.com/). The terms of Yahoo do not allow
the redistribution of its data without permission, so the file is not in this repository. It was built as follows.

1. The list of the S&P 500 companies was taken from https://www.slickcharts.com/sp500 (503 stocks, end of 2022).
2. The 463 stocks with prices for the whole period were kept. `stocks.csv` gives their tickers, in the order of the columns.
3. The monthly return is computed from the adjusted closing prices of the first day of each month, from 11/1/2012 to 10/1/2022 (120 months).

To run the programs that need these returns, save them as `data/monthly_returns.csv` in this format:

    Name,Agilent Technologies,American Airlines Gp,...      company names
    Ticker,A,AAL,...                                        tickers, in the order of stocks.csv
    ,,,...                                                  empty row
    10 yr average,1.62%,0.86%,...                           not used
    11/1/2012,6.39%,5.83%,...                               one row for each month, oldest first
    ...

The SHA-256 sum of the file used in the paper is
`5646c7b1114d1d6cb2d908ad7593667cd2bb76720072f422c67916da0a4882ab`. Adjusted prices change over time (dividends, splits), and some of these stocks are
no longer listed, so a file that is built today can differ slightly. All the tables and figures of the paper can be rebuilt without this file,
from the stored results in `results/`.

## KEEL data sets

    pip download keel-ds==0.2.5 --no-deps -d data

The programs read the text files inside the downloaded file `data/keel_ds-0.2.5-py3-none-any.whl`; the package does not have to be installed.
