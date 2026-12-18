# PortfolioRiskApp_FinalProject
![Tests](https://github.com/StevenC077/PortfolioRiskApp_FinalProject/actions/workflows/python-app.yml/badge.svg)
Final Project for OPAN-3244

A Python app that shows retail investors the risk profile of their stock portfolio in plain English.

Enter your holdings (ticker + number of shares) and the app estimates how much you could lose on a bad day, using Value at Risk and Expected Shortfall from three methods, and checks whether those estimates would have held up in the past.

**Live app:** https://portfolio-risk-app-7bq8.onrender.com/

> The app runs on Render's free plan, so the first visit after a quiet period can take about a minute to load.

## Prerequisites

Install Python 3.x (for example using Anaconda).

## Setup

1. Clone [the repo](https://github.com/StevenC077/PortfolioRiskApp_FinalProject) from GitHub, and put it somewhere (like your Desktop).

2. Navigate to the local repo from the command line (for example if on your Desktop):

```sh
cd ~/Desktop/PortfolioRiskApp_FinalProject
```

3. Create a new Anaconda virtual environment called "risk-env" (first time only):

```sh
conda create -n risk-env python=3.11
```

4. Activate the virtual environment (every time you come back to the project):

```sh
conda activate risk-env
```

5. Install package dependencies:

```sh
pip install -r requirements.txt
```

## Configuration

Price data comes from the [AlphaVantage API](https://www.alphavantage.co/documentation/). A premium API key is required, because adjusted daily prices and full price history are premium features. Obtain a premium AlphaVantage API Key (using the [form](https://www.alphavantage.co/support/#api-key) or use the one shared by the professor).

Create a local ".env" file in the root directory and store your API key in there:

```sh
# this is the ".env" file...

ALPHAVANTAGE_API_KEY="______________"
```

Downloaded prices are cached locally in a `data/` folder (refreshed every 24 hours), which is excluded from version control.


## Usage

Run the risk report from the command line:

```sh
python -m app.report
```

When prompted, enter your holdings as `TICKER:SHARES` separated by commas, for example:

```
IVV:4, AMZN:3, GOOGL:2, NVDA:13
```

The report shows your portfolio's value and holdings, a plain-English summary of how much you could lose on a bad day, Value at Risk and Expected Shortfall using three methods (Historical, Parametric, and Monte Carlo), and a backtest showing whether those estimates would have held up in the past.


### Web App

Run the web app, then view it in the browser at <http://localhost:5000/>:

```sh
flask --app web_app run
```

## Testing

Run the automated tests:

```sh
pytest
```

## Disclaimer

This tool is for educational purposes only and is not investment advice.

## License


[MIT](LICENSE)