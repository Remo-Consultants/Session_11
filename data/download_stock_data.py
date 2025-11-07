# data/download_stock_data.py

import yfinance as yf
import pandas as pd

def download_stock_data(
    tickers, 
    start="2010-01-01", 
    end="2025-01-01", 
    out_csv='data/stock_data.csv'
):
    """
    Download historical stock price data from Yahoo Finance
    Args:
        tickers: List of stock ticker strings, e.g. ['AAPL', 'GOOG']
        start: Start date ('YYYY-MM-DD')
        end: End date ('YYYY-MM-DD')
        out_csv: Output CSV file path
    """
    all_data = []
    for ticker in tickers:
        print(f"Downloading {ticker} ...")
        df = yf.download(ticker, start=start, end=end)
        df['Ticker'] = ticker
        all_data.append(df)
    result = pd.concat(all_data)
    result.reset_index(inplace=True)
    result.to_csv(out_csv, index=False)
    print(f"Saved to {out_csv}")

if __name__ == "__main__":
    # S&P500 sample (replace or expand as desired)
    tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "FB", "TSLA", "NVDA", "BRK.B", "JPM", "V", "JNJ", "PG", "UNH", "HD", "MA", "DIS", "PYPL", "VZ", "NFLX", "INTC", "CMCSA", "PEP", "ADBE", "KO", "T", "PFE", "XOM", "MRK", "CSCO", "IBM", "NKE", "LLY", "TXN", "NOW", "MDT", "AVGO", "LMT", "CRM", "HON", "QCOM", "AMGN", "AMAT", "INTU", "WMT", "TMO", "SBUX", "COST", "CVS", "TGT", "LOW", "SPGI", "ISRG", "SYK", "BA", "LRCX", "BKNG", "C", "CAT", "GILD", "USB", "ED", "DHR", "MDLZ", "AON", "ADP", "BIIB", "NEM", "CME", "GWW", "MET", "CL", "DAL", "ATVI", "APD", "KMB", "VRTX", "CDW", "MCO", "CHRW", "NTRS", "FISV", "DXCM", "CARR", "EXC", "AFL", "KMI", "KEYS", "NDAQ", "OKE", "FIS", "IQV", "SLB", "WBA", "DHI", "ETR", "HFC", "ORCL", "MTD", "LH", "MSCI", "OXY", "MSI", "PPG", "SRE", "CDK", "AJG", "BAX", "KMX", "SBAC", "VFC", "HIG", "RMD", "PKG", "ALB", "RCL", "AEP", "LNT", "NDAQ", "NKE", "RMD", "PSA", "DOV", "ODFL", "CAG", "WAT", "CMS", "LDOS", "ETR", "VTRS", "THO", "ESS", "PGR", "SNV", "GPS", "FNB", "BXP", "GWW", "NDAQ", "HWM", "DRE", "REXR", "SBRA", "MPC", "APA", "BHP", "KORS", "CDK", "NDAQ", "DTE", "DTE"] 
    download_stock_data(tickers)