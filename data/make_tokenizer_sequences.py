# data/make_tokenizer_sequences.py

import pandas as pd

def make_tokenizer_sequences(in_csv, out_txt, column="Close", separator=" "):
    """
    Convert each ticker's time series to a tokenizable string sequence per line.

    - in_csv: Preprocessed CSV file
    - out_txt: Output file for tokenizer training
    - column: Which column to use as the series (e.g. "Close")
    - separator: Character to use between values (" " for whitespace BPE)
    """
    df = pd.read_csv(in_csv)
    with open(out_txt, "w") as fw:
        for ticker, group in df.groupby("Ticker"):
            seq = separator.join([str(round(val, 6)) for val in group[column].tolist()])
            fw.write(seq + "\n")
    print(f"Tokenizer sequences saved to {out_txt}")

if __name__ == "__main__":
    make_tokenizer_sequences(
        in_csv="data/preprocessed_stock_data.csv",       # Ensure this is your processed data file!
        out_txt="data/tokenizer_sequences.txt",
        column="standardized_pct_change"
    )