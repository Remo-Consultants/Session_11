# scripts/compute_compression.py

import os
import argparse
from tokenizers import Tokenizer

def compute_compression_ratio(
    raw_data_path,
    tokenizer_model_path,
    separator=" " # Separator used in tokenizer_sequences.txt
):
    """
    Computes the compression ratio of BPE tokenizer on raw time series data.

    Args:
        raw_data_path (str): Path to the raw sequence file (e.g., data/tokenizer_sequences.txt).
                             Each line should be a sequence of numbers separated by 'separator'.
        tokenizer_model_path (str): Path to the trained BPE tokenizer JSON file.
        separator (str): The separator used between numbers in the raw_data_path file.
    """
    if not os.path.exists(raw_data_path):
        raise FileNotFoundError(f"Raw data file not found: {raw_data_path}")
    if not os.path.exists(tokenizer_model_path):
        raise FileNotFoundError(f"Tokenizer model file not found: {tokenizer_model_path}")

    tokenizer = Tokenizer.from_file(tokenizer_model_path)

    raw_count = 0        # Count of individual numbers in the raw data
    token_count = 0      # Count of BPE tokens after encoding

    with open(raw_data_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f):
            line = line.strip()
            if not line:
                continue

            # Calculate raw count (number of actual numerical values)
            numbers = line.split(separator)
            raw_count += len(numbers)

            # Tokenize and get token count
            encoded = tokenizer.encode(line)
            token_count += len(encoded.ids)

    if token_count == 0:
        print("No tokens generated. Cannot compute compression ratio.")
        return

    compression_ratio = raw_count / token_count
    print(f"\n--- Compression Report ---")
    print(f"Raw data items (numbers): {raw_count}")
    print(f"BPE tokens generated:     {token_count}")
    print(f"Compression Ratio (Raw items / BPE tokens): {compression_ratio:.4f}x")

    if compression_ratio > 3.5:
        print(f"Target achieved! Compression ratio {compression_ratio:.4f}x is greater than 3.5x.")
    else:
        print(f"Target not met. Compression ratio {compression_ratio:.4f}x is less than 3.5x. Consider adjusting vocab_size or BPE parameters.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute BPE compression ratio.")
    parser.add_argument(
        "--raw_data",
        default="../data/tokenizer_sequences.txt",
        help="Path to the raw data file (e.g., ../data/tokenizer_sequences.txt)."
    )
    parser.add_argument(
        "--tokenizer_model",
        default="../tokenizer/bpe_tokenizer.json",
        help="Path to the trained BPE tokenizer JSON file (e.g., ../tokenizer/bpe_tokenizer.json)."
    )
    parser.add_argument(
        "--separator",
        default=" ",
        help="The separator used between numbers in the raw data file. Default is space."
    )
    args = parser.parse_args()

    compute_compression_ratio(args.raw_data, args.tokenizer_model, args.separator)