# tokenizer/train_tokenizer.py

from tokenizers import Tokenizer, models, trainers, pre_tokenizers
import argparse
import os

def train_bpe_tokenizer(
    input_path,
    vocab_size=12000,
    output_path="bpe_tokenizer.json"
):
    """
    Trains a BPE tokenizer from a text file.
    Each line should be a separate "sequence" (e.g., a time series, text, etc.).
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")

    # Initialize a blank BPE model
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        show_progress=True,
        initial_alphabet=[]  # For numeric data, this can be []
    )

    print(f"Training BPE tokenizer on: {input_path} with vocab size: {vocab_size}")
    tokenizer.train([input_path], trainer)
    tokenizer.save(output_path)
    print(f"Tokenizer trained and saved to: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/tokenizer_sequences.txt", help="Input sequence file (one per line)")
    parser.add_argument("--vocab_size", type=int, default=12000, help="Size of the BPE vocabulary")
    parser.add_argument("--output", default="tokenizer/bpe_tokenizer.json", help="Output tokenizer .json file")
    args = parser.parse_args()
    train_bpe_tokenizer(args.input, args.vocab_size, args.output)