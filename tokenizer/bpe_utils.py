# tokenizer/bpe_utils.py

from tokenizers import Tokenizer

def load_tokenizer(tokenizer_path):
    """
    Loads a trained BPE tokenizer from a json file.
    Returns: Tokenizer object
    """
    tokenizer = Tokenizer.from_file(tokenizer_path)
    return tokenizer

def encode_sequence(tokenizer, sequence, seq_len=128, pad_id=0):
    """
    Tokenize and pad a single sequence for model input.
    Returns: input_ids (list of int)
    """
    encoding = tokenizer.encode(sequence)
    ids = encoding.ids[:seq_len]
    if len(ids) < seq_len:
        ids += [pad_id] * (seq_len - len(ids))
    return ids

def decode_sequence(tokenizer, token_ids):
    """
    Decodes a list of token ids back to a string.
    """
    return tokenizer.decode(token_ids, skip_special_tokens=True)

# Example usage:
if __name__ == "__main__":
    tok = load_tokenizer("tokenizer/bpe_tokenizer.json")
    # --- ADD THIS LINE TO CHECK TOKEN ID 0 ---
    print(f"Token ID 0 represents: {tok.id_to_token(0)}")

    # You can also check other IDs if you're curious
    # print(f"Token ID 1 represents: {tok.id_to_token(1)}")
    # print(f"Token ID 2 represents: {tok.id_to_token(2)}")

    # The rest is for demonstration
    seq = "1.01 1.20 0.32 0.43 2.56 2.44 2.11"
    input_ids = encode_sequence(tok, seq)
    print("Example encoded sequence:", input_ids)
    print("Example decoded sequence:", decode_sequence(tok, input_ids))