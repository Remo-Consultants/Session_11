# app/app.py

import gradio as gr
import torch
from tokenizers import Tokenizer
import os
import matplotlib.pyplot as plt
import joblib # <--- NEW IMPORT for loading scaler
import numpy as np # <--- NEW IMPORT for numerical operations

# Import your model and tokenizer utilities
from model.transformer import BPETransformer
from tokenizer.bpe_utils import encode_sequence, decode_sequence

# --- Configuration Paths ---
TOKENIZER_PATH = "tokenizer/bpe_tokenizer.json"
MODEL_PATH = "model/bpe_transformer.pth"
SCALER_PATH = "data/standard_scaler.pkl" # <--- NEW: Path to saved scaler

# --- DEFAULT SETTINGS ---
DEFAULT_NUM_PREDICTIONS = 5

# --- Model & Tokenizer Loading ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = None
VOCAB_SIZE = 0
try:
    tokenizer = Tokenizer.from_file(TOKENIZER_PATH)
    VOCAB_SIZE = tokenizer.get_vocab_size()
    print(f"Tokenizer loaded successfully from {TOKENIZER_PATH}. Vocab size: {VOCAB_SIZE}")
except Exception as e:
    print(f"Error loading tokenizer: {e}")

model = None
scaler = None # <--- NEW: Initialize scaler
if tokenizer:
    try:
        model = BPETransformer(
            vocab_size=VOCAB_SIZE,
            embed_dim=256,
            num_layers=6,
            num_heads=8,
            ff_dim=512,
            dropout=0.2,
            max_seq_len=256
        ).to(DEVICE)
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        model.eval()
        print(f"Model loaded successfully from {MODEL_PATH}")

        # --- NEW: Load the scaler ---
        scaler = joblib.load(SCALER_PATH)
        print(f"StandardScaler loaded successfully from {SCALER_PATH}")

    except Exception as e:
        print(f"Error loading model or scaler: {e}")

# --- Prediction Function ---
def predict_next_value(input_sequence_str, num_predictions):
    empty_fig = plt.figure()
    plt.close(empty_fig)
    
    if not tokenizer or not model or not scaler: # <--- Check if scaler is loaded
        return "Error: Model, tokenizer, or scaler not loaded. Check server logs.", "", empty_fig

    input_sequence_str = input_sequence_str.strip()
    if not input_sequence_str:
        return "Please enter a valid time series sequence.", "", empty_fig

    raw_numbers_str = input_sequence_str.split(" ")
    raw_len = len(raw_numbers_str)
    if raw_len == 0:
         return "Please enter a valid time series sequence with numbers.", "", empty_fig

    input_values = []
    try:
        input_values = [float(num) for num in raw_numbers_str if num]
    except ValueError:
        return "Invalid input: Please ensure all values are valid numbers.", "", empty_fig

    generated_predictions_standardized = []
    current_input_values_standardized = list(input_values) # Values already standardized
    
    max_context_len = model.max_seq_len 

    for _ in range(num_predictions):
        current_sequence_str = " ".join([f"{v:.6f}" for v in current_input_values_standardized])

        encoded_ids = encode_sequence(tokenizer, current_sequence_str, seq_len=max_context_len)
        
        if len(encoded_ids) < 2: 
            break 
            
        model_input_ids = encoded_ids[:-1]
        model_input_tensor = torch.tensor(model_input_ids, dtype=torch.long).unsqueeze(0).to(DEVICE)
        
        if model_input_tensor.numel() == 0:
             break 

        with torch.no_grad():
            predicted_outputs = model(model_input_tensor) 

        next_predicted_value_item_standardized = predicted_outputs[0, len(model_input_ids) - 1].item()
        
        generated_predictions_standardized.append(next_predicted_value_item_standardized)
        current_input_values_standardized.append(next_predicted_value_item_standardized)
        
        if len(current_input_values_standardized) > max_context_len:
            current_input_values_standardized = current_input_values_standardized[-max_context_len:]

    # --- NEW: Inverse transform generated predictions to original percentage change scale ---
    # Reshape for inverse_transform if scaler expects 2D array
    if generated_predictions_standardized:
        generated_predictions_standardized_2d = np.array(generated_predictions_standardized).reshape(-1, 1)
        generated_predictions_original_scale = scaler.inverse_transform(generated_predictions_standardized_2d).flatten().tolist()
    else:
        generated_predictions_original_scale = []

    # --- Also inverse transform the input values for the plot ---
    # This assumes the input values are from the same standardization process
    input_values_original_scale = scaler.inverse_transform(np.array(input_values).reshape(-1, 1)).flatten().tolist()


    encoded_ids_initial = encode_sequence(tokenizer, input_sequence_str, seq_len=model.max_seq_len)
    tokenized_len_initial = len([_id for _id in encoded_ids_initial if _id != 0])
    displayed_tokens_initial = decode_sequence(tokenizer, encoded_ids_initial)

    compression_ratio = 0.0
    compression_status = ""
    if tokenized_len_initial > 0:
        compression_ratio = raw_len / tokenized_len_initial
        if compression_ratio >= 3.0:
            compression_status = "✅ Target (>=3.0x) achieved!"
        else:
            compression_status = "❌ Target (<3.0x) not met for this input."

    metrics_output = (
        f"Tokenized Input Sequence: {displayed_tokens_initial}\n"
        f"Raw Item Count (Input): {raw_len}\n"
        f"BPE Token Count (Input): {tokenized_len_initial}\n"
        f"Compression Ratio (Input): {compression_ratio:.4f}x {compression_status}\n"
    )

    prediction_output_text = f"Generated {num_predictions} Next **Original Scale** Percentage Changes:\n" + \
                             "\n".join([f"{val:.4f}" for val in generated_predictions_original_scale])


    fig_input_output = plt.figure(figsize=(12, 6))
    # --- Plot original scale input and predictions ---
    plt.plot(input_values_original_scale, marker='o', linestyle='-', color='blue', label='Input Sequence (Original Scale % Change)')
    
    prediction_indices = range(len(input_values_original_scale), len(input_values_original_scale) + len(generated_predictions_original_scale))
    plt.plot(prediction_indices, generated_predictions_original_scale, marker='x', linestyle='--', color='red', label=f'Predicted {num_predictions} Values (Original Scale % Change)')
    
    plt.title(f'Input Sequence and {num_predictions}-Step Prediction (Original Scale Percentage Change)')
    plt.xlabel('Time Step')
    plt.ylabel('Value (Original Scale Percentage Change)') # <--- Changed label
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    return metrics_output, prediction_output_text, fig_input_output


# --- Gradio Interface ---
if tokenizer and model and scaler: # <--- Check for scaler
    vocab_status = "✅ >= 5,000 tokens" if VOCAB_SIZE >= 5000 else "❌ < 5,000 tokens"
    app_description = (
        f"This application demonstrates a BPE Transformer for time series data.\n"
        f"**Tokenizer Vocabulary Size:** {VOCAB_SIZE} tokens ({vocab_status})\n"
        f"**Target Compression Ratio:** >= 3.0x (checked for input below)\n\n"
        f"Enter a sequence of space-separated **standardized numerical values**. " # <--- Clarified input
        f"The model will tokenize it, compute compression, and generate the **next {DEFAULT_NUM_PREDICTIONS} percentage changes on their original scale**." # <--- Clarified output
    )

    with gr.Blocks(title="BPE Transformer for Time Series") as demo:
        gr.Markdown(f"# BPE Transformer for Time Series (Multi-Step Value Prediction)")
        gr.Markdown(app_description)

        with gr.Row():
            input_component = gr.Textbox(
                lines=5,
                label="Enter Time Series Sequence (space-separated standardized numbers)",
                placeholder="Example: -0.523 0.124 -0.005 0.321"
            )
            num_predictions_slider = gr.Slider(minimum=1, maximum=100, value=DEFAULT_NUM_PREDICTIONS, step=1, label="Number of Predictions")
        
        with gr.Row():
            clear_button = gr.ClearButton()
            submit_button = gr.Button("Submit", variant="primary")

        with gr.Row(): 
            with gr.Column(scale=1):
                output_metrics_component = gr.Textbox(label="Tokenization & Compression Metrics", lines=10)
                output_prediction_component = gr.Textbox(label=f"Model Prediction ({DEFAULT_NUM_PREDICTIONS} Steps)", lines=15)
            with gr.Column(scale=2):
                output_input_plot = gr.Plot(label=f"Input Sequence & {DEFAULT_NUM_PREDICTIONS}-Step Prediction")

        submit_button.click(
            fn=predict_next_value,
            inputs=[input_component, num_predictions_slider],
            outputs=[
                output_metrics_component,
                output_prediction_component,
                output_input_plot
            ]
        )
        clear_button.click(
            fn=lambda: ["", "", None], # Clear all textboxes and plots (3 outputs now)
            outputs=[
                input_component,
                output_metrics_component,
                output_prediction_component,
                output_input_plot
            ]
        )

    demo.launch()
else:
    print("Gradio interface not launched due to model/tokenizer loading errors.")
    gr.Interface(
        fn=lambda x: "Initialization Error: Model, tokenizer, or scaler could not be loaded. Check logs.", # <--- Updated error message
        inputs="textbox",
        outputs="textbox",
        title="BPE Transformer App (Error)",
        description="App failed to load. See console for details.",
        allow_flagging="never"
    ).launch()