
# BPE Transformer for S&P 500 Time Series Prediction

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/downloads/release/python-390/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.10%2B-orange.svg)](https://pytorch.org/)
[![Hugging Face Tokenizers](https://img.shields.io/badge/Hugging%20Face-Tokenizers-blueviolet)](https://huggingface.co/docs/tokenizers/index)
[![Gradio App](https://img.shields.io/badge/Gradio-App-green)](https://gradio.app/)

## Table of Contents
- [Introduction](#introduction)
- [How it Works](#how-it-works)
  - [Data Acquisition](#data-acquisition)
  - [Data Preprocessing](#data-preprocessing)
  - [BPE Tokenization](#bpe-tokenization)
  - [Transformer Model Training](#transformer-model-training)
  - [Prediction](#prediction)
- [Project Structure](#project-structure)
- [Setup and Installation](#setup-and-installation)
- [Usage](#usage)
  - [Running the Data Pipeline](#running-the-data-pipeline)
  - [Training the BPE Tokenizer](#training-the-bpe-tokenizer)
  - [Training the Transformer Model](#training-the-transformer-model)
  - [Launching the Gradio App](#launching-the-gradio-app)
- [Gradio Application Demo](#gradio-application-demo)
- [Results and Metrics](#results-and-metrics)
- [Contributing](#contributing)
- [License](#license)

## Introduction
This project leverages a Byte Pair Encoding (BPE) Transformer architecture to model and predict financial time series data, specifically focusing on the daily percentage changes of S&P 500 stocks. The goal is to explore the effectiveness of BPE in compressing numerical sequences and a Transformer model in capturing complex dependencies for multi-step predictions.

## How it Works

### Data Acquisition
The system downloads historical stock data for a predefined list of S&P 500 tickers from Yahoo Finance. This data typically includes 'Open', 'High', 'Low', 'Close', 'Adj Close', and 'Volume' for each trading day.

### Data Preprocessing
Raw stock data undergoes several preprocessing steps:
1.  **Selection**: The 'Close' price is typically chosen for analysis.
2.  **Percentage Change Calculation**: Daily percentage changes are calculated for each stock. This helps in normalizing the scale of price movements and focusing on relative changes rather than absolute values.
3.  **Standardization**: The calculated percentage changes are then standardized (mean=0, standard deviation=1) using `StandardScaler`. This is crucial for neural networks as it helps in faster convergence and better performance. The trained scaler is saved for inverse transformation during prediction.

### BPE Tokenization
Instead of traditional numerical input, this project treats the sequence of standardized percentage changes as a "text" to be tokenized by a BPE algorithm.
1.  **Sequence Creation**: Each stock's standardized percentage change time series is converted into a space-separated string.
2.  **BPE Training**: A BPE tokenizer is trained on these sequences. BPE identifies common sub-sequences (or "byte pairs") and merges them into new tokens, effectively compressing the numerical sequences. This allows the model to learn representations of frequently occurring patterns in stock price movements.
3.  **Encoding/Decoding**: Utilities are provided to encode numerical sequences into BPE token IDs and decode token IDs back into numerical strings.

### Transformer Model Training
A custom BPE Transformer model is implemented using PyTorch.
1.  **Architecture**: The model utilizes an `nn.Embedding` layer for token and positional embeddings, followed by a `nn.TransformerEncoder` stack. A final linear layer predicts the next numerical value.
2.  **Dataset**: A custom `TimeSeriesRegressionDataset` prepares input sequences of BPE token IDs and corresponding target standardized numerical values.
3.  **Training Objective**: The model is trained using Mean Squared Error (MSE) loss, minimizing the difference between predicted standardized percentage changes and actual standardized percentage changes. An `Adam` optimizer and `ReduceLROnPlateau` scheduler are used for efficient training.

### Prediction
The trained Transformer model predicts future standardized percentage changes. These predictions are then inverse-transformed using the saved `StandardScaler` to bring them back to their original percentage change scale, making them interpretable. The Gradio application demonstrates this multi-step prediction process.

## Project Structure

```
.
├── app/
│   ├── app.py                     # Gradio application for inference
│   └── __pycache__/
├── data/
│   ├── download_stock_data.py     # Script to download raw stock data
│   ├── make_tokenizer_sequences.py # Script to convert preprocessed data to tokenizer input format
│   ├── preprocess.py              # Script to preprocess raw stock data
│   ├── preprocessed_stock_data.csv # Output of preprocessing (standardized percentage changes)
│   ├── standard_scaler.pkl        # Saved StandardScaler object
│   └── stock_data.csv             # Raw downloaded stock data
│   └── tokenizer_sequences.txt    # Input for BPE tokenizer training
├── model/
│   ├── bpe_transformer.pth        # Trained Transformer model weights
│   ├── train.py                   # Script for training the BPE Transformer model
│   ├── transformer.py             # Defines the BPETransformer model architecture
│   └── __pycache__/
├── requirements.txt               # Python dependencies
├── scripts/
│   └── compute_compressions.py    # (Optional) Script for analyzing BPE compression
└── tokenizer/
    ├── bpe_tokenizer.json         # Trained BPE tokenizer file
    ├── bpe_utils.py               # Utility functions for BPE encoding/decoding
    ├── train_tokenizer.py         # Script for training the BPE tokenizer
    └── __pycache__/
```

## Setup and Installation

1.  **Clone the repository:**
    ```bash
    git clone <repository_url>
    cd BPE\ Transformers\ Session\ 11
    ```

2.  **Create a virtual environment and activate it:**
    ```bash
    python -m venv venv
    # On Windows
    .\venv\Scripts\activate
    # On macOS/Linux
    source venv/bin/activate
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## Usage

### Running the Data Pipeline
First, download and preprocess the S&P 500 stock data.

1.  **Download Raw Stock Data:**
    ```bash
    python data/download_stock_data.py
    ```
    This will download stock data for a predefined list of S&P 500 tickers and save it to `data/stock_data.csv`. You can modify the `tickers` list in `download_stock_data.py` to include different stocks.

2.  **Preprocess Data and Save Scaler:**
    ```bash
    python data/preprocess.py
    ```
    This script calculates daily percentage changes, standardizes them, and saves the preprocessed data to `data/preprocessed_stock_data.csv` and the `StandardScaler` object to `data/standard_scaler.pkl`.

3.  **Generate Tokenizer Sequences:**
    ```bash
    python data/make_tokenizer_sequences.py
    ```
    This converts the `standardized_pct_change` column from `data/preprocessed_stock_data.csv` into a format suitable for BPE tokenizer training, saving it to `data/tokenizer_sequences.txt`.

### Training the BPE Tokenizer
Train the BPE tokenizer on the generated sequences.

```bash
python tokenizer/train_tokenizer.py --input data/tokenizer_sequences.txt --vocab_size 12000 --output tokenizer/bpe_tokenizer.json
```
You can adjust `vocab_size` as needed. The trained tokenizer will be saved as `tokenizer/bpe_tokenizer.json`.

### Training the Transformer Model
Train the BPE Transformer model for time series prediction.

```bash
python model/train.py
```
This script will train the `BPETransformer` model using the data generated in the previous steps and save the trained model weights to `model/bpe_transformer.pth`.

### Launching the Gradio App
Once the tokenizer, model, and scaler are trained and saved, you can launch the interactive Gradio application.

```bash
python app/app.py
```
This will start a local Gradio server, and you will get a URL in your console (usually `http://127.0.0.1:7860`). Open this URL in your web browser to interact with the application.

## Gradio Application Demo
The Gradio application provides an interactive interface where you can:
-   Input a sequence of space-separated **standardized numerical values** (representing stock percentage changes).
-   Specify the number of future predictions desired.
-   View tokenization and compression metrics, demonstrating how BPE processes the input.
-   See the model's generated next values, inverse-transformed back to their **original scale percentage changes**.
-   Visualize the input sequence and the multi-step predictions on a plot.

## Results and Metrics
The application displays:
-   **Tokenizer Vocabulary Size**: Indicates the richness of the BPE vocabulary.
-   **Target Compression Ratio**: A goal of >= 3.0x is set for the BPE compression of the input sequence. The app shows whether this target is met.
-   **Raw Item Count (Input)**: The number of numerical values in your input sequence.
-   **BPE Token Count (Input)**: The number of BPE tokens generated from your input.
-   **Compression Ratio (Input)**: The ratio of raw item count to BPE token count.
-   **Generated Predictions**: The predicted next percentage changes on their original scale.

## Contributing
Feel free to fork the repository, open issues, or submit pull requests.

## License
This project is open-sourced under the MIT License.
```