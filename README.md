# Deep Learning Dashboard — Uber/Lyft Analysis

A Streamlit-based dashboard for training and evaluating two deep-learning models on ride-sharing data: an LSTM for time-series price prediction and an Autoencoder for feature compression, reconstruction and visualization.

---

## Key Features
- Interactive Streamlit UI for training and loading models
- LSTM: hourly average price prediction using sliding-window sequences
- Autoencoder: compress trip features to latent space, reconstruct features, and visualize clusters with t-SNE
- Manual forecasting and single-trip reconstruction analysis inside the app

---

## Quick Start

Prerequisites
- Python 3.10+ (project tested under Python 3.10)
- See `requirements.txt` for exact dependencies

Install dependencies (use your virtual environment):

```bash
pip install -r requirements.txt
```

Run the Streamlit app:

```bash
streamlit run app.py
```

The app provides two main sections (selectable in the sidebar):
- "LSTM – Time Series Prediction": train/load an LSTM and visualize actual vs predicted prices; manual forecasting is supported.
- "Autoencoder – Feature Analysis": train/load an autoencoder, inspect reconstruction errors, and explore t-SNE visualizations.

---

## Important Files
- `app.py` — main Streamlit application and model training/evaluation code
- `uber_lyft_100k_BEST_READY_FOR_ML.csv` — default dataset (local CSV used by the app)
- `requirements.txt` — Python dependencies
- Model artifacts created/used by the app:
  - `lstm_model.h5` — saved LSTM model
  - `lstm_scaler.pkl` — scaler used for LSTM data
  - `autoencoder.h5`, `encoder.h5` — autoencoder and encoder models
  - `ae_scaler.pkl` — scaler for autoencoder features

If you prefer to use a different CSV, the app's sidebar supports uploading a CSV file.

---

## Usage Notes
- When training, the app will run model.fit in-process; on large epochs/datasets prefer running on a machine with GPU and monitor memory.
- Saved model artifacts are written to the project root (see file list above). If artifacts are missing, the app will prompt you to train first.
- Autoencoder's t-SNE computation can be slow for large sample counts — reduce the t-SNE sample slider if needed.

## Recommended Workflow
1. Inspect the dataset with the app's "Data Overview" expander.
2. For quick experiments, use the default parameters in each page and start with smaller epochs/batch sizes.
3. Save artifacts after successful training using the app buttons to reuse models later.

---

## Troubleshooting
- If the app fails to start, confirm dependencies are installed and Python interpreter is correct.
- If model loading fails, ensure the corresponding `.h5` and `.pkl` files exist in the project directory and were created with a compatible TensorFlow/Keras version.

---

## Contributing
Suggestions, fixes, and improvements are welcome. Open an issue or submit a PR with a concise description of your change.

---

## License
This repository does not include a formal license file. Add a license you prefer (e.g., MIT) if you plan to publish or share the project.
