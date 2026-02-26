
import logging
from pathlib import Path
from typing import Dict, Tuple, Any, Union

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.manifold import TSNE

import joblib

import tensorflow as tf
from tensorflow.keras.models import Sequential, Model, load_model
from tensorflow.keras.layers import LSTM, Dense, Input

# ============================================================================
# Configuration & Constants
# ============================================================================
# Data paths
DATA_PATH = Path("uber_lyft_100k_BEST_READY_FOR_ML.csv")

# LSTM configuration
LSTM_DEFAULT_SEQ_LEN = 12
LSTM_MODEL_PATH = Path("lstm_model.h5")
LSTM_SCALER_PATH = Path("lstm_scaler.pkl")

# Autoencoder configuration
AE_MODEL_PATH = Path("autoencoder.h5")
ENCODER_MODEL_PATH = Path("encoder.h5")
AE_SCALER_PATH = Path("ae_scaler.pkl")

# Feature set
FEATURES = [
    'distance', 'surge_multiplier', 'surge_effect', 'hour', 'dayofweek',
    'is_weekend', 'is_rush_hour', 'is_night', 'temp', 'rain', 'humidity',
    'clouds', 'wind', 'price_per_mile', 'is_uber', 'rainy', 'source_te',
    'destination_te', 'name_te'
]

# Logging setup
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
logger = logging.getLogger(__name__)


def _ensure_parent_dir(path: Path) -> None:
    """Ensure the parent directory for `path` exists."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except Exception:
        # Best-effort: ignore if cannot create (e.g., current directory)
        logger.debug("Could not ensure parent directory for %s", path)


# ============================================================================
# Data Loading & Preparation
# ============================================================================
@st.cache_data
def load_data(path: Union[str, Path] = DATA_PATH) -> pd.DataFrame:
    """
    Load dataset from CSV file.
    
    Args:
        path: Path to CSV file
        
    Returns:
        Loaded DataFrame
    """
    try:
        df = pd.read_csv(path)
        logger.info("Data loaded successfully: %s", df.shape)
        return df
    except FileNotFoundError:
        logger.exception("Data file not found: %s", path)
        raise


def prepare_lstm_series(
    df: pd.DataFrame,
    sequence_length: int = LSTM_DEFAULT_SEQ_LEN,
    scaler: MinMaxScaler = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, MinMaxScaler, np.ndarray]:
    """
    Prepare time series data for LSTM training.
    
    Aggregates hourly average prices and creates windowed sequences
    for training and testing.
    
    Args:
        df: Input DataFrame with price data
        sequence_length: Number of time steps in each sequence
        scaler: Optional pre-fitted scaler. If None, a new one is created.
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test, scaler, price_series)
    """
    # Aggregate hourly average prices
    hourly = df.groupby(['dayofweek', 'hour'])['price'].mean().reset_index()
    hourly = hourly.sort_values(['dayofweek', 'hour'])
    price_series = hourly['price'].values

    # Scale the data
    if scaler is None:
        scaler = MinMaxScaler()
        price_scaled = scaler.fit_transform(price_series.reshape(-1, 1)).flatten()
    else:
        price_scaled = scaler.transform(price_series.reshape(-1, 1)).flatten()

    # Create windowed sequences
    X, y = [], []
    for i in range(sequence_length, len(price_scaled)):
        X.append(price_scaled[i-sequence_length:i])
        y.append(price_scaled[i])

    X = np.array(X).reshape(-1, sequence_length, 1)
    y = np.array(y)

    # Split into train/test (80/20)
    train_size = int(len(X) * 0.8)
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]

    logger.info(f"LSTM data prepared: train={X_train.shape}, test={X_test.shape}")
    return X_train, X_test, y_train, y_test, scaler, price_series


def build_lstm_model(sequence_length: int) -> Sequential:
    """
    Build LSTM model architecture.
    
    Args:
        sequence_length: Number of time steps
        
    Returns:
        Compiled Keras Sequential model
    """
    model = Sequential([
        LSTM(100, return_sequences=True, input_shape=(sequence_length, 1)),
        LSTM(100),
        Dense(50, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    logger.info("LSTM model built successfully")
    return model


def train_lstm(
    df: pd.DataFrame,
    sequence_length: int = 12,
    epochs: int = 50,
    batch_size: int = 8
) -> Dict[str, Any]:
    """
    Train LSTM model on time series data.
    
    Args:
        df: Input DataFrame
        sequence_length: Number of time steps
        epochs: Number of training epochs
        batch_size: Batch size for training
        
    Returns:
        Dictionary containing model, metrics, and data
    """
    X_train, X_test, y_train, y_test, scaler, price_series = prepare_lstm_series(
        df, sequence_length=sequence_length, scaler=None
    )

    model = build_lstm_model(sequence_length)
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        verbose=0,
        validation_data=(X_test, y_test)
    )

    y_pred_scaled = model.predict(X_test, verbose=0).flatten()
    y_pred = scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
    y_true = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

    rmse = np.sqrt(np.mean((y_pred - y_true) ** 2))
    logger.info(f"LSTM training complete. RMSE: {rmse:.4f}")

    return {
        "model": model,
        "rmse": rmse,
        "y_true": y_true,
        "y_pred": y_pred,
        "history": history,
        "scaler": scaler,
        "X_test": X_test,
        "sequence_length": sequence_length
    }


def save_lstm_artifacts(model: Model, scaler: MinMaxScaler) -> None:
    """
    Save trained LSTM model and scaler to disk.
    
    Args:
        model: Trained Keras model
        scaler: Fitted scaler object
    """
    _ensure_parent_dir(LSTM_MODEL_PATH)
    _ensure_parent_dir(LSTM_SCALER_PATH)
    model.save(str(LSTM_MODEL_PATH))
    joblib.dump(scaler, str(LSTM_SCALER_PATH))
    logger.info("LSTM artifacts saved: %s, %s", LSTM_MODEL_PATH, LSTM_SCALER_PATH)


def load_lstm_result(df: pd.DataFrame, sequence_length: int) -> Dict[str, Any]:
    """
    Load pre-trained LSTM model and evaluate on data.
    
    Args:
        df: Input DataFrame
        sequence_length: Number of time steps (must match trained model)
        
    Returns:
        Dictionary with model results, or None if artifacts not found
    """
    if not (LSTM_MODEL_PATH.exists() and LSTM_SCALER_PATH.exists()):
        logger.warning("LSTM artifacts not found on disk")
        return None

    try:
        model = load_model(str(LSTM_MODEL_PATH), compile=False)
        model.compile(optimizer='adam', loss='mse')
    except Exception:
        logger.exception("Failed to load LSTM model from %s", LSTM_MODEL_PATH)
        return None
        
    scaler = joblib.load(str(LSTM_SCALER_PATH))

    X_train, X_test, y_train, y_test, scaler, price_series = prepare_lstm_series(
        df, sequence_length=sequence_length, scaler=scaler
    )

    y_pred_scaled = model.predict(X_test, verbose=0).flatten()
    y_pred = scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
    y_true = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

    rmse = np.sqrt(np.mean((y_pred - y_true) ** 2))
    logger.info(f"LSTM model loaded. RMSE: {rmse:.4f}")

    return {
        "model": model,
        "rmse": rmse,
        "y_true": y_true,
        "y_pred": y_pred,
        "scaler": scaler,
        "X_test": X_test,
        "sequence_length": sequence_length
    }


# ============================================================================
# Autoencoder Models
# ============================================================================
def prepare_autoencoder_data(
    df: pd.DataFrame,
    scaler: StandardScaler = None
) -> Tuple[np.ndarray, np.ndarray, StandardScaler]:
    """
    Prepare features for autoencoder training.
    
    Args:
        df: Input DataFrame
        scaler: Optional pre-fitted scaler
        
    Returns:
        Tuple of (X_original, X_scaled, scaler)
    """
    X = df[FEATURES].values
    if scaler is None:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = scaler.transform(X)
    return X, X_scaled, scaler


def build_autoencoder(input_dim: int, encoding_dim: int = 8) -> Tuple[Model, Model]:
    """
    Build and compile autoencoder model.
    
    Args:
        input_dim: Number of input features
        encoding_dim: Dimension of latent space
        
    Returns:
        Tuple of (autoencoder, encoder) models
    """
    input_layer = Input(shape=(input_dim,))
    encoded = Dense(32, activation='relu')(input_layer)
    encoded = Dense(16, activation='relu')(encoded)
    encoded = Dense(encoding_dim, activation='relu', name='encoder')(encoded)

    decoded = Dense(16, activation='relu')(encoded)
    decoded = Dense(32, activation='relu')(decoded)
    decoded = Dense(input_dim, activation='linear')(decoded)

    autoencoder = Model(input_layer, decoded)
    encoder = Model(input_layer, encoded)

    autoencoder.compile(optimizer='adam', loss='mse')
    logger.info(f"Autoencoder built: input_dim={input_dim}, encoding_dim={encoding_dim}")
    return autoencoder, encoder


def train_autoencoder(
    df: pd.DataFrame,
    encoding_dim: int = 8,
    epochs: int = 50,
    batch_size: int = 256,
    tsne_samples: int = 5000
) -> Dict[str, Any]:
    """
    Train autoencoder and compute latent space visualization.
    
    Args:
        df: Input DataFrame
        encoding_dim: Dimension of latent space
        epochs: Training epochs
        batch_size: Batch size
        tsne_samples: Number of samples for t-SNE visualization
        
    Returns:
        Dictionary with autoencoder results and metrics
    """
    X, X_scaled, scaler = prepare_autoencoder_data(df, scaler=None)
    input_dim = X_scaled.shape[1]

    autoencoder, encoder = build_autoencoder(input_dim, encoding_dim)

    history = autoencoder.fit(
        X_scaled, X_scaled,
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        verbose=0
    )

    X_pred = autoencoder.predict(X_scaled, verbose=0)
    mse = np.mean(np.power(X_scaled - X_pred, 2), axis=1)

    recon_error_mean = float(np.mean(mse))
    recon_rmse_scaled = float(np.sqrt(np.mean(mse)))
    recon_rmse_original = float(np.sqrt(np.mean(mse)) * np.std(X, axis=0).mean())

    # Compute t-SNE visualization
    latent_features = encoder.predict(X_scaled, verbose=0)
    n_samples = min(tsne_samples, latent_features.shape[0])
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    X_2d = tsne.fit_transform(latent_features[:n_samples])
    prices_for_tsne = df['price'][:n_samples].values

    logger.info(f"Autoencoder training complete. Recon error: {recon_error_mean:.6f}")

    return {
        "autoencoder": autoencoder,
        "encoder": encoder,
        "history": history,
        "mse": mse,
        "recon_error_mean": recon_error_mean,
        "recon_rmse_scaled": recon_rmse_scaled,
        "recon_rmse_original": recon_rmse_original,
        "X_2d": X_2d,
        "prices_for_tsne": prices_for_tsne,
        "scaler": scaler
    }


def save_autoencoder_artifacts(autoencoder: Model, encoder: Model, scaler: StandardScaler) -> None:
    """
    Save autoencoder models and scaler to disk.
    
    Args:
        autoencoder: Trained autoencoder model
        encoder: Trained encoder model
        scaler: Fitted scaler
    """
    _ensure_parent_dir(AE_MODEL_PATH)
    _ensure_parent_dir(ENCODER_MODEL_PATH)
    _ensure_parent_dir(AE_SCALER_PATH)
    autoencoder.save(str(AE_MODEL_PATH))
    encoder.save(str(ENCODER_MODEL_PATH))
    joblib.dump(scaler, str(AE_SCALER_PATH))
    logger.info("Autoencoder artifacts saved: %s, %s, %s", AE_MODEL_PATH, ENCODER_MODEL_PATH, AE_SCALER_PATH)


def load_autoencoder_result(df: pd.DataFrame, tsne_samples: int = 5000) -> Dict[str, Any]:
    """
    Load pre-trained autoencoder and evaluate on data.
    
    Args:
        df: Input DataFrame
        tsne_samples: Number of samples for t-SNE
        
    Returns:
        Dictionary with autoencoder results, or None if artifacts not found
    """
    # Diagnostic: log current working directory and artifact existence
    cwd = Path.cwd()
    logger.info("Looking for autoencoder artifacts in cwd=%s", cwd)
    exists_map = {
        'autoencoder': AE_MODEL_PATH.exists(),
        'encoder': ENCODER_MODEL_PATH.exists(),
        'scaler': AE_SCALER_PATH.exists()
    }
    logger.info("Artifact exists: %s", exists_map)

    if not all(exists_map.values()):
        missing = [k for k, v in exists_map.items() if not v]
        logger.warning("Autoencoder artifacts missing: %s", missing)
        return None

    try:
        # Load without compiling to avoid deserializing training-time
        # objects (optimizers, metric instances) that may not be
        # available in the current environment.
        autoencoder = load_model(str(AE_MODEL_PATH), compile=False)
        encoder = load_model(str(ENCODER_MODEL_PATH), compile=False)
        scaler = joblib.load(str(AE_SCALER_PATH))
    except Exception as exc:
        logger.exception("Failed to load autoencoder artifacts from disk")
        raise RuntimeError(f"Failed to load autoencoder artifacts: {exc}") from exc

    X, X_scaled, scaler = prepare_autoencoder_data(df, scaler=scaler)

    X_pred = autoencoder.predict(X_scaled, verbose=0)
    mse = np.mean(np.power(X_scaled - X_pred, 2), axis=1)

    recon_error_mean = float(np.mean(mse))
    recon_rmse_scaled = float(np.sqrt(np.mean(mse)))
    recon_rmse_original = float(np.sqrt(np.mean(mse)) * np.std(X, axis=0).mean())

    latent_features = encoder.predict(X_scaled, verbose=0)

    n_samples = min(tsne_samples, latent_features.shape[0])
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    X_2d = tsne.fit_transform(latent_features[:n_samples])
    prices_for_tsne = df['price'][:n_samples].values

    logger.info(f"Autoencoder loaded. Recon error: {recon_error_mean:.6f}")

    return {
        "autoencoder": autoencoder,
        "encoder": encoder,
        "mse": mse,
        "recon_error_mean": recon_error_mean,
        "recon_rmse_scaled": recon_rmse_scaled,
        "recon_rmse_original": recon_rmse_original,
        "X_2d": X_2d,
        "prices_for_tsne": prices_for_tsne,
        "scaler": scaler
    }


# ============================================================================
# Streamlit UI - LSTM Page
# ============================================================================
def page_lstm(df: pd.DataFrame) -> None:
    """
    LSTM model training and evaluation interface.
    
    Args:
        df: Input DataFrame with time series data
    """
    st.header("📈 LSTM – Time Series Price Prediction")
    st.caption("Predict average trip prices based on historical price sequences.")

    col1, col2, col3 = st.columns(3)
    with col1:
        seq_len = st.number_input("Sequence length (hours)", 4, 48, LSTM_DEFAULT_SEQ_LEN)
    with col2:
        epochs = st.number_input("Epochs", 5, 200, 50)
    with col3:
        batch_size = st.number_input("Batch size", 4, 128, 8)

    col_train, col_load = st.columns(2)

    result = None

    with col_train:
        if st.button("🚀 Train & Save LSTM Model"):
            with st.spinner("Training LSTM model..."):
                try:
                    result = train_lstm(df, sequence_length=seq_len, epochs=epochs, batch_size=batch_size)
                    save_lstm_artifacts(result["model"], result["scaler"])
                    st.success(f"✅ Training complete – RMSE = {result['rmse']:.3f} USD")
                except Exception:
                    logger.exception("LSTM training failed")
                    st.error("❌ Training failed. See logs for details.")

    with col_load:
        if st.button("📂 Load Saved LSTM Model"):
            with st.spinner("Loading saved model..."):
                try:
                    loaded = load_lstm_result(df, sequence_length=seq_len)
                    if loaded is None:
                        st.error("❌ No saved model found. Train a model first.")
                    else:
                        result = loaded
                        st.success(f"✅ Model loaded – RMSE = {result['rmse']:.3f} USD")
                except Exception:
                    logger.exception("LSTM loading failed")
                    st.error("❌ Loading failed. See logs for details.")

    if result is not None:
        st.subheader("📊 Actual vs Predicted (Test Set)")
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(result["y_true"], label='Actual Price', linewidth=2)
        ax.plot(result["y_pred"], label='LSTM Prediction', linewidth=2)
        ax.set_title('Uber/Lyft Average Price Prediction')
        ax.set_xlabel('Time (test steps)')
        ax.set_ylabel('Price (USD)')
        ax.grid(True, alpha=0.3)
        ax.legend()
        st.pyplot(fig)

        # Showcase last sequence example
        st.subheader("🔍 Recent Prediction Example")
        last_seq = result["X_test"][-1].flatten()
        last_seq_original = result["scaler"].inverse_transform(
            last_seq.reshape(-1, 1)
        ).flatten()
        next_pred_scaled = result["model"].predict(
            result["X_test"][-1].reshape(1, result["sequence_length"], 1),
            verbose=0
        ).flatten()[0]
        next_pred = result["scaler"].inverse_transform(
            np.array([[next_pred_scaled]])
        ).flatten()[0]

        st.write("Historical prices from the last test sequence:")
        st.line_chart(pd.DataFrame({"price": last_seq_original}))

        st.metric("Next predicted price", f"{next_pred:.2f} USD")

        # -------------------------
        # Manual sequence forecast
        # -------------------------
        st.subheader("📉 Manual sequence forecast")
        st.caption("Enter a recent sequence of unscaled prices to forecast the next price.")

        seq_len = int(result.get("sequence_length", 12))

        # Default sequence: use last test sequence (original scale) if available
        try:
            defaults = list(last_seq_original[:seq_len])
            if len(defaults) < seq_len:
                defaults = defaults + [float(df['price'].median())] * (seq_len - len(defaults))
        except Exception:
            defaults = [float(df['price'].median())] * seq_len

        # Initialize session state for forecast results
        if "forecast_result" not in st.session_state:
            st.session_state.forecast_result = None

        # Use a form to properly handle input state across reruns
        with st.form(key="manual_forecast_form", clear_on_submit=False):
            # Layout inputs in 6 columns for compactness
            cols = st.columns(6)
            manual_seq = []
            for i in range(seq_len):
                col = cols[i % 6]
                with col:
                    manual_seq.append(
                        st.number_input(
                            f"t-{seq_len - i}",
                            value=float(defaults[i]),
                            step=0.01,
                            format="%.3f",
                            key=f"form_manual_seq_{i}"
                        )
                    )

            forecast_submit = st.form_submit_button("🔍 Forecast Next Price")

        if forecast_submit:
            try:
                logger.info("Manual forecast submitted: seq_len=%s", seq_len)
                logger.debug("Manual sequence input: %s", manual_seq)
                # Prepare input: scale and reshape to (1, seq_len, 1)
                seq_arr = np.array(manual_seq, dtype=float).reshape(-1, 1)
                scaler = result["scaler"]
                seq_scaled = scaler.transform(seq_arr).flatten()
                x_input = seq_scaled.reshape(1, seq_len, 1)

                pred_scaled = result["model"].predict(x_input, verbose=0).flatten()[0]
                pred = scaler.inverse_transform(np.array([[pred_scaled]])).flatten()[0]

                logger.info("Manual forecast result: pred=%s", pred)

                # Store in session state so it persists
                st.session_state.forecast_result = {
                    "pred": pred,
                    "seq": manual_seq.copy(),
                    "seq_len": seq_len
                }
                st.success("✅ Forecast complete!")

            except Exception as e:
                logger.exception("Manual forecast failed")
                st.error("Forecast failed. See logs for details.")

        # Display forecast results if they exist
        if st.session_state.forecast_result is not None:
            forecast_data = st.session_state.forecast_result
            pred = forecast_data["pred"]
            seq = forecast_data["seq"]
            seq_len_result = forecast_data["seq_len"]
            
            col_m1, col_m2 = st.columns(2)
            with col_m1:
                st.metric("🎯 Predicted Next Price", f"{pred:.2f} USD")
            with col_m2:
                st.metric("📊 Sequence Length", f"{seq_len_result}")

            # Small visualization: sequence + predicted next point
            fig2, ax2 = plt.subplots(figsize=(8, 3))
            ax2.plot(list(range(-seq_len_result, 0)), [float(v) for v in seq], marker='o', linewidth=2, markersize=6, label='Input Sequence', color='steelblue')
            ax2.plot(0, pred, marker='X', color='red', markersize=14, label='Predicted Next', zorder=5)
            ax2.set_xlabel('Time Steps')
            ax2.set_ylabel('Price (USD)')
            ax2.legend(loc='best')
            ax2.grid(alpha=0.3)
            st.pyplot(fig2)
            
            # Clear button to reset forecast
            if st.button("🔄 Clear Forecast", key="clear_forecast"):
                st.session_state.forecast_result = None
                st.rerun()


# ============================================================================
# Streamlit UI - Autoencoder Page
# ============================================================================
def page_autoencoder(df: pd.DataFrame) -> None:
    """
    Autoencoder model training, evaluation, and feature analysis interface.
    
    Args:
        df: Input DataFrame with trip features
    """
    st.header("🧬 Autoencoder – Feature Compression & Reconstruction")
    st.caption(
        "Compress features to a lower-dimensional latent space and analyze "
        "reconstruction patterns. Visualize trip clusters in fingerprint space."
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        encoding_dim = st.number_input("Latent space dimension", 2, 32, 8)
    with col2:
        epochs = st.number_input("Epochs", 5, 200, 50)
    with col3:
        batch_size = st.number_input("Batch size", 32, 1024, 256)

    tsne_samples = st.slider("Samples for t-SNE visualization", 1000, 10000, 5000, step=500)

    col_train, col_load = st.columns(2)
    result = None

    with col_train:
        if st.button("🚀 Train & Save Autoencoder"):
            with st.spinner("Training autoencoder and computing t-SNE..."):
                try:
                    result = train_autoencoder(
                        df,
                        encoding_dim=encoding_dim,
                        epochs=epochs,
                        batch_size=batch_size,
                        tsne_samples=tsne_samples
                    )
                    save_autoencoder_artifacts(result["autoencoder"], result["encoder"], result["scaler"])
                    st.success("✅ Training complete – model and artifacts saved")
                except Exception:
                    logger.exception("Autoencoder training failed")
                    st.error("❌ Training failed. See logs for details.")

    with col_load:
        if st.button("📂 Load Saved Autoencoder"):
            with st.spinner("Loading saved autoencoder..."):
                try:
                    loaded = load_autoencoder_result(df, tsne_samples=tsne_samples)
                    if loaded is None:
                        st.error(
                            "❌ No saved model found. Train a model first.\n"
                            f"Looking for: {AE_MODEL_PATH.resolve()}, {ENCODER_MODEL_PATH.resolve()}, {AE_SCALER_PATH.resolve()}"
                        )
                    else:
                        result = loaded
                        st.success("✅ Model loaded and metrics recomputed")
                except Exception as e:
                    logger.exception("Autoencoder loading failed")
                    st.error(f"❌ Loading failed: {e}")

    if result is None:
        st.info("Train a model or load a saved one to see results and run analysis.")
        return

    # Results tabs
    tab1, tab2, tab3 = st.tabs(["📊 Metrics", "🗺 Visualization", "🧪 Single Trip Analysis"])

    with tab1:
        st.subheader("📊 Reconstruction Error Summary")
        col_metric1, col_metric2, col_metric3 = st.columns(3)
        with col_metric1:
            st.metric("Mean Recon Error", f"{result['recon_error_mean']:.6f}")
        with col_metric2:
            st.metric("RMSE (scaled)", f"{result['recon_rmse_scaled']:.6f}")
        with col_metric3:
            st.metric("RMSE (original)", f"{result['recon_rmse_original']:.4f}")

        fig_err, ax_err = plt.subplots(figsize=(10, 4))
        ax_err.hist(result["mse"], bins=50, alpha=0.7, color='steelblue')
        ax_err.set_title("Distribution of Reconstruction Error (MSE)")
        ax_err.set_xlabel("MSE")
        ax_err.set_ylabel("Frequency")
        ax_err.grid(alpha=0.3)
        st.pyplot(fig_err)

    with tab2:
        st.subheader("🗺 t-SNE Latent Space Visualization (colored by price)")
        fig_tsne, ax_tsne = plt.subplots(figsize=(10, 8))
        scatter = ax_tsne.scatter(
            result["X_2d"][:, 0],
            result["X_2d"][:, 1],
            c=result["prices_for_tsne"],
            cmap="viridis",
            alpha=0.7,
            s=30
        )
        plt.colorbar(scatter, ax=ax_tsne, label="Price (USD)")
        ax_tsne.set_title('Trip Distribution in Autoencoder Latent Space')
        ax_tsne.set_xlabel('Dimension 1')
        ax_tsne.set_ylabel('Dimension 2')
        ax_tsne.grid(alpha=0.3)
        st.pyplot(fig_tsne)

    with tab3:
        st.subheader("🧪 Single Trip Reconstruction Analysis")
        st.caption("Manually configure trip details to analyze reconstruction quality.")

        with st.form("single_trip_form"):
            user_values = {}
            
            # ===== Group 1: Time & Context =====
            st.markdown("### ⏰ Time & Context")
            col_time1, col_time2, col_time3 = st.columns(3)
            
            with col_time1:
                day_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
                day_selected = st.selectbox("Day of Week", day_names, key="ae_day_of_week")
                user_values['dayofweek'] = float(day_names.index(day_selected))
            
            with col_time2:
                user_values['hour'] = float(st.slider("Hour of Day", 0, 23, int(df['hour'].median()), key="ae_hour_of_day"))
            
            with col_time3:
                user_values['is_weekend'] = float(st.checkbox("Is Weekend", key="ae_is_weekend"))
            
            col_time4, col_time5 = st.columns(2)
            
            with col_time4:
                user_values['is_rush_hour'] = float(st.checkbox("Is Rush Hour", key="ae_is_rush_hour"))
            
            with col_time5:
                user_values['is_night'] = float(st.checkbox("Is Night", key="ae_is_night"))
            
            # ===== Group 2: Trip & Company =====
            st.markdown("### 🚗 Trip & Company")
            col_trip1, col_trip2, col_trip3 = st.columns(3)
            
            with col_trip1:
                user_values['distance'] = st.number_input(
                    "Distance (miles)", 
                    value=float(df['distance'].median()), 
                    step=0.1,
                    key="ae_distance"
                )
            
            with col_trip2:
                user_values['price_per_mile'] = st.number_input(
                    "Price per Mile (USD)", 
                    value=float(df['price_per_mile'].median()), 
                    step=0.01,
                    key="ae_price_per_mile"
                )
            
            with col_trip3:
                user_values['surge_multiplier'] = st.slider(
                    "Surge Multiplier", 
                    0.0, 5.0, 
                    float(df['surge_multiplier'].median()), 
                    step=0.1,
                    key="ae_surge_multiplier"
                )
            
            col_trip4, col_trip5, col_trip6 = st.columns(3)
            
            with col_trip4:
                user_values['surge_effect'] = st.number_input(
                    "Surge Effect", 
                    value=float(df['surge_effect'].median()), 
                    step=0.01,
                    key="ae_surge_effect"
                )
            
            with col_trip5:
                company = st.selectbox("Company", ["Uber", "Lyft"], key="ae_company")
                user_values['is_uber'] = 1.0 if company == "Uber" else 0.0
            
            with col_trip6:
                user_values['rainy'] = float(st.checkbox("Rainy", key="ae_rainy"))
            
            # ===== Group 3: Weather =====
            st.markdown("### 🌦️ Weather")
            col_weather1, col_weather2, col_weather3 = st.columns(3)
            
            with col_weather1:
                user_values['temp'] = st.slider(
                    "Temperature (°F)", 
                    -20.0, 120.0, 
                    float(df['temp'].median()), 
                    step=1.0,
                    key="ae_temp"
                )
            
            with col_weather2:
                user_values['humidity'] = st.slider(
                    "Humidity (%)", 
                    0.0, 100.0, 
                    float(df['humidity'].median()), 
                    step=1.0,
                    key="ae_humidity"
                )
            
            with col_weather3:
                user_values['clouds'] = st.slider(
                    "Cloud Cover (%)", 
                    0.0, 100.0, 
                    float(df['clouds'].median()), 
                    step=1.0,
                    key="ae_clouds"
                )
            
            col_weather4, col_weather5 = st.columns(2)
            
            with col_weather4:
                user_values['rain'] = st.number_input(
                    "Rainfall (mm)", 
                    value=float(df['rain'].median()), 
                    step=0.1,
                    key="ae_rain"
                )
            
            with col_weather5:
                user_values['wind'] = st.number_input(
                    "Wind Speed (mph)", 
                    value=float(df['wind'].median()), 
                    step=0.1,
                    key="ae_wind"
                )
            
            # ===== Group 4: Encoded Features =====
            st.markdown("### 🏷️ Encoded Features")
            col_enc1, col_enc2, col_enc3 = st.columns(3)
            
            with col_enc1:
                user_values['source_te'] = st.number_input(
                    "Source (encoded)", 
                    value=float(df['source_te'].median()), 
                    step=0.01,
                    key="ae_source_te"
                )
            
            with col_enc2:
                user_values['destination_te'] = st.number_input(
                    "Destination (encoded)", 
                    value=float(df['destination_te'].median()), 
                    step=0.01,
                    key="ae_destination_te"
                )
            
            with col_enc3:
                user_values['name_te'] = st.number_input(
                    "Name (encoded)", 
                    value=float(df['name_te'].median()), 
                    step=0.01,
                    key="ae_name_te"
                )
            
            st.markdown("---")
            submitted = st.form_submit_button("🔍 Analyze Reconstruction", use_container_width=True)

        if submitted:
            try:
                logger.info("Autoencoder single-trip analysis submitted")
                logger.debug("User values for analysis: %s", user_values)
                # Build feature array in exact FEATURES order
                x = np.array([[user_values[f] for f in FEATURES]])
                x_scaled = result["scaler"].transform(x)
                x_recon_scaled = result["autoencoder"].predict(x_scaled, verbose=0)

                mse_single = float(np.mean(np.power(x_scaled - x_recon_scaled, 2)))
                rmse_single = float(np.sqrt(mse_single))

                col_m1, col_m2 = st.columns(2)
                with col_m1:
                    st.metric("MSE", f"{mse_single:.6f}")
                with col_m2:
                    st.metric("RMSE", f"{rmse_single:.6f}")

                # Reconstruct to original scale
                x_recon = result["scaler"].inverse_transform(x_recon_scaled)

                st.write("**Feature Reconstruction Comparison:**")
                comp_df = pd.DataFrame({
                    "Feature": FEATURES,
                    "Original": x.flatten(),
                    "Reconstructed": x_recon.flatten(),
                    "Error": np.abs(x.flatten() - x_recon.flatten())
                })
                comp_df = comp_df.sort_values("Error", ascending=False)
                st.dataframe(
                    comp_df.style.format({
                        "Original": "{:.3f}",
                        "Reconstructed": "{:.3f}",
                        "Error": "{:.3f}"
                    }),
                    use_container_width=True
                )
            except Exception as e:
                logger.exception("Single trip analysis failed")
                st.error("❌ Analysis failed. See logs for details.")


# ============================================================================
# Main Application
# ============================================================================
def main() -> None:
    """Initialize and run the Streamlit application."""
    st.set_page_config(
        page_title="Deep Learning – Uber/Lyft Analysis",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    st.title("🧠 Deep Learning Dashboard – Uber/Lyft Analysis")
    st.write(
        "Interactive interface for training and evaluating LSTM and Autoencoder models "
        "on ride-sharing data."
    )

    # Sidebar navigation
    st.sidebar.title("⚙️ Configuration")

    page = st.sidebar.radio(
        "Select Model",
        ["LSTM – Time Series Prediction", "Autoencoder – Feature Analysis"]
    )

    st.sidebar.markdown("---")
    st.sidebar.write("📂 Data Source")
    data_source = st.sidebar.radio("Choose data source", ["Local File", "Upload CSV"])

    # Load data
    try:
        if data_source == "Local File":
            df = load_data()
        else:
            uploaded = st.sidebar.file_uploader("Upload CSV file", type=["csv"])
            if uploaded is not None:
                df = pd.read_csv(uploaded)
                logger.info(f"File uploaded: {uploaded.name}")
            else:
                st.warning("Please upload a CSV file or use the local file.")
                st.stop()
    except Exception:
        logger.exception("Data loading failed")
        st.error("Failed to load data. See logs for details.")
        st.stop()

    # Data overview
    with st.expander("👀 Data Overview"):
        col_shape1, col_shape2 = st.columns(2)
        with col_shape1:
            st.metric("Rows", f"{df.shape[0]:,}")
        with col_shape2:
            st.metric("Columns", f"{df.shape[1]:,}")
        st.write(df.head(10))

    # Route to selected page
    if page.startswith("LSTM"):
        page_lstm(df)
    else:
        # Check if required features are present
        missing = [f for f in FEATURES if f not in df.columns]
        if missing:
            st.error(f"Missing required columns for Autoencoder: {missing}")
            st.stop()
        page_autoencoder(df)


if __name__ == "__main__":
    main()
