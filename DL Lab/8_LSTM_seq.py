import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler


def create_sine_wave_data(seq_length=50, n_samples=1000):
    """Create synthetic sine wave data for sequence prediction"""
    t = np.linspace(0, 100, n_samples + seq_length)
    data = np.sin(t) + 0.1 * np.random.normal(size=len(t))

    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i + seq_length])
        y.append(data[i + seq_length])

    X = np.array(X)
    y = np.array(y)

    # Reshape for LSTM (samples, time steps, features)
    X = X.reshape((X.shape[0], X.shape[1], 1))

    return X, y, data


def lstm_sequence_prediction():
    # Generate data
    X, y, original_data = create_sine_wave_data()

    # Split data
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # Build LSTM model
    model = Sequential([
        LSTM(50, activation='tanh', return_sequences=True, input_shape=(50, 1)),
        LSTM(50, activation='tanh'),
        Dense(1)
    ])

    model.compile(optimizer='adam', loss='mse', metrics=['mae'])

    print("Model Architecture:")
    model.summary()

    # Train the model
    history = model.fit(X_train, y_train,
                        epochs=50,
                        batch_size=32,
                        validation_data=(X_test, y_test),
                        verbose=1)

    # Make predictions
    predictions = model.predict(X_test)

    # Plot results
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

    # Plot training history
    ax1.plot(history.history['loss'], label='Training Loss')
    ax1.plot(history.history['val_loss'], label='Validation Loss')
    ax1.set_title('Model Training History')
    ax1.set_ylabel('Loss')
    ax1.set_xlabel('Epoch')
    ax1.legend()
    ax1.grid(True)

    # Plot predictions vs actual
    test_indices = range(len(y_test))
    ax2.plot(test_indices, y_test, label='Actual', alpha=0.7)
    ax2.plot(test_indices, predictions, label='Predicted', alpha=0.7)
    ax2.set_title('LSTM Sequence Prediction: Actual vs Predicted')
    ax2.set_ylabel('Value')
    ax2.set_xlabel('Time Step')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.show()

    # Calculate final metrics
    final_train_loss = history.history['loss'][-1]
    final_val_loss = history.history['val_loss'][-1]
    print(f"\nFinal Training Loss: {final_train_loss:.4f}")
    print(f"Final Validation Loss: {final_val_loss:.4f}")


# Run LSTM demonstration
lstm_sequence_prediction()