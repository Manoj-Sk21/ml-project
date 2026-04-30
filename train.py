from preprocess import load_data, preprocess_data, create_sequences
from model import build_model
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import numpy as np

def train_model(ticker="AAPL"):
    data = load_data(ticker)
    scaled_data, scaler = preprocess_data(data)
    
    X, y = create_sequences(scaled_data)
    
    # Train/Test split
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # Baseline model for comparison with LSTM
    lr = LinearRegression()
    lr.fit(X_train.reshape(X_train.shape[0], -1), y_train)
    lr_pred = lr.predict(X_test.reshape(X_test.shape[0], -1))
    lr_rmse = np.sqrt(mean_squared_error(y_test, lr_pred))
    
    model = build_model((X_train.shape[1], X_train.shape[2]))
    
    model.fit(X_train, y_train, epochs=10, batch_size=32)

    lstm_pred = model.predict(X_test)
    lstm_rmse = np.sqrt(mean_squared_error(y_test, lstm_pred))

    print("Linear Regression RMSE:", lr_rmse)
    print("LSTM RMSE:", lstm_rmse)
    
    model.save("model.h5")
    
    return model, scaler, X_test, y_test
