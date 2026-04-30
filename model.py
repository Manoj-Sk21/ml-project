from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense

def build_model(input_shape):
    model = Sequential([
        Input(shape=input_shape),
        LSTM(50, return_sequences=True),
        LSTM(50),
        Dense(1),
    ])

    model.compile(optimizer='adam', loss='mean_squared_error')

    return model
