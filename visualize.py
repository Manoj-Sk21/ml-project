import os

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.getcwd(), ".matplotlib"))

import matplotlib.pyplot as plt

def plot_results(actual, predicted, ticker="Stock"):
    plt.figure(figsize=(12, 6))
    
    plt.plot(actual, label="Actual Price", color="blue")
    plt.plot(predicted, label="Predicted Price", color="orange")
    
    plt.title(f"{ticker} Stock Price Prediction using LSTM")
    plt.xlabel("Time")
    plt.ylabel("Price")
    
    plt.legend()
    plt.grid()
    plt.show()
