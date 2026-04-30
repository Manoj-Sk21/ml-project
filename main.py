from train import train_model
from predict import predict
from visualize import plot_results

def main():
    ticker = input("Enter stock ticker (default AAPL): ").strip().upper() or "AAPL"
    model, scaler, X_test, y_test = train_model(ticker)
    
    actual, predicted = predict(model, X_test, y_test, scaler)
    
    plot_results(actual, predicted, ticker)

if __name__ == "__main__":
    main()
