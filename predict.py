def predict(model, X_test, y_test, scaler):
    predictions = model.predict(X_test)
    predictions = scaler.inverse_transform(predictions)
    y_actual = scaler.inverse_transform(y_test.reshape(-1, 1))
    
    return y_actual, predictions
