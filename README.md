# Cryptocurrency Price Forecasting

A time-series deep learning project that compares six TensorFlow/Keras models for forecasting the next closing-price observation of **Bitcoin (BTC)** and **Litecoin (LTC)**.

## Experiment

Each model uses a sliding window of **60 historical observations** to predict the next close. The experiment compares two input settings:

- **Univariate:** Closing-price history only.
- **Multivariate:** Open, high, low, close, volume, market capitalization, and a derived scaled-close feature.

The notebook trains LSTM, GRU, Conv1D + LSTM, Conv1D + GRU, LSTM + Dense, and GRU + Dense models. It uses a chronological 80/20 training and validation split and compares models using RMSE and MAPE.

## Results

Best-performing models within each asset and input setting in the saved six-model run:

| Asset | Input setting | Model | RMSE | MAPE |
|---|---|---|---:|---:|
| Bitcoin | Close-only | Conv1D + GRU | 0.0289 | 3.48% |
| Bitcoin | Multivariate | Conv1D + GRU | 0.0236 | 3.43% |
| Litecoin | Close-only | GRU + Dense | 0.0239 | 4.00% |
| Litecoin | Multivariate | GRU + Dense | 0.0243 | 4.21% |

Adding market features lowered both errors for the leading Bitcoin model. For Litecoin, the leading model scored slightly better with closing-price history alone.

## Repository files

- [Forecasting notebook](dl_project%20%282%29.ipynb) — preprocessing, model training, saved metrics, and prediction plots.
- [Project report](Crypto_Forecasting_Report.docx) — methodology, complete results from both saved runs, and selected plots.
- [Original code notes](project%20code.docx) — earlier implementation and the expanded model variants.

## Running the notebook

1. Open the notebook in Google Colab.
2. Upload `coin_Bitcoin.csv` and `coin_Litecoin.csv` to `/content/`. The datasets are required to rerun training. Each CSV needs the columns `Date`, `Open`, `High`, `Low`, `Close`, `Volume`, and `Marketcap`.
3. Run the cells in order. The notebook uses TensorFlow/Keras, pandas, NumPy, scikit-learn, and Matplotlib.

The saved outputs can be inspected directly in the notebook.

## Evaluation limitations

These results are exploratory. The notebook fitted its Min-Max scalers before the train/validation split, allowing validation-period observations to influence preprocessing. RMSE and MAPE were calculated on scaled prices. A follow-up evaluation would fit scalers on training data only, reserve a separate test period, and compare the models with a baseline that predicts the next close will equal the latest close.
