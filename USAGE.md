# Dynamic QLSTM Stock Price Prediction

This project now supports dynamic stock data generation and analysis. You can input any stock ticker and date range, and the system will automatically download the data and run the quantum LSTM model.

## Quick Start

### Option 1: Interactive Mode (Recommended)
```bash
python run_model.py
```
This will prompt you to enter:
- Stock ticker (e.g., GOOG, AAPL, TSLA)
- Start year (e.g., 2022)
- End year (e.g., 2023)

### Option 2: Command Line Mode
```bash
python run_model.py <TICKER> <START_YEAR> <END_YEAR>
```

Examples:
```bash
python run_model.py AAPL 2022 2023
python run_model.py TSLA 2021 2022
python run_model.py MSFT 2020 2021
```

### Option 3: Direct Python Script
```bash
python main.py <TICKER> <START_YEAR> <END_YEAR>
```

## What Happens

1. **Data Download**: The system automatically downloads stock data from Yahoo Finance
2. **Data Storage**: Data is saved to `./stocks/{TICKER}_{START_YEAR}_{END_YEAR}.csv`
3. **Model Training**: The QLSTM model trains on different qubit configurations (14-20 qubits)
4. **Results**: All results are saved to `results/{TICKER}_{START_YEAR}_{END_YEAR}/`

## File Structure After Running

```
SPP-QLSTM/
├── stocks/
│   └── AAPL_2022_2023.csv          # Downloaded stock data
├── results/
│   └── AAPL_2022_2023/             # Results for this analysis
│       ├── quantum_loss_qubits_14.csv
│       ├── model_qubits_14.pt
│       ├── result_qubits_14.txt
│       └── ... (for each qubit count)
```

## Notebooks

The Jupyter notebooks have also been updated:

### gen_stock.ipynb
- Now includes parameterizable functions
- Change `TICKER`, `START_YEAR`, `END_YEAR` variables at the top
- Run to generate CSV data for any stock

### stock_price_prediction_q.ipynb & stock_price_prediction_c.ipynb
- Updated to use dynamic data loading
- Change the parameters at the top of the first cell
- Automatically downloads data if not present

## Examples

### Analyze Apple Stock (2022-2023)
```bash
python run_model.py AAPL 2022 2023
```

### Analyze Tesla Stock (2021-2022)
```bash
python run_model.py TSLA 2021 2022
```

### Compare Different Stocks
Run multiple analyses:
```bash
python run_model.py GOOG 2023 2024
python run_model.py AAPL 2023 2024  
python run_model.py TSLA 2023 2024
```

Results will be organized in separate folders for easy comparison.

## Notes

- The system automatically creates the `stocks/` and `results/` directories
- If data already exists, it will be reused (no re-download)
- Each analysis creates a timestamped results folder
- The model trains on multiple qubit configurations for comparison
- Training can take several minutes depending on data size and hardware
