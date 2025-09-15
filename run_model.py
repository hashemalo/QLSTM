#!/usr/bin/env python3
"""
Unified interface for running QLSTM stock price prediction.

This script dynamically generates stock data and runs the quantum LSTM model.
"""

import os
import sys
from main import main

def run_stock_prediction():
    """
    Interactive function to run stock prediction with user input.
    """
    print("🚀 QLSTM Stock Price Prediction")
    print("=" * 40)
    
    # Get user input
    try:
        ticker = input("Enter stock ticker (e.g., GOOG, AAPL, TSLA): ").strip().upper()
        if not ticker:
            ticker = "GOOG"
            print(f"Using default ticker: {ticker}")
        
        start_year = input("Enter start year (e.g., 2023): ").strip()
        if not start_year:
            start_year = 2023
            print(f"Using default start year: {start_year}")
        else:
            start_year = int(start_year)
        
        end_year = input("Enter end year (e.g., 2024): ").strip()
        if not end_year:
            end_year = 2024
            print(f"Using default end year: {end_year}")
        else:
            end_year = int(end_year)
        
        # Validate input
        if start_year >= end_year:
            print("❌ Error: Start year must be before end year")
            return
        
        if end_year > 2025:
            print("❌ Error: End year cannot be in the future beyond 2025")
            return
        
        print(f"\n📊 Running analysis for {ticker} from {start_year} to {end_year}")
        print("This may take several minutes...")
        
        # Run the model
        main(ticker, start_year, end_year)
        
        print(f"\n✅ Analysis completed!")
        print(f"📁 Results saved in: results/{ticker}_{start_year}_{end_year}/")
        
    except KeyboardInterrupt:
        print("\n\n⏹️  Analysis interrupted by user.")
        sys.exit(0)
    except ValueError as e:
        print(f"❌ Error: Invalid input - {e}")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)

def main_cli():
    """
    Command line interface for the stock prediction.
    """
    if len(sys.argv) == 1:
        # Interactive mode
        run_stock_prediction()
    elif len(sys.argv) == 4:
        # Command line mode
        ticker = sys.argv[1].upper()
        start_year = int(sys.argv[2])
        end_year = int(sys.argv[3])
        
        print(f"🚀 Running QLSTM analysis for {ticker} ({start_year}-{end_year})")
        main(ticker, start_year, end_year)
        print(f"✅ Analysis completed! Results in: results/{ticker}_{start_year}_{end_year}/")
    else:
        print("Usage:")
        print("  Interactive mode: python run_model.py")
        print("  Command line mode: python run_model.py <TICKER> <START_YEAR> <END_YEAR>")
        print("\nExamples:")
        print("  python run_model.py")
        print("  python run_model.py AAPL 2022 2023")
        print("  python run_model.py TSLA 2021 2022")
        sys.exit(1)

if __name__ == "__main__":
    main_cli()
