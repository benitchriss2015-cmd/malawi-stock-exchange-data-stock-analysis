import pandas as pd
from pathlib import Path
import pdfplumber
import logging
from typing import Optional, List
import sys
import re
from datetime import datetime

# --- Configuration ---
PROJECT_ROOT = Path(__file__).resolve().parents[2] 

# **TARGET DIRECTORY:** Folder for new general equity PDFs
DIR_ADDITIONAL_PDFS = PROJECT_ROOT / "data" / "additional_raw_pdfs"
# Output directories (unchanged)
DIR_REPORTS_CSV = PROJECT_ROOT / "data" / "csv_files" 
DIR_MASTER_CSV = PROJECT_ROOT / "data" / "master_csv" 
# **MASTER FILE:** Main master file for equity data
FILE_MASTER_CSV = DIR_MASTER_CSV / "master.csv"       

# --- Equity Market Schema (19 Columns) ---
TARGET_COLUMNS_EQUITY = [
    'counter_id', 'daily_range_high', 'daily_range_low', 'counter', 'buy_price', 
    'sell_price', 'previous_closing_price', 'today_closing_price', 'volume_traded', 
    'dividend_mk', 'dividend_yield_pct', 'earnings_yield_pct', 'pe_ratio', 
    'pbv_ratio', 'market_capitalization_mkmn', 'profit_after_tax_mkmn', 
    'num_shares_issue', 'trade_date', 'print_time'
]
NUM_EQUITY_COLS = len(TARGET_COLUMNS_EQUITY) - 2 

# --- Setup Logging ---
LOG_FILE = PROJECT_ROOT / "logs" / "general_equity_fix.log"
logging.basicConfig(level=logging.INFO, 
                    format='%(asctime)s - %(levelname)s - %(message)s',
                    handlers=[
                        logging.FileHandler(LOG_FILE, mode='w'),
                        logging.StreamHandler(sys.stdout)
                    ])
logger = logging.getLogger(__name__)

# --- Helper Function for Date Extraction (Updated) ---

def extract_date_and_time(pdf_path: Path) -> tuple[Optional[str], Optional[str]]:
    """
    Attempts to extract trade_date (in YYYY-MM-DD format) and print_time from the PDF text or filename.
    """
    pdf_name = pdf_path.name
    trade_date = None
    print_time = "14:00:00" # Default time

    # List of date formats to try (DD/MM/YYYY, DD-MM-YYYY, DD/MM/YY, DD-MM-YY)
    date_formats = ['%d/%m/%Y', '%d-%m-%Y', '%d/%m/%y', '%d-%m-%y']
    
    # 1. Try to get date from filename (e.g., Daily_Report_01-01-2024.pdf)
    date_match = re.search(r'(\d{1,2}[-/]\d{1,2}[-/]\d{2,4})', pdf_name)
    if date_match:
        raw_date = date_match.group(1)
        for fmt in date_formats:
            try:
                dt_obj = datetime.strptime(raw_date, fmt)
                trade_date = dt_obj.strftime('%Y-%m-%d')
                break
            except ValueError:
                continue

    # 2. Use pdfplumber to search for date/time in the text (most reliable)
    try:
        with pdfplumber.open(pdf_path) as pdf:
            text = pdf.pages[0].extract_text()
            
            # Pattern for Date (DD/MM/YYYY or DD-MM-YYYY)
            date_patterns_in_text = [
                r'(\d{1,2}[-/]\d{1,2}[-/]\d{4})',  # DD/MM/YYYY
                r'(\d{1,2}[-/]\d{1,2}[-/]\d{2})'   # DD/MM/YY
            ]
            
            # Attempt to find and parse the date in the text
            for pattern in date_patterns_in_text:
                date_match_in_text = re.search(pattern, text)
                if date_match_in_text:
                    raw_date = date_match_in_text.group(1)
                    for fmt in date_formats:
                        try:
                            dt_obj = datetime.strptime(raw_date, fmt)
                            trade_date = dt_obj.strftime('%Y-%m-%d')
                            break
                        except ValueError:
                            continue
                if trade_date:
                    break

            # Pattern for Print Time 
            time_match_in_text = re.search(r'(\d{2}:\d{2}:\d{2})\s*(?:[ap]m)?', text, re.IGNORECASE)
            if time_match_in_text:
                print_time = time_match_in_text.group(1)

    except Exception as e:
        logger.warning(f"Could not extract date/time from PDF text for {pdf_name}: {e}")

    if not trade_date:
        logger.error(f"Failed to find a definitive trade_date for {pdf_name}. Skipping file.")
        return None, None
        
    return trade_date, print_time

# ----------------------------------------------------------------------
# --- General Extraction Handler (For Stock Market Reports) ---
# ----------------------------------------------------------------------

def general_handler(pdf_path: Path) -> Optional[pd.DataFrame]:
    """
    Extracts the main table from an Equity Market PDF.
    """
    pdf_name = pdf_path.name
    logger.info(f"-> Running general extraction for: {pdf_name}")
    
    trade_date, print_time = extract_date_and_time(pdf_path)
    if not trade_date:
        return None

    try:
        with pdfplumber.open(pdf_path) as pdf:
            page = pdf.pages[0] 
            
            table_settings = {
                "vertical_strategy": "text", 
                "horizontal_strategy": "lines", 
                "snap_tolerance": 3,
                "edge_min_length": 5,
            }
            
            extracted_tables = page.extract_tables(table_settings)

            if not extracted_tables:
                logger.error(f"   -- Handler extracted no tables from {pdf_name}.")
                return None
            
            # Assume the largest table is the main data table
            raw_table = max(extracted_tables, key=len)
            
            if not raw_table or len(raw_table) < 2:
                 logger.error(f"   -- Extracted table is too small or empty.")
                 return None
                 
            # Convert raw list of lists directly to DataFrame
            df = pd.DataFrame(raw_table)
            
            # Apply cleaning and standardization
            df = clean_and_standardize_equity_dataframe(df, pdf_name, trade_date, print_time)
            
            return df
            
    except Exception as e:
        logger.error(f"   -- Critical failure during general extraction for {pdf_name}: {e}")
        return None

# ----------------------------------------------------------------------
# --- Schema Enforcement and Cleaning Function (EQUITY FIX)
# ----------------------------------------------------------------------

def clean_and_standardize_equity_dataframe(df: pd.DataFrame, pdf_file_name: str, trade_date: str, print_time: str) -> Optional[pd.DataFrame]:
    """
    Cleans, transforms, and strictly enforces the 19-column Equity Schema.
    """
    logger.info(f"  [CLEANING] Starting strict equity schema enforcement for {pdf_file_name}")

    if df.empty:
        return None

    # 1. Clean RAW DATA AND TRIM COLUMNS
    df = df[df.iloc[:, 0].astype(str).str.strip().str.len() > 0].copy()
    
    # Skip the header row(s). We use iloc[1:] to skip the first row of the raw table.
    df = df.iloc[1:] 
    
    # We expect 17 data columns 
    data_cols = TARGET_COLUMNS_EQUITY[:-2]
    
    # Ensure the dataframe has enough columns to assign all 17 names, padding if necessary
    if len(df.columns) < len(data_cols):
        for i in range(len(df.columns), len(data_cols)):
            df[f'Col_{i}'] = pd.NA
            
    # Truncate if there are extra columns
    df = df.iloc[:, :len(data_cols)]

    df.columns = data_cols # Force assign the 17 correct names
    df = df.reset_index(drop=True)
    
    # 2. Data Cleaning (Whitespace, commas, null markers)
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].astype(str).str.replace('\n', '', regex=False).str.strip().str.replace(',', '', regex=False).str.replace(' ', '', regex=False)
            df[col] = df[col].replace({'None': pd.NA, '-': pd.NA, '': pd.NA, 'N/A': pd.NA, 'nan': pd.NA, '0.00': '0'})

    # 3. Type Conversion 
    numeric_cols = [c for c in data_cols if c not in ['counter_id', 'counter']]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # 4. Add Date/Time and Finalize Schema
    df['trade_date'] = trade_date
    df['print_time'] = print_time
    
    # Final step: Select and reorder columns, drop rows with missing Tickers
    df = df[TARGET_COLUMNS_EQUITY]
    df = df.dropna(subset=['counter_id']) 
    
    logger.info(f"  [CLEANING] Success. Final DF shape: {df.shape}. Columns match target schema.")
    
    return df

# ----------------------------------------------------------------------
# --- Main Processing Loop (Filename Fix) ---
# ----------------------------------------------------------------------

def run_equity_processor() -> list[Path]:
    """
    Main function to execute the general extraction and create equity CSVs 
    with the mse-daily-YYYY-MM-DD.csv naming convention.
    """
    logger.info("=====================================================")
    logger.info("STARTING GENERAL EQUITY PDF PROCESSOR")
    logger.info(f"Reading PDFs from: {DIR_ADDITIONAL_PDFS}")
    logger.info("=====================================================")
    
    pdf_files = list(DIR_ADDITIONAL_PDFS.glob("*.pdf"))
    if not pdf_files:
        logger.warning(f"No PDF files found in {DIR_ADDITIONAL_PDFS}. Please verify.")
        return []
        
    successfully_created_paths = []
    
    for pdf_path in pdf_files:
        
        df = general_handler(pdf_path)
        
        if df is not None and not df.empty:
            
            # --- CRITICAL FILENAME FIX ---
            # Get the trade date from the processed DataFrame (it's already in YYYY-MM-DD format)
            file_date = df['trade_date'].iloc[0]
            # Construct the final standardized filename
            csv_name = f"mse-daily-{file_date}.csv"
            csv_path = DIR_REPORTS_CSV / csv_name
            # ---------------------------
            
            try:
                DIR_REPORTS_CSV.mkdir(parents=True, exist_ok=True)
                
                df.to_csv(csv_path, index=False)
                logger.info(f"-> Successfully created Equity CSV: {csv_name} with {len(df)} records.")
                successfully_created_paths.append(csv_path)
            except Exception as e:
                logger.error(f"-> Failed to save CSV for {pdf_path.name}: {e}")
        else:
            logger.error(f"-> Failed to extract data for {pdf_path.name}.")

    logger.info("=====================================================")
    logger.info("EQUITY PDF PROCESSING COMPLETE.")
    logger.info("=====================================================")
    
    return successfully_created_paths

# ----------------------------------------------------------------------
# --- Master CSV Merge Function (Unchanged) ---
# ----------------------------------------------------------------------

def merge_equity_csvs_to_master(fixed_csv_paths: List[Path]):
    """
    Appends the newly created equity CSVs to the main master.csv.
    """
    logger.info("-> Starting MAIN master.csv update (Equity Data)...")

    if FILE_MASTER_CSV.exists():
        try:
            df_master = pd.read_csv(FILE_MASTER_CSV)
            logger.info(f"   - Loaded existing master.csv with {len(df_master)} rows.")
            
        except Exception as e:
            logger.error(f"   -- Failed to load existing master.csv: {e}. Starting a new one.")
            df_master = pd.DataFrame(columns=TARGET_COLUMNS_EQUITY)
    else:
        df_master = pd.DataFrame(columns=TARGET_COLUMNS_EQUITY) 
        logger.warning("   -- master.csv not found. Starting a new one with the Equity Schema.")

    new_dataframes = []
    
    for csv_path in fixed_csv_paths:
        try:
            df_new = pd.read_csv(csv_path)
            new_dataframes.append(df_new)
        except Exception as e:
            logger.error(f"   -- Failed to load new Equity CSV {csv_path.name}: {e}")

    if not new_dataframes:
        logger.info("   - No new dataframes to merge. Master file is unchanged.")
        return

    df_combined = pd.concat([df_master] + new_dataframes, ignore_index=True)
    
    if 'trade_date' in df_combined.columns and 'counter_id' in df_combined.columns:
        initial_len = len(df_combined)
        df_combined.drop_duplicates(subset=['trade_date', 'counter_id'], keep='last', inplace=True)
        
        logger.info(f"   - Rows before merge: {initial_len}. Rows after de-duplication: {len(df_combined)}.")
    else:
        logger.error("   -- Cannot de-duplicate: 'trade_date' or 'counter_id' columns missing. Check cleaning logic.")


    try:
        DIR_MASTER_CSV.mkdir(parents=True, exist_ok=True)
        df_combined.to_csv(FILE_MASTER_CSV, index=False)
        logger.info(f"-> MAIN Master CSV successfully updated. New total rows: {len(df_combined)}.")
    except Exception as e:
        logger.error(f"-> Failed to save updated master CSV: {e}")
    

if __name__ == "__main__":
    DIR_REPORTS_CSV.mkdir(parents=True, exist_ok=True)
    DIR_MASTER_CSV.mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / "logs").mkdir(parents=True, exist_ok=True)
    
    newly_fixed_files = run_equity_processor()
    
    merge_equity_csvs_to_master(newly_fixed_files)
    
    logger.info("=====================================================")
    logger.info("All equity market fix and merge operations finished.")
    logger.info("=====================================================")