import pandas as pd
import os

def select_and_save_urls(input_csv, good_output_csv, bad_output_csv, good_count=4000, bad_count=4000):
    """
    Selects a specified number of 'Good' and 'Bad' URLs from the input CSV,
    extracts only the 'URL' column, and saves them to separate output CSV files.

    :param input_csv: Path to the input CSV file containing at least 'URL' and 'label' columns.
    :param good_output_csv: Path to the output CSV file for 'Good' URLs.
    :param bad_output_csv: Path to the output CSV file for 'Bad' URLs.
    :param good_count: Number of 'Good' URLs to select.
    :param bad_count: Number of 'Bad' URLs to select.
    """
    try:
        # Read only 'URL' and 'label' columns (case-insensitive)
        df = pd.read_csv(input_csv, usecols=lambda column: column.lower() in ['url', 'label'])
        print(f"Successfully read '{input_csv}'.")
    except FileNotFoundError:
        print(f"Error: The file '{input_csv}' does not exist.")
        return
    except pd.errors.EmptyDataError:
        print(f"Error: The file '{input_csv}' is empty.")
        return
    except pd.errors.ParserError:
        print(f"Error: The file '{input_csv}' does not appear to be in CSV format.")
        return
    except ValueError as ve:
        print(f"Error: {ve}")
        return

    # Standardize column names to lowercase
    df.columns = [col.lower() for col in df.columns]

    # Verify that 'url' and 'label' columns are present
    if not {'url', 'label'}.issubset(df.columns):
        print("Error: The CSV file must contain 'URL' and 'label' columns.")
        print(f"Found columns: {df.columns.tolist()}")
        return

    # Drop rows with missing 'url' or 'label'
    initial_row_count = len(df)
    df = df.dropna(subset=['url', 'label'])
    dropped_rows = initial_row_count - len(df)
    if dropped_rows > 0:
        print(f"Warning: Dropped {dropped_rows} rows due to missing 'URL' or 'label'.")

    # Ensure 'label' is of integer type
    df['label'] = df['label'].astype(int)

    # Select 'Good' URLs (label == 1)
    good_urls = df[df['label'] == 1].head(good_count)
    actual_good = len(good_urls)

    if actual_good < good_count:
        print(f"Warning: Only found {actual_good} 'Good' URLs. Expected {good_count}.")

    # Select 'Bad' URLs (label == 0)
    bad_urls = df[df['label'] == 0].head(bad_count)
    actual_bad = len(bad_urls)

    if actual_bad < bad_count:
        print(f"Warning: Only found {actual_bad} 'Bad' URLs. Expected {bad_count}.")

    # Extract only the 'url' column
    good_urls = good_urls[['url']].reset_index(drop=True)
    bad_urls = bad_urls[['url']].reset_index(drop=True)

    # Save 'Good' URLs to the specified output CSV
    try:
        good_urls.to_csv(good_output_csv, index=False)
        print(f"Successfully saved {actual_good} 'Good' URLs to '{good_output_csv}'.")
    except Exception as e:
        print(f"Error: Could not save the file '{good_output_csv}'. {e}")

    # Save 'Bad' URLs to the specified output CSV
    try:
        bad_urls.to_csv(bad_output_csv, index=False)
        print(f"Successfully saved {actual_bad} 'Bad' URLs to '{bad_output_csv}'.")
    except Exception as e:
        print(f"Error: Could not save the file '{bad_output_csv}'. {e}")

def main():
    """
    Main function to execute the URL selection and saving process.
    """
    # Define input and output file paths
    input_csv = 'PhiUSIIL_Phishing_URL_Dataset.csv'      # Input CSV file with 56 columns
    good_output_csv = 'good_urls.csv'         # Output CSV for 'Good' URLs
    bad_output_csv = 'bad_urls.csv'           # Output CSV for 'Bad' URLs

    # Check if input file exists
    if not os.path.isfile(input_csv):
        print(f"Error: The input file '{input_csv}' does not exist.")
        return

    # Call the selection and saving function
    select_and_save_urls(
        input_csv=input_csv,
        good_output_csv=good_output_csv,
        bad_output_csv=bad_output_csv,
        good_count=4000,
        bad_count=4000
    )

if __name__ == "__main__":
    main()
