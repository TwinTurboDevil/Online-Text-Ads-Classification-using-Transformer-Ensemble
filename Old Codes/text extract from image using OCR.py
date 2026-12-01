import pandas as pd
import requests
from io import BytesIO
from PIL import Image, ImageFilter, ImageOps, UnidentifiedImageError
import pytesseract
import logging
from tqdm import tqdm  # For progress bar

# Specify the path to your Tesseract executable
pytesseract.pytesseract.tesseract_cmd = r'C:\\Program Files\\Tesseract-OCR\\tesseract.exe'

# Configure logging to log errors to a file
logging.basicConfig(filename='image_text_extraction_errors.log',
                    level=logging.ERROR,
                    format='%(asctime)s %(levelname)s: %(message)s')

def preprocess_image(img, preprocess_options):
    # Convert to grayscale if specified
    if preprocess_options.get('grayscale', True):
        img = img.convert('L')

    # Resize the image if specified
    if preprocess_options.get('resize', True):
        scale_factor = preprocess_options.get('scale_factor', 2)
        img = img.resize((img.width * scale_factor, img.height * scale_factor), Image.ANTIALIAS)

    # Apply noise reduction if specified
    if preprocess_options.get('denoise', True):
        img = img.filter(ImageFilter.MedianFilter())

    # Binarize the image if specified
    if preprocess_options.get('binarize', True):
        threshold = preprocess_options.get('threshold', 140)
        img = ImageOps.autocontrast(img)
        img = ImageOps.invert(img)
        img = img.point(lambda x: 0 if x < threshold else 255)

    # Normalize the image if specified
    if preprocess_options.get('normalize', True):
        img = ImageOps.equalize(img)

    return img

def extract_text_from_image_url(url, timeout, preprocess_options, tesseract_config):
    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()  # Check if the request was successful

        img = Image.open(BytesIO(response.content))
        img_format = img.format  # Store the original image format
        img = img.convert('RGB')  # Ensure image is in RGB format

        # Preprocess the image
        img = preprocess_image(img, preprocess_options)

        # Extract text using Tesseract with custom configuration
        text = pytesseract.image_to_string(img, config=tesseract_config)
        return text.strip()
    except requests.exceptions.RequestException as e:
        logging.error(f"Network error processing {url}: {e}")
        return ""
    except UnidentifiedImageError as e:
        logging.error(f"Cannot identify image from {url}: {e}")
        return ""
    except Exception as e:
        logging.error(f"Error processing {url}: {e}")
        return ""

def process_images_from_csv(input_csv, output_csv, timeout=30):
    # Read the CSV file containing image URLs
    df = pd.read_csv(input_csv)

    if 'image_url' not in df.columns:
        print("The input CSV file must contain a column named 'image_url'.")
        return

    # List of columns to include from the input CSV
    input_columns = df.columns.tolist()

    # Create a list to store the results
    results = []

    print(f"Processing {len(df)} images...")

    # Preprocessing options
    preprocess_options = {
        'grayscale': True,
        'resize': True,
        'scale_factor': 2,  # Adjust the scale factor as needed
        'denoise': True,
        'binarize': True,
        'threshold': 140,   # Adjust the threshold as needed
        'normalize': True
    }

    # Tesseract configuration
    tesseract_config = r'--oem 3 --psm 6 -l eng'  # For English text

    # Use tqdm for progress bar
    for index, row in tqdm(df.iterrows(), total=len(df), desc="Processing images"):
        url = row['image_url']
        # Extract text from the image URL
        text = extract_text_from_image_url(url, timeout, preprocess_options, tesseract_config)
        # Prepare the result dict, including additional columns
        result = {col: row[col] for col in input_columns}
        result['extracted_text'] = text
        results.append(result)

    # Save the results to a new CSV file
    output_df = pd.DataFrame(results)
    output_df.to_csv(output_csv, index=False)
    print(f"Extraction complete. Results saved to {output_csv}.")

if __name__ == "__main__":
    input_csv_file = 'image_url_ads.csv'  # Replace with your input CSV file
    output_csv_file = 'extracted_texts.csv'  # The output CSV file

    # Configurable timeout setting
    timeout_seconds = 30  # Adjust the timeout value as needed

    process_images_from_csv(input_csv_file, output_csv_file, timeout=timeout_seconds)
