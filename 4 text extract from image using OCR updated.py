import pandas as pd
import requests
from io import BytesIO
from PIL import Image, ImageFilter, ImageOps, UnidentifiedImageError
import pytesseract
import logging
from tqdm import tqdm  # For progress bar
import numpy as np
import cv2  # OpenCV for advanced image processing

# Specify the path to your Tesseract executable (Update the path if needed)
pytesseract.pytesseract.tesseract_cmd = r'C:\\Program Files\\Tesseract-OCR\\tesseract.exe'

# Configure logging to log errors to a file
logging.basicConfig(filename='image_text_extraction_errors.log',
                    level=logging.ERROR,
                    format='%(asctime)s %(levelname)s: %(message)s')

def preprocess_image(img, preprocess_options):
    # Convert PIL image to OpenCV format (numpy array)
    img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    # Convert to grayscale if specified
    if preprocess_options.get('grayscale', True):
        img_cv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)

    # Resize the image if specified
    if preprocess_options.get('resize', True):
        scale_factor = preprocess_options.get('scale_factor', 2)
        img_cv = cv2.resize(img_cv, None, fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_CUBIC)

    # Apply noise reduction if specified
    if preprocess_options.get('denoise', True):
        img_cv = cv2.fastNlMeansDenoising(img_cv, h=preprocess_options.get('denoise_strength', 30))

    # Apply sharpening if specified
    if preprocess_options.get('sharpen', True):
        kernel = np.array([[0, -1, 0],
                           [-1, 5,-1],
                           [0, -1, 0]])
        img_cv = cv2.filter2D(img_cv, -1, kernel)

    # Apply adaptive thresholding if specified
    if preprocess_options.get('adaptive_threshold', True):
        img_cv = cv2.adaptiveThreshold(img_cv, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY, 31, 2)

    # Apply morphological operations if specified
    if preprocess_options.get('morphological', True):
        kernel = np.ones((1, 1), np.uint8)
        img_cv = cv2.erode(img_cv, kernel, iterations=1)
        img_cv = cv2.dilate(img_cv, kernel, iterations=1)

    # Deskew the image if specified
    if preprocess_options.get('deskew', True):
        img_cv = deskew_image(img_cv)

    # Convert back to PIL image
    img_pil = Image.fromarray(img_cv)

    return img_pil

def deskew_image(image):
    coords = np.column_stack(np.where(image > 0))
    angle = 0
    if len(coords) > 0:
        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, M, (w, h),
                             flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return rotated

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
        'scale_factor': 2,           # Adjust the scale factor as needed
        'denoise': True,
        'denoise_strength': 30,      # Adjust the denoising strength as needed
        'sharpen': True,
        'adaptive_threshold': True,
        'morphological': True,
        'deskew': True
    }

    # Tesseract configuration
    tesseract_config = r'--oem 1 --psm 3 -l eng'  # Adjusted Tesseract configurations

    # Use tqdm for progress bar
    for index, row in tqdm(df.iterrows(), total=len(df), desc="Processing images"):
        url = row['image_url']
        # Extract text from the image URL
        text = extract_text_from_image_url(url, timeout, preprocess_options, tesseract_config)
        # Prepare the result dict, including additional columns
        result = {col: row[col] for col in input_columns}
        result['text_ads'] = text
        results.append(result)

    # Save the results to a new CSV file
    output_df = pd.DataFrame(results)
    output_df.to_csv(output_csv, index=False)
    print(f"Extraction complete. Results saved to {output_csv}.")

if __name__ == "__main__":
    input_csv_file = 'image_url_ads.csv'  # Replace with your input CSV file
    output_csv_file = 'extracted_texts2.csv'  # The output CSV file

    # Configurable timeout setting
    timeout_seconds = 30  # Adjust the timeout value as needed

    # Ensure OpenCV is installed
    try:
        import cv2
    except ImportError:
        print("OpenCV is not installed. Please install it using 'pip install opencv-python")
        exit(1)

    process_images_from_csv(input_csv_file, output_csv_file, timeout=timeout_seconds)
