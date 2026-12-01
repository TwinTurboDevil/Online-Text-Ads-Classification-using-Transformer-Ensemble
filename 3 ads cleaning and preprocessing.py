import pandas as pd
import re
import numpy as np
import urllib.parse
import nltk
nltk.download('words')
from nltk.corpus import words

# Set seed to ensure reproducibility
from langdetect import DetectorFactory
DetectorFactory.seed = 0

# Load the English words corpus
english_words_set = set(words.words())

# Step 1: Load the collected ad data from the CSV file
csv_file = 'scraped_ads_new_final.csv'  # Path to the CSV file generated from web scraping
ads_df = pd.read_csv(csv_file, header=None, names=['url', 'ad'])

# Checking the structure of the CSV
print("Initial DataFrame Head:")
print(ads_df.head())  # Ensure it has 'url' and 'ad' columns

# Display initial count
initial_count = len(ads_df)
print(f"Total ads initially loaded: {initial_count}\n")

# Remove ads with no content
ads_df = ads_df.dropna(subset=['ad'])
ads_df = ads_df[ads_df['ad'].str.strip() != ""]
after_dropna_count = len(ads_df)
empty_ads_removed = initial_count - after_dropna_count
print(f"Total ads after removing empty entries: {after_dropna_count} (Removed {empty_ads_removed} empty ads)\n")

# -----------------------------------------------------------------------------
#          STEP 2: SEPARATE IMAGE URLs FROM THE DATA BEFORE TEXT CLEANING
# -----------------------------------------------------------------------------
def is_image_url_raw(text):
    """
    Checks if the ad text (raw, uncleaned) ends with a known image extension.
    """
    if not isinstance(text, str):
        return False
    
    image_extensions = ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.svg', '.webp', '.tiff', '.ico']
    text_lower = text.strip().lower()
    for ext in image_extensions:
        if text_lower.endswith(ext):
            return True
    return False

# Separate into image URLs vs. text ads
image_urls_df = ads_df[ads_df['ad'].apply(is_image_url_raw)].copy()
text_ads_df = ads_df[~ads_df['ad'].apply(is_image_url_raw)].copy()

print(f"Found {len(image_urls_df)} image URLs.")
print(f"Found {len(text_ads_df)} text (non-image) ads.\n")

# -----------------------------------------------------------------------------
#   STEP 3: DEFINE A CLEANING FUNCTION FOR TEXT ADS & APPLY TEXT CLEANING
# -----------------------------------------------------------------------------
def clean_text(text):
    if not isinstance(text, str):
        return ''  # Return empty string if not valid

    # Remove any HTML tags
    text = re.sub(r'<.*?>', '', text)
    # Decode HTML entities
    text = re.sub(r'&[a-z]+;', '', text)
    # URL decode if it's a URL-encoded string
    text = urllib.parse.unquote(text)
    # Convert to lowercase
    text = text.lower()

    # Remove special characters & punctuation, keep only [a-z0-9\s]
    text = re.sub(r'[^a-z0-9\s]', '', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    # Remove repeated words
    tokens = text.split()
    unique_tokens = []
    for token in tokens:
        if token not in unique_tokens:
            unique_tokens.append(token)
    text = ' '.join(unique_tokens)

    return text

text_ads_df['cleaned_ad'] = text_ads_df['ad'].apply(clean_text)

# Remove duplicates (based on cleaned text)
text_ads_df.drop_duplicates(subset=['cleaned_ad'], inplace=True)

# -----------------------------------------------------------------------------
#   STEP 4: KEEP TEXT ADS WHERE AT LEAST 30% OF THE WORDS ARE ENGLISH
# -----------------------------------------------------------------------------
def is_least_30_percent_english(text, threshold=0.25):
    """
    Returns True if at least 'threshold'% of the tokenized words in 'text'
    are in the English words corpus.
    """
    if not isinstance(text, str):
        return False

    tokens = re.findall(r'\b\w+\b', text.lower())
    if not tokens:
        return False

    english_word_count = sum(1 for token in tokens if token in english_words_set)
    english_ratio = english_word_count / len(tokens)
    return english_ratio >= threshold

# Filter out text ads that don't meet the 30% English threshold
text_ads_df['is_english'] = text_ads_df['cleaned_ad'].apply(is_least_30_percent_english)
english_text_ads_df = text_ads_df[text_ads_df['is_english'] == True].copy()

# -----------------------------------------------------------------------------
#   STEP 5: OUTPUT BOTH IMAGE ADS & ENGLISH TEXT ADS TO SEPARATE FILES
# -----------------------------------------------------------------------------
# For the text ads CSV, we only include the cleaned text
final_text_ads_df = english_text_ads_df[['cleaned_ad']].rename(columns={'cleaned_ad': 'text_ad'})
final_text_ads_df.to_csv('english_text_ads.csv', index=False)

# For the image ads CSV, we can output the original "ad" content (which is the URL)
# If you want to rename its column to 'image_url', you can do so:
final_image_urls_df = image_urls_df[['ad']].rename(columns={'ad': 'image_url'})
final_image_urls_df.to_csv('image_url_ads.csv', index=False)

print("Final summary:")
print(f"- English text ads: {len(final_text_ads_df)}")
print(f"- Image URLs: {len(final_image_urls_df)}")

print("\nEnglish text ads saved to 'english_text_ads2.csv'.")
print("Image URL ads saved to 'image_url_ads2.csv'.")
