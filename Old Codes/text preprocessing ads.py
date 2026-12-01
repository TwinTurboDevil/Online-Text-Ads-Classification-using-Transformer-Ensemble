import pandas as pd
import re
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from langdetect import detect, DetectorFactory
from langdetect.lang_detect_exception import LangDetectException
import urllib.parse

# Set seed to ensure reproducibility
DetectorFactory.seed = 0

# Step 1: Load the collected ad data from the CSV file
csv_file = 'scraped_ads_new.csv'  # Path to the CSV file generated from web scraping
ads_df = pd.read_csv(csv_file, header=None, names=['url', 'ad'])

# Checking the structure of the CSV
print("Initial DataFrame Head:")
print(ads_df.head())  # Ensure it has 'url' and 'ad' columns

# Display initial count
initial_count = len(ads_df)
print(f"Total ads initially loaded: {initial_count}\n")

# Step 2: Remove ads with no content (i.e., empty 'ad' column)
ads_df = ads_df.dropna(subset=['ad'])
ads_df = ads_df[ads_df['ad'].str.strip() != ""]  # Remove empty ads if any

# Display count after removing empty ads
after_dropna_count = len(ads_df)
print(f"Total ads after removing empty entries: {after_dropna_count} (Removed {initial_count - after_dropna_count})\n")

# Step 3: Clean the dataset (remove irrelevant HTML tags, noise, and unnecessary content)
def clean_text(text):
    if not isinstance(text, str):
        return ''  # Return empty string if the text is not valid (NaN, float, etc.)

    # Remove any HTML tags
    clean_text = re.sub(r'<.*?>', '', text)
    # Decode HTML entities
    clean_text = re.sub(r'&[a-z]+;', '', clean_text)
    # URL decode if it's a URL
    clean_text = urllib.parse.unquote(clean_text)
    # Remove extra spaces, newlines, etc.
    clean_text = re.sub(r'\s+', ' ', clean_text).strip()
    # Convert to lowercase
    clean_text = clean_text.lower()
    return clean_text

# Apply text cleaning function
ads_df['cleaned_ad'] = ads_df['ad'].apply(clean_text)

# Display count after cleaning (no ads removed in this step)
print(f"Total ads after cleaning text: {len(ads_df)}\n")

# Step 3.1: Identify if the ad is a URL (e.g., image URL)
def is_url(text):
    url_pattern = re.compile(
        r'^(?:http|ftp)s?://'  # http:// or https://
        r'\S+$', re.IGNORECASE)
    return re.match(url_pattern, text) is not None

ads_df['is_url'] = ads_df['cleaned_ad'].apply(is_url)

# Step 3.2: Detect and keep only English ads for text ads; keep all URL ads
def is_english(text):
    try:
        lang = detect(text)
        return lang == 'en'
    except LangDetectException:
        # If the language cannot be detected, consider it as non-English
        return False

# Apply language detection only to text ads (non-URL ads)
ads_df['is_english'] = np.where(
    ads_df['is_url'],
    True,  # Assume URL ads are acceptable
    ads_df['cleaned_ad'].apply(is_english)
)

# Count number of English vs. non-English ads
english_ads_count = ads_df['is_english'].sum()
non_english_ads_count = len(ads_df) - english_ads_count
print(f"Language Detection Results:")
print(f"Ads kept (English text ads and all URL ads): {english_ads_count}")
print(f"Ads removed (non-English text ads): {non_english_ads_count}\n")

# Filter the DataFrame to keep only English text ads and all URL ads
ads_df = ads_df[ads_df['is_english'] == True]

# Display count after language filtering
after_language_filter_count = len(ads_df)
print(f"Total ads after language filtering: {after_language_filter_count}\n")

# Step 4: Label the ads into categories
def label_ads(ad_text):
    if not isinstance(ad_text, str):
        return 'other'  # Label as 'other' for invalid entries

    # Define keyword lists for categorization
    malicious_keywords = [
        "prize", "win", "click here", "buy now", "discount", "urgent", "free", "limited time",
        "act now", "offer expires", "congratulations", "you have been selected", "risk-free",
        "guaranteed", "no obligation", "instant access", "don't delete", "verify your account",
        "suspend", "problem with your", "log in", "update", "unusual activity", "security alert",
        "claim", "exclusive", "secret", "miracle", "lose weight", "weight loss", "lottery",
        "earn per week", "double your", "get paid", "trial", "amazing", "don't miss",
        "deal", "lowest price", "save big", "winner", "as seen on", "clearance", "income",
        "work from home", "financial freedom", "eliminate debt", "free access",
        "credit card required", "act immediately", "once in a lifetime", "instant",
        "bargain", "limited offer", "unbelievable", "shocking", "guaranteed results",
        "no experience needed", "risk free", "cancel anytime"
    ]
    legitimate_keywords = [
        "buy", "product", "service", "order now", "get started", "subscribe", "download",
        "learn more", "sign up", "register", "official", "authentic", "quality", "trusted",
        "best seller", "customer reviews", "testimonials", "contact us", "about us",
        "new", "sale", "shop", "catalog", "guarantee", "satisfaction", "support", "deal",
        "offer", "discover", "join", "membership", "newsletter", "free trial", "special",
        "appointment", "book now", "view more", "exclusive offer", "limited stock", "featured",
        "certified", "award-winning", "innovative", "solution", "experience", "portfolio",
        "partners", "team", "careers", "blog", "news", "events", "investors", "terms",
        "privacy", "faq", "help", "resources", "community", "forum", "feedback", "get in touch",
        "demo", "schedule", "upgrade", "update", "pricing", "features", "benefits", "how it works",
        "contact sales", "enterprise", "security", "compliance", "insights", "analytics",
        "reporting", "dashboard", "performance", "optimization", "integration", "developers"
    ]
    bypassed_keywords = [
        "redirect", "bypass", "cloaked", "hidden", "reveal", "loading...", "doubleclick",
        "adserver", "tracking", "analytics", "affiliate", "ad.click", "adserve", "impression",
        "iframe", "javascript", "onload", "document.write", "src=", "ad",
        "cookie", "pixel", "beacon", "tracker", "ad.doubleclick.net", "google-analytics",
        "utm_source", "utm_medium", "utm_campaign", "referrer", "session", "login",
        "logout", "token", "sessionid", "click", "action", "event", "ga.js", "gtag.js",
        "fbq", "retargeting", "conversion", "adwords", "adservices", "pubads", "adchoices",
        "optout", "webbug", "spyware", "malware", "phishing", "exploits", "adsystem",
        "admanager", "adsense", "adwords", "loadscript", "tracking code", "third-party",
        "cross-site", "cdn", "content delivery network", "script src", "json", "api",
        "ajax", "jsonp", "websocket", "dynamic content", "ad impression", "ad click",
        "impression pixel", "tracking pixel"
    ]

    # Obfuscated ad patterns
    obfuscated_patterns = [
        r'[^\w\s]{5,}',  # Excessive special characters
        r'(?:\w+\d+|\d+\w+){3,}',  # Mix of letters and numbers repeated
        r'(?:[A-Za-z]\s){5,}',  # Single letters separated by spaces
        r'(?:[A-Z]{5,})',  # Long sequences of uppercase letters
        r'(?:\d{5,})',  # Long sequences of digits
        r'[A-Za-z0-9]{15,}',  # Long alphanumeric strings without spaces (increased length)
        r'(?:\b\w{1}\b\s*){5,}',  # Single-character words repeated many times
        r'(?:\b\w{2}\b\s*){10,}',  # Two-character words repeated many times
        r'(?:.{0,2}\s*){30,}',  # Very short words or gibberish repeated many times
        r'[a-zA-Z]{4,}\d{4,}',  # Words followed by long digit sequences
        r'(?:\d+[a-zA-Z]+){3,}',  # Repeated digits and letters patterns
        # Additional obfuscated patterns
        r'[\w\d]{30,}',  # Very long word with letters and digits
        r'(.)\1{4,}',  # Repeated single character (e.g., "!!!!!" or "aaaaa")
        r'(?:[\u25A0-\u25FF]{3,})',  # Block characters or symbols repeated
        r'[\u0400-\u04FF]+',  # Cyrillic characters (possible obfuscation)
        r'[\u0600-\u06FF]+',  # Arabic characters (if not expected)
        r'[\u4E00-\u9FFF]+',  # CJK characters (Chinese, Japanese, Korean)
    ]

    ad_text_lower = ad_text.lower()

    # First, check for bypassed ad patterns
    for keyword in bypassed_keywords:
        if keyword in ad_text_lower:
            return 'bypassed'

    # Then, check for malicious (malvertising) patterns
    for keyword in malicious_keywords:
        if keyword in ad_text_lower:
            return 'malvertising'

    # Then, check for legitimate ad keywords
    for keyword in legitimate_keywords:
        if keyword in ad_text_lower:
            return 'legitimate'

    # Then, check for obfuscated patterns
    for pattern in obfuscated_patterns:
        if re.search(pattern, ad_text_lower, re.IGNORECASE):
            return 'obfuscated'

    return 'other'  # Catch-all for anything that doesn't fit

# Apply the labeling function to the 'cleaned_ad' column
ads_df['label'] = ads_df['cleaned_ad'].apply(label_ads)

# Display count after initial labeling
label_counts_initial = ads_df['label'].value_counts()
print("Initial Labeling Results:")
print(label_counts_initial, "\n")

# Step 5: Process obfuscated ads separately
# Attempt to deobfuscate or further analyze obfuscated ads
def deobfuscate_text(text):
    # Example: Remove excessive special characters
    text = re.sub(r'[^\w\s]', '', text)
    # Remove words with 1-3 characters
    text = re.sub(r'\b\w{1,3}\b', '', text)
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Extract obfuscated ads
obfuscated_ads = ads_df[ads_df['label'] == 'obfuscated'].copy()

# Check if there are any obfuscated ads to process
if not obfuscated_ads.empty:
    # Deobfuscate the 'cleaned_ad' text
    obfuscated_ads['deobfuscated_ad'] = obfuscated_ads['cleaned_ad'].apply(deobfuscate_text)

    # Re-label the deobfuscated ads
    obfuscated_ads['new_label'] = obfuscated_ads['deobfuscated_ad'].apply(label_ads)

    # Update the labels in the main DataFrame
    ads_df.loc[obfuscated_ads.index, 'label'] = obfuscated_ads['new_label']

    # Display count after re-labeling obfuscated ads
    label_counts_after_obfuscation = ads_df['label'].value_counts()
    print("Labeling After Processing Obfuscated Ads:")
    print(label_counts_after_obfuscation, "\n")
else:
    print("No obfuscated ads found to process.\n")

# Step 6: Remove ads labeled as 'other' (i.e., not falling into any category)
initial_total_after_labeling = len(ads_df)
ads_df = ads_df[ads_df['label'] != 'other']
final_total = len(ads_df)
removed_other = initial_total_after_labeling - final_total
print(f"Total ads after removing 'other' category: {final_total} (Removed {removed_other})\n")

# Step 7: Feature extraction (text content)
# For URL ads, we can extract meaningful components (e.g., domain, path)
def extract_url_features(url):
    parsed_url = urllib.parse.urlparse(url)
    domain = parsed_url.netloc
    path = parsed_url.path
    # Combine domain and path for feature extraction
    return domain + ' ' + path

# Apply feature extraction
ads_df['feature_text'] = np.where(
    ads_df['is_url'],
    ads_df['cleaned_ad'].apply(extract_url_features),
    ads_df['cleaned_ad']
)

# Convert the feature text into feature vectors using CountVectorizer
vectorizer = CountVectorizer(stop_words='english')
X = vectorizer.fit_transform(ads_df['feature_text'])

# Step 8: Extract labels for training
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(ads_df['label'])  # Encode labels as 0, 1, 2, etc.

# Step 9: Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Example output
print(f"Feature vector shape: {X.shape}")
print(f"Labels: {label_encoder.classes_}")
print(f"Sample of labels: {y[:10]}\n")

# Step 10: Save the cleaned dataset if needed
ads_df.to_csv('cleaned_ads_data.csv', index=False)

print("Data preprocessing complete. The cleaned data has been saved as 'cleaned_ads_data.csv'.\n")

# Step 11: Count the occurrences of each category
category_counts = ads_df['label'].value_counts()

# Print the count of ads in each category
print("Ads categorized by type:")
print(category_counts)

# Display total number of ads after cleaning and categorization
total_final_ads = len(ads_df)
print(f"\nTotal number of ads after cleaning and categorization: {total_final_ads}")
