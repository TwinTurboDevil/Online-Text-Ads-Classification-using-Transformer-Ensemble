# Step 1: Import Libraries
import pandas as pd
import numpy as np
import re
import nltk

# Verify NLTK version
print("NLTK version:", nltk.__version__)

# Download necessary NLTK resources
nltk.download('wordnet')
nltk.download('omw-1.4')
nltk.download('averaged_perceptron_tagger')
nltk.download('punkt')
nltk.download('stopwords')

# Step 2: Load and Analyze the Existing Dataset
# Replace 'labeled_ads.csv' with the correct path if it's located elsewhere
ads_df = pd.read_csv('labeled_ads.csv')

# Clean the 'ads' column by stripping quotation marks
ads_df['ads'] = ads_df['ads'].str.strip('"')

# Display original category counts
category_counts = ads_df['label'].value_counts()
print("\nOriginal category counts:")
print(category_counts)

# Step 3: Define Function to Identify Meaningful Ads
def is_meaningful(text):
    if not isinstance(text, str):
        return False
    text = text.strip()
    # Check word count
    word_count = len(text.split())
    if word_count < 2 or word_count > 128:
        return False
    # Check for URLs
    if re.search(r'http[s]?://|www\.', text):
        return False
    # Check alphanumeric ratio
    alphanumeric_ratio = len(re.findall(r'\w', text)) / (len(text) + 1e-5)
    if alphanumeric_ratio < 0.5:
        return False
    return True

# Step 4: Filter 'Obfuscated' Ads
# Extract 'obfuscated' ads
obfuscated_ads = ads_df[ads_df['label'] == 'obfuscated'].copy()
initial_obfuscated_count = len(obfuscated_ads)

# Apply the 'is_meaningful' function to filter ads
obfuscated_ads = obfuscated_ads[obfuscated_ads['ads'].apply(is_meaningful)]
filtered_obfuscated_count = len(obfuscated_ads)
removed_ads_count = initial_obfuscated_count - filtered_obfuscated_count

print(f"\nRemoved {removed_ads_count} meaningless 'obfuscated' ads.")
print(f"Remaining 'obfuscated' ads after cleaning: {filtered_obfuscated_count}")

# Step 5: Combine Cleaned 'Obfuscated' Ads with Other Ad Types
# Extract other ad types (excluding 'obfuscated')
other_ads = ads_df[ads_df['label'] != 'obfuscated'].copy()

# Combine the cleaned 'obfuscated' ads with the other ads
combined_ads_df = pd.concat([obfuscated_ads, other_ads], ignore_index=True)

# Reset index for cleanliness
combined_ads_df.reset_index(drop=True, inplace=True)

# Display counts after combining
final_category_counts = combined_ads_df['label'].value_counts()
print("\nFinal category counts after cleaning and combining:")
print(final_category_counts)

# Display total number of ads
total_ads = len(combined_ads_df)
print(f"\nTotal number of ads after cleaning: {total_ads}")

# Step 6: Save the Cleaned Dataset to a CSV File
output_csv_path = 'cleaned_labeled_ads.csv'  # You can change this path as needed

# Save the dataframe to CSV without the index
combined_ads_df.to_csv(output_csv_path, index=False)

print(f"\nCleaned dataset saved to '{output_csv_path}'.")

# Step 7: (Optional) Visualize the Distribution of Ad Types
import seaborn as sns
import matplotlib.pyplot as plt

# Function to plot label distribution
def plot_label_distribution(df, title):
    plt.figure(figsize=(10,6))
    sns.countplot(x='label', data=df, order=df['label'].value_counts().index)
    plt.title(title)
    plt.xlabel('Ad Type')
    plt.ylabel('Count')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

# Plot label distribution in the cleaned dataset
plot_label_distribution(combined_ads_df, 'Label Distribution in Cleaned Dataset')
