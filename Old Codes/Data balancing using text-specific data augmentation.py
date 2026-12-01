import pandas as pd
import numpy as np
import nltk
import nlpaug.augmenter.word as naw

# Download necessary NLTK resources
nltk.download('averaged_perceptron_tagger')
nltk.download('wordnet')
nltk.download('omw-1.4')

# Load the data
df = pd.read_csv('cleaned_ads_data.csv') 

# Check the initial class distribution
print("Initial class distribution:")
print(df['label'].value_counts())

# Separate data by ad type
malvertising_ads = df[df['label'] == 'malvertising']
legitimate_ads = df[df['label'] == 'legitimate']
obfuscated_ads = df[df['label'] == 'obfuscated']
bypassed_ads = df[df['label'] == 'bypassed']

# Count initial number of ads
total_ads_initial = len(df)
malvertising_count_initial = len(malvertising_ads)
legitimate_count_initial = len(legitimate_ads)
obfuscated_count_initial = len(obfuscated_ads)
bypassed_count_initial = len(bypassed_ads)

print("\nInitial counts:")
print(f"Total ads: {total_ads_initial}")
print(f"Malvertising ads: {malvertising_count_initial}")
print(f"Bypassed ads: {bypassed_count_initial}")
print(f"Obfuscated ads: {obfuscated_count_initial}")
print(f"Legitimate ads: {legitimate_count_initial}")

# Initialize the synonym augmenter
synonym_aug = naw.SynonymAug(aug_src='wordnet')

# Function to augment text data
def augment_text(text, augmenter, n):
    augmented_texts = []
    for _ in range(n):
        augmented_text = augmenter.augment(text)
        augmented_texts.append(augmented_text)
    return augmented_texts

# Decide target sample size for balancing
largest_class_size = max(
    len(malvertising_ads), len(bypassed_ads), len(obfuscated_ads), len(legitimate_ads)
)
target_size = largest_class_size

# Calculate how many new samples we need for each minority class
malvertising_needed = target_size - len(malvertising_ads)
bypassed_needed = target_size - len(bypassed_ads)
obfuscated_needed = target_size - len(obfuscated_ads)
legitimate_needed = target_size - len(legitimate_ads)

# Augment malvertising ads if needed (not needed in this case)
augmented_malvertising_df = pd.DataFrame(columns=['url', 'ad', 'cleaned_ad', 'label'])

# Augment bypassed ads if needed
augmented_bypassed_texts = []
if bypassed_needed > 0 and len(bypassed_ads) > 0:
    for index, row in bypassed_ads.iterrows():
        text = row['cleaned_ad']
        augmentations_needed = int(np.ceil(bypassed_needed / len(bypassed_ads)))
        augmented_texts = augment_text(text, synonym_aug, augmentations_needed)
        augmented_bypassed_texts.extend(augmented_texts)
    # Create DataFrame for augmented bypassed ads
    augmented_bypassed_df = pd.DataFrame({
        'url': np.nan,
        'ad': np.nan,
        'cleaned_ad': augmented_bypassed_texts[:bypassed_needed],
        'label': 'bypassed'
    })
else:
    augmented_bypassed_df = pd.DataFrame(columns=['url', 'ad', 'cleaned_ad', 'label'])

# Augment obfuscated ads if needed
augmented_obfuscated_texts = []
if obfuscated_needed > 0 and len(obfuscated_ads) > 0:
    for index, row in obfuscated_ads.iterrows():
        text = row['cleaned_ad']
        augmentations_needed = int(np.ceil(obfuscated_needed / len(obfuscated_ads)))
        augmented_texts = augment_text(text, synonym_aug, augmentations_needed)
        augmented_obfuscated_texts.extend(augmented_texts)
    # Create DataFrame for augmented obfuscated ads
    augmented_obfuscated_df = pd.DataFrame({
        'url': np.nan,
        'ad': np.nan,
        'cleaned_ad': augmented_obfuscated_texts[:obfuscated_needed],
        'label': 'obfuscated'
    })
else:
    augmented_obfuscated_df = pd.DataFrame(columns=['url', 'ad', 'cleaned_ad', 'label'])

# Augment legitimate ads if needed
augmented_legitimate_texts = []
if legitimate_needed > 0 and len(legitimate_ads) > 0:
    for index, row in legitimate_ads.iterrows():
        text = row['cleaned_ad']
        augmentations_needed = int(np.ceil(legitimate_needed / len(legitimate_ads)))
        augmented_texts = augment_text(text, synonym_aug, augmentations_needed)
        augmented_legitimate_texts.extend(augmented_texts)
    # Create DataFrame for augmented legitimate ads
    augmented_legitimate_df = pd.DataFrame({
        'url': np.nan,
        'ad': np.nan,
        'cleaned_ad': augmented_legitimate_texts[:legitimate_needed],
        'label': 'legitimate'
    })
else:
    augmented_legitimate_df = pd.DataFrame(columns=['url', 'ad', 'cleaned_ad', 'label'])

# Combine the original and augmented data
balanced_df = pd.concat([
    malvertising_ads,
    bypassed_ads,
    obfuscated_ads,
    legitimate_ads,
    augmented_bypassed_df,
    augmented_obfuscated_df,
    augmented_legitimate_df
], ignore_index=True)

# Shuffle the dataset
balanced_df = balanced_df.sample(frac=1, random_state=42).reset_index(drop=True)

# Count final number of ads
total_ads_final = len(balanced_df)
malvertising_count_final = len(balanced_df[balanced_df['label'] == 'malvertising'])
bypassed_count_final = len(balanced_df[balanced_df['label'] == 'bypassed'])
obfuscated_count_final = len(balanced_df[balanced_df['label'] == 'obfuscated'])
legitimate_count_final = len(balanced_df[balanced_df['label'] == 'legitimate'])

print("\nFinal counts after balancing:")
print(f"Total ads: {total_ads_final}")
print(f"Malvertising ads: {malvertising_count_final}")
print(f"Bypassed ads: {bypassed_count_final}")
print(f"Obfuscated ads: {obfuscated_count_final}")
print(f"Legitimate ads: {legitimate_count_final}")

# Verify the new class distribution
print("\nBalanced class distribution:")
print(balanced_df['label'].value_counts())
