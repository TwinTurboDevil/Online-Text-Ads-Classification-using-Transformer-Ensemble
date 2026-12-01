import pandas as pd
import numpy as np
import random
import re
import nltk

# Verify NLTK version
print("NLTK version:", nltk.__version__)

# Download necessary resources (if not already downloaded)
nltk.download('wordnet')
nltk.download('omw-1.4')
nltk.download('averaged_perceptron_tagger')
nltk.download('punkt')
nltk.download('stopwords')

# STEP 1: Load and Analyze the Existing Cleaned Dataset

ads_df = pd.read_csv('cleaned_labeled_ads.csv')
ads_df['ads'] = ads_df['ads'].astype(str).str.strip('"')

# Show initial category counts
category_counts = ads_df['label'].value_counts()
print("Initial category counts in 'cleaned_labeled_ads.csv':")
print(category_counts)

# STEP 2: Undersample the 'obfuscated' Ads to 14875 Samples

obfuscated_ads = ads_df[ads_df['label'] == 'obfuscated'].copy()
initial_obfuscated_count = len(obfuscated_ads)
print(f"\nInitial count of 'obfuscated' ads: {initial_obfuscated_count}")

# Undersample to 14875 ads if more than 14875
if initial_obfuscated_count > 14875:
    obfuscated_ads = obfuscated_ads.sample(n=14875, random_state=42).reset_index(drop=True)
    print("Successfully undersampled 'obfuscated' ads to 14875.")
else:
    print(f"Only {initial_obfuscated_count} 'obfuscated' ads available, no undersampling needed.")

# STEP 3: Define Functions for Text Augmentation (EDA)

from nltk.tokenize import word_tokenize
from nltk.corpus import wordnet

def get_synonyms(word):
    synonyms = []
    for syn in wordnet.synsets(word):
        for lemma in syn.lemmas():
            synonym = lemma.name()
            # Filter out phrases with underscores
            if synonym != word and '_' not in synonym:
                synonyms.append(synonym)
    return list(set(synonyms))

def synonym_replacement(words, n):
    new_words = words.copy()
    random_word_list = list(set([word for word in words if wordnet.synsets(word)]))
    random.shuffle(random_word_list)
    num_replaced = 0
    for random_word in random_word_list:
        synonyms = get_synonyms(random_word)
        if synonyms:
            synonym = random.choice(synonyms)
            new_words = [synonym if word == random_word else word for word in new_words]
            num_replaced += 1
        if num_replaced >= n:
            break
    return new_words

def add_word(new_words):
    synonyms = []
    counter = 0
    while len(synonyms) < 1 and counter < 10:
        random_word = random.choice(new_words)
        synonyms = get_synonyms(random_word)
        counter += 1
    if synonyms:
        random_synonym = random.choice(synonyms)
        random_idx = random.randint(0, len(new_words)-1)
        new_words.insert(random_idx, random_synonym)

def random_insertion(words, n):
    new_words = words.copy()
    for _ in range(n):
        add_word(new_words)
    return new_words

def swap_word(new_words):
    idx1 = random.randint(0, len(new_words)-1)
    idx2 = idx1
    counter = 0
    while idx2 == idx1 and counter < 3:
        idx2 = random.randint(0, len(new_words)-1)
        counter += 1
    new_words[idx1], new_words[idx2] = new_words[idx2], new_words[idx1]
    return new_words

def random_swap(words, n):
    new_words = words.copy()
    for _ in range(n):
        new_words = swap_word(new_words)
    return new_words

def random_deletion(words, p):
    if len(words) == 1:
        return words
    new_words = []
    for word in words:
        r = random.uniform(0, 1)
        if r > p:
            new_words.append(word)
    if len(new_words) == 0:
        return [random.choice(words)]
    return new_words

def eda(sentence, num_aug=5):
    """
    Perform EDA (Easy Data Augmentation) on the given sentence.
    Each method is applied `num_aug` times to the sentence.
    """
    sentence = sentence.lower()
    words = word_tokenize(sentence)
    num_words = len(words)
    
    augmented_sentences = []
    # You can adjust the percentage for SR, RI, RS
    n_sr = max(1, int(0.1 * num_words))  # Synonym Replacement
    n_ri = max(1, int(0.1 * num_words))  # Random Insertion
    n_rs = max(1, int(0.1 * num_words))  # Random Swap
    
    # Synonym Replacement
    for _ in range(num_aug):
        a_words = synonym_replacement(words, n_sr)
        augmented_sentences.append(' '.join(a_words))
    
    # Random Insertion
    for _ in range(num_aug):
        a_words = random_insertion(words, n_ri)
        augmented_sentences.append(' '.join(a_words))
    
    # Random Swap
    for _ in range(num_aug):
        a_words = random_swap(words, n_rs)
        augmented_sentences.append(' '.join(a_words))
    
    # Random Deletion
    for _ in range(num_aug):
        a_words = random_deletion(words, p=0.1)
        augmented_sentences.append(' '.join(a_words))
    
    return augmented_sentences

# -----------------------------------------------------------------------------
# STEP 4: Oversample Minority Classes Using EDA
# -----------------------------------------------------------------------------
target_count = 14875
synthetic_data_frames = []

for category in ['legitimate', 'bypassed', 'mal-advertising']:
    current_count = ads_df[ads_df['label'] == category].shape[0]
    samples_needed = target_count - current_count
    print(f"\nCategory '{category}' needs {samples_needed} synthetic samples to reach {target_count}.")

    if samples_needed > 0:
        category_ads = ads_df[ads_df['label'] == category]['ads'].tolist()
        augmented_ads = []
        aug_per_sample = max(1, samples_needed // len(category_ads) + 1)
        print(f"Each ad will be augmented {aug_per_sample} times.")
        
        for ad in category_ads:
            augmented_sentences = eda(ad, num_aug=aug_per_sample)
            augmented_ads.extend(augmented_sentences)
            if len(augmented_ads) >= samples_needed:
                break
        
        if len(augmented_ads) > samples_needed:
            augmented_ads = random.sample(augmented_ads, samples_needed)
        
        synthetic_df = pd.DataFrame({
            'ads': augmented_ads,
            'label': category
        })
        synthetic_data_frames.append(synthetic_df)
        print(f"Generated {len(synthetic_df)} synthetic ads for '{category}'.")

# -----------------------------------------------------------------------------
# STEP 5: Combine the Dataset (Undersampled 'obfuscated', Non-obfuscated, and Synthetic Ads) and Save to CSV
# -----------------------------------------------------------------------------
# Combine synthetic minority ads
synthetic_ads_df = pd.concat(synthetic_data_frames, ignore_index=True)

# Combine everything:
# 1) undersampled 'obfuscated' ads
# 2) the rest of the ads (non-obfuscated) in ads_df
# 3) newly generated synthetic ads
balanced_ads_df = pd.concat([
    obfuscated_ads[['ads', 'label']],
    ads_df[ads_df['label'] != 'obfuscated'][['ads', 'label']],
    synthetic_ads_df
], ignore_index=True)

# Shuffle the combined DataFrame
balanced_ads_df = balanced_ads_df.sample(frac=1, random_state=42).reset_index(drop=True)

# Show final category counts
balanced_category_counts = balanced_ads_df['label'].value_counts()
print("\nFinal (balanced) category counts:")
print(balanced_category_counts)

# Save the balanced dataset
balanced_ads_df.to_csv('balanced_labeled_ads_new.csv', index=False)
print("\nBalanced dataset saved to 'balanced_labeled_ads_new.csv'.")
