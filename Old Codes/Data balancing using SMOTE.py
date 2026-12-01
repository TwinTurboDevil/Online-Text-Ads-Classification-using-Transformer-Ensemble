import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import LabelEncoder

# Ensure you have downgraded NLTK to 3.6.7 as per previous instructions

# Load the data
df = pd.read_csv('cleaned_ads_data.csv') 

# Check the initial class distribution
print("Initial class distribution:")
print(df['label'].value_counts())

# Combine 'cleaned_ad' and 'label' into features and labels
X = df['cleaned_ad']
y = df['label']

# Encode labels into numerical values
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Vectorize the text data using TF-IDF
vectorizer = TfidfVectorizer(max_features=5000)  # Limit features to reduce dimensionality
X_vectorized = vectorizer.fit_transform(X)

# Apply SMOTE to the vectorized data
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_vectorized, y_encoded)

# Convert resampled data back to DataFrame
X_resampled_df = pd.DataFrame(X_resampled.toarray(), columns=vectorizer.get_feature_names_out())
y_resampled_df = pd.DataFrame(y_resampled, columns=['label'])

# Decode labels back to original class names
y_resampled_df['label'] = label_encoder.inverse_transform(y_resampled_df['label'])

# Combine resampled features and labels
balanced_df = pd.concat([X_resampled_df, y_resampled_df], axis=1)

# Verify the new class distribution
print("\nBalanced class distribution:")
print(y_resampled_df['label'].value_counts())
