# Install required libraries
# pip install pandas sklearn transformers datasets torch

# Step 1: Import Libraries
import pandas as pd
import torch
from transformers import Trainer, TrainingArguments
from datasets import Dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import numpy as np

# Step 2: Load and Preprocess Data
data = pd.read_csv('your_dataset.csv')  # Replace with your CSV file name
data.dropna(subset=['ads', 'label'], inplace=True)
data.reset_index(drop=True, inplace=True)

# Step 3: Encode Labels
label_encoder = LabelEncoder()
data['label_encoded'] = label_encoder.fit_transform(data['label'])
num_labels = len(label_encoder.classes_)
label_mapping = dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_)))
print("Label Mapping:", label_mapping)

# Step 4: Split Data
train_df, test_df = train_test_split(
    data,
    test_size=0.2,
    stratify=data['label_encoded'],
    random_state=42
)
train_df.reset_index(drop=True, inplace=True)
test_df.reset_index(drop=True, inplace=True)

# Step 5: Define compute_metrics function
def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='weighted')
    acc = accuracy_score(labels, preds)
    return {'accuracy': acc, 'f1': f1, 'precision': precision, 'recall': recall}

# Step 5.1: Fine-Tune BERT
from transformers import BertTokenizerFast, BertForSequenceClassification

bert_tokenizer = BertTokenizerFast.from_pretrained('bert-base-uncased')
bert_model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=num_labels)

def tokenize_data_bert(batch):
    return bert_tokenizer(batch['ads'], padding=True, truncation=True, max_length=128)

bert_train_dataset = Dataset.from_pandas(train_df[['ads', 'label_encoded']])
bert_test_dataset = Dataset.from_pandas(test_df[['ads', 'label_encoded']])

bert_train_dataset = bert_train_dataset.map(tokenize_data_bert, batched=True)
bert_test_dataset = bert_test_dataset.map(tokenize_data_bert, batched=True)

bert_train_dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'label_encoded'])
bert_test_dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'label_encoded'])

bert_train_dataset = bert_train_dataset.rename_column("label_encoded", "labels")
bert_test_dataset = bert_test_dataset.rename_column("label_encoded", "labels")

bert_training_args = TrainingArguments(
    output_dir='./bert_results',
    num_train_epochs=3,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=16,
    evaluation_strategy='epoch',
    save_strategy='epoch',
    logging_dir='./bert_logs',
    logging_steps=50,
    load_best_model_at_end=True,
    metric_for_best_model='f1',
    greater_is_better=True,
)

bert_trainer = Trainer(
    model=bert_model,
    args=bert_training_args,
    train_dataset=bert_train_dataset,
    eval_dataset=bert_test_dataset,
    compute_metrics=compute_metrics,
)

bert_trainer.train()

bert_trainer.save_model('./bert_fine_tuned')
bert_tokenizer.save_pretrained('./bert_fine_tuned')

# Step 5.2: Fine-Tune RoBERTa
from transformers import RobertaTokenizerFast, RobertaForSequenceClassification

roberta_tokenizer = RobertaTokenizerFast.from_pretrained('roberta-base')
roberta_model = RobertaForSequenceClassification.from_pretrained('roberta-base', num_labels=num_labels)

def tokenize_data_roberta(batch):
    return roberta_tokenizer(batch['text_ads'], padding=True, truncation=True, max_length=128)

roberta_train_dataset = Dataset.from_pandas(train_df[['text_ads', 'label_encoded']])
roberta_test_dataset = Dataset.from_pandas(test_df[['text_ads', 'label_encoded']])

roberta_train_dataset = roberta_train_dataset.map(tokenize_data_roberta, batched=True)
roberta_test_dataset = roberta_test_dataset.map(tokenize_data_roberta, batched=True)

roberta_train_dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'label_encoded'])
roberta_test_dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'label_encoded'])

roberta_train_dataset = roberta_train_dataset.rename_column("label_encoded", "labels")
roberta_test_dataset = roberta_test_dataset.rename_column("label_encoded", "labels")

roberta_training_args = TrainingArguments(
    output_dir='./roberta_results',
    num_train_epochs=3,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=16,
    evaluation_strategy='epoch',
    save_strategy='epoch',
    logging_dir='./roberta_logs',
    logging_steps=50,
    load_best_model_at_end=True,
    metric_for_best_model='f1',
    greater_is_better=True,
)

roberta_trainer = Trainer(
    model=roberta_model,
    args=roberta_training_args,
    train_dataset=roberta_train_dataset,
    eval_dataset=roberta_test_dataset,
    compute_metrics=compute_metrics,
)

roberta_trainer.train()

roberta_trainer.save_model('./roberta_fine_tuned')
roberta_tokenizer.save_pretrained('./roberta_fine_tuned')

# Step 5.3: Fine-Tune DistilBERT
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

distilbert_tokenizer = DistilBertTokenizerFast.from_pretrained('distilbert-base-uncased')
distilbert_model = DistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=num_labels)

def tokenize_data_distilbert(batch):
    return distilbert_tokenizer(batch['text_ads'], padding=True, truncation=True, max_length=128)

distilbert_train_dataset = Dataset.from_pandas(train_df[['text_ads', 'label_encoded']])
distilbert_test_dataset = Dataset.from_pandas(test_df[['text_ads', 'label_encoded']])

distilbert_train_dataset = distilbert_train_dataset.map(tokenize_data_distilbert, batched=True)
distilbert_test_dataset = distilbert_test_dataset.map(tokenize_data_distilbert, batched=True)

distilbert_train_dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'label_encoded'])
distilbert_test_dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'label_encoded'])

distilbert_train_dataset = distilbert_train_dataset.rename_column("label_encoded", "labels")
distilbert_test_dataset = distilbert_test_dataset.rename_column("label_encoded", "labels")

distilbert_training_args = TrainingArguments(
    output_dir='./distilbert_results',
    num_train_epochs=3,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=16,
    evaluation_strategy='epoch',
    save_strategy='epoch',
    logging_dir='./distilbert_logs',
    logging_steps=50,
    load_best_model_at_end=True,
    metric_for_best_model='f1',
    greater_is_better=True,
)

distilbert_trainer = Trainer(
    model=distilbert_model,
    args=distilbert_training_args,
    train_dataset=distilbert_train_dataset,
    eval_dataset=distilbert_test_dataset,
    compute_metrics=compute_metrics,
)

distilbert_trainer.train()

distilbert_trainer.save_model('./distilbert_fine_tuned')
distilbert_tokenizer.save_pretrained('./distilbert_fine_tuned')

# Step 6: Create Ensemble Model
def get_preds_and_probs(trainer, dataset):
    predictions = trainer.predict(dataset)
    preds = np.argmax(predictions.predictions, axis=1)
    probs = torch.nn.functional.softmax(torch.tensor(predictions.predictions), dim=-1).numpy()
    return preds, probs

# Get predictions and probabilities from BERT
bert_preds, bert_probs = get_preds_and_probs(bert_trainer, bert_test_dataset)

# Get predictions and probabilities from RoBERTa
roberta_preds, roberta_probs = get_preds_and_probs(roberta_trainer, roberta_test_dataset)

# Get predictions and probabilities from DistilBERT
distilbert_preds, distilbert_probs = get_preds_and_probs(distilbert_trainer, distilbert_test_dataset)

# Average the probabilities
ensemble_probs = (bert_probs + roberta_probs + distilbert_probs) / 3
ensemble_preds = np.argmax(ensemble_probs, axis=1)

# Step 7: Evaluate Models
y_true = test_df['label_encoded']

print("BERT Classification Report:")
print(classification_report(y_true, bert_preds, target_names=label_encoder.classes_))

print("RoBERTa Classification Report:")
print(classification_report(y_true, roberta_preds, target_names=label_encoder.classes_))

print("DistilBERT Classification Report:")
print(classification_report(y_true, distilbert_preds, target_names=label_encoder.classes_))

print("Ensemble Model Classification Report:")
print(classification_report(y_true, ensemble_preds, target_names=label_encoder.classes_))
