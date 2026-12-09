import pandas as pd
from transformers import (AutoTokenizerm AutoModelForSequenceClassification, DataCollatorWithPadding, Trainer, TrainingArguments, logging)
import os
import numpy as np
import torch
from datasets import Dataset
from sklearn.model_selection import train_text_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold
import medspacy
from negspacy.termsets import termset
from spacy.matchet import Phrase Matcher
from spacy.tokens import Span
from spacy.util import filter_spans
from spacy.language import Language
from negspacy.negation import Negex 

# Ensure no PHI leakage
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load dataset
df = pd.read_csv(path_to_clinical_note_dataset)

# Load tokenizer and encoder
tokenizer = AutoTokenizer.from_pretrained(path_to_locally_saved_model)
model = AutoModel.from_pretrained(model_id).to(device)
model.eval()

max_len=512
stride=128
batch=4
epochs=5
lr=2e-5
seed=42

#Specify training data
trainset=pd.read_csv(path_to_clinical_notes)
trainset["revised_note"]=trainset["revised_note"].astype(str)
trainset["mets_presence"]=trainset["mets_presence"].astype(int)

#Note chunking
def chunk_notes(text_list):
    ids, masks, note_ids, chunk_ids = [], [], [], []

    for note_i, text in enumerate(text_list):
        enc = tokenizer(
            text,
            truncation=True,
            return_overflowing_tokens=True,
            max_length=max_len,
            stride=stride,
            return_attention_mask=True
        )

        for c, (inp, att) in enumerate(zip(enc["input_ids"], enc["attention_mask"])):
            ids.append(inp)
            masks.append(att)
            note_ids.append(note_i)
            chunk_ids.append(c)

    return {
        "input_ids": ids,
        "attention_mask": masks,
        "note_id": note_ids,
        "chunk_id": chunk_ids
    }

def make_dataset(trainset, text_col, label_col):
    chunks = chunk_notes(trainset[text_col].tolist())
    labels = trainset[label_col].tolist()

    chunks["labels"] = [labels[n] for n in chunks["note_id"]]
    return Dataset.from_dict(chunks)

#Compute performance metrics
def compute_note_level_metrics(eval_pred):
    logits, labels = eval_pred
    probs = torch.softmax(torch.tensor(logits), dim=1)[:, 1].numpy()

    note_ids = np.array(trainer.eval_dataset["note_id"])

    trainset_pred = pd.DataFrame({
        "note_id": note_ids,
        "prob": probs,
        "label": labels
    })

    note_trainset = trainset_pred.groupby("note_id").agg(
        prob=("prob", "mean"),
        label=("label", "first")
    )

    preds = (note_trainset["prob"] >= 0.5).astype(int)

    p, r, f1, _ = precision_recall_fscore_support(
        note_trainset["label"], preds, average="binary"
    )
    acc = accuracy_score(note_trainset["label"], preds)

    return {
        "accuracy": acc,
        "precision": p,
        "recall": r,
        "f1": f1
    }

data_collator = DataCollatorWithPadding(tokenizer)

#Mets presence model
train_set, val_set = train_test_split(
    trainset,
    test_size=0.2,
    stratify=trainset["mets_presence"],
    random_state=seed
)
train_ds = make_dataset(train_set, "revised_note", "mets_presence")
val_ds = make_dataset(val_set, "revised_note", "mets_presence")

model = AutoModelForSequenceClassification.from_pretrained(
    model_id, num_labels=2
).to(device)

output_model=[path_to_fine_tuned_model]

training_args = TrainingArguments(
    output_dir=output_model,
    per_device_train_batch_size=batch,
    per_device_eval_batch_size=batch,
    learning_rate=lr,
    num_train_epochs=epochs,
    save_steps=0,
    greater_is_better=True,
    logging_dir=os.path.join(output_model, "logs"),
    logging_steps=200,
    seed=seed,
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_note_level_metrics
)

trainer.train()
trainer.save_model(output_model)
tokenizer.save_pretrained(output_model)