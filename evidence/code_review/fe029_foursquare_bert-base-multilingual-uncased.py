# =========================
# Library
# =========================
import numpy as np
import pandas as pd
from tqdm import tqdm
import sys, os
from transformers import DistilBertModel, DistilBertTokenizer,AutoModel,AutoTokenizer
import torch.nn.functional as F
import torch.nn as nn
import torch
from torch.utils.data import DataLoader, Dataset

# =========================
# Constant
# =========================
TRAIN_PATH = "../data/train.csv"

# =========================
# Settings
# =========================
fe = "029"
MAX_LEN = 32
BS = 128
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BERT_MODEL = 'bert-base-multilingual-uncased'

if not os.path.exists(f"../output/fe/fe{fe}"):
    os.makedirs(f"../output/fe/fe{fe}")
    os.makedirs(f"../output/fe/fe{fe}/model")

# =========================
# Functions
# =========================
class BertDataset(Dataset):
    def __init__(self, text, tokenizer, max_len):
        self.text = text
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.text)

    def __getitem__(self, item):
        text = str(self.text[item])
        inputs = self.tokenizer(
            text,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_token_type_ids=True
        )
        ids = inputs["input_ids"]
        mask = inputs["attention_mask"]
        token_type_ids = inputs["token_type_ids"]
        
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
            "token_type_ids": torch.tensor(token_type_ids, dtype=torch.long)
        }
    
class bert_model(nn.Module):
    def __init__(self):
        super(bert_model, self).__init__()
        self.model = AutoModel.from_pretrained(BERT_MODEL)

    def forward(self, ids, mask):
        # pooler
        bert_out = self.model(ids, attention_mask=mask)[0]
        x = F.normalize((bert_out[:, 1:, :]*mask[:, 1:, None]).mean(axis=1))
        return x

# ============================
# Main
# ============================
train = pd.read_csv(TRAIN_PATH)

tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL)

train.head()

train["name"] = train["name"].astype(str)
train["name"] = train["name"].str.lower()

train["name"].nunique()

name = train["name"].unique()

np.save(f"../output/fe/fe{fe}/model/name.npy",name)

train_ = BertDataset(name, tokenizer, MAX_LEN)
train_loader = DataLoader(
        dataset=train_, batch_size=BS * 2, shuffle=False)

model = bert_model()
model = model.to(device)
model.eval()
val_preds = []
with torch.no_grad():
    for d in tqdm(train_loader,total=len(train_loader)):
        input_ids = d['input_ids']
        mask = d['attention_mask']
        token_type_ids = d["token_type_ids"]
        input_ids = input_ids.to(device)
        mask = mask.to(device)
        output = model(input_ids, mask)
        val_preds.append(output.detach().cpu().numpy().astype(np.float32))

val_preds= np.concatenate(val_preds)

np.save(f"../output/fe/fe{fe}/model/bert_base_multilingual_embedding.npy",val_preds)