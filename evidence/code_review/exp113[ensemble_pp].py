# =========================
# Library
# =========================
import numpy as np
import pandas as pd
from tqdm import tqdm
import sys, os
from transformers import DistilBertModel, DistilBertTokenizer,AutoModel,AutoTokenizer
from transformers import AdamW, get_linear_schedule_with_warmup
from torch.cuda.amp import autocast, GradScaler
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
import torch.nn.functional as F
import torch.nn as nn
import torch
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score
import logging
import sys
from contextlib import contextmanager
import time
import random
import math
import cudf, cuml, cupy
from cuml.feature_extraction.text import TfidfVectorizer
from cuml.neighbors import NearestNeighbors
import gc
import transformers
import optuna
transformers.logging.set_verbosity_error()
%env TOKENIZERS_PARALLELISM=true
%matplotlib inline

# =========================
# Constant
# =========================
TRAIN_PATH = "../data/train.csv"
TARGET = "point_of_interest"

# =========================
# Settings
# =========================
exp = "113"
if not os.path.exists(f"../output/exp/ex{exp}"):
    os.makedirs(f"../output/exp/ex{exp}")
    os.makedirs(f"../output/exp/ex{exp}/model")
LOGGER_PATH = f"../output/exp/ex{exp}/ex_{exp}.txt"
MODEL_PATH_BASE = f"../output/exp/ex{exp}/model/ex{exp}"

# =========================
# Function
# =========================
# https://www.kaggle.com/code/columbia2131/foursquare-iou-metrics
def get_id2poi(input_df: pd.DataFrame) -> dict:
    return dict(zip(input_df['id'], input_df['point_of_interest']))

def get_poi2ids(input_df: pd.DataFrame) -> dict:
    return input_df.groupby('point_of_interest')['id'].apply(set).to_dict()

def get_score(input_df: pd.DataFrame):
    scores = []
    for id_str, matches in zip(input_df['id'].to_numpy(), input_df['matches'].to_numpy()):
        targets = poi2ids[id2poi[id_str]]
        preds = set(matches.split())
        score = len((targets & preds)) / len((targets | preds))
        scores.append(score)
    scores = np.array(scores)
    return scores.mean()

def join(df):
    x = [str(e) for e in list(df)]
    return " ".join(x)


def objective(trial):
    w1 = trial.suggest_float('w1', 0, 1)
    w2 = trial.suggest_float('w2', 0, 1)
    w3 = trial.suggest_float('w3', 0, 1)
    w4 = trial.suggest_float('w4', 0, 1)
    w_sum1 = w1 + w2 + w3 + w4
    w1 /= w_sum1
    w2 /= w_sum1
    w3 /= w_sum1
    w4 /= w_sum1
    train_fold0["ensemble"] = train_fold0["pred"]*w1 + roberta.reshape(-1)*w2 + deberta.reshape(-1)*w3 + train_fold0["cat_pred"]*w4
    val_tr_ = train_fold0[train_fold0["ensemble"] >= 0.5].reset_index(drop=True)
    val_id = train_raw[train_raw["set"] == 0]["id"].unique()
    val_id_match = pd.DataFrame()
    val_id_match["id"] = val_id
    val_id_match["near_id"] = val_id
    val_all = pd.concat([val_id_match,val_tr_[["id","near_id"]]]).reset_index(drop=True)
    val_all_ = val_all.copy()
    val_all_.columns = ["near_id","id"]
    val_all = pd.concat([val_all,val_all_]).reset_index(drop=True)
    val_all = val_all.drop_duplicates(subset=["id","near_id"]).reset_index(drop=True)
    del val_all_
    gc.collect()
    val_all = val_all.merge(train_raw[["id","point_of_interest"]],how="left",on="id").reset_index(drop=True)
    docs = val_all.groupby("id")["near_id"].apply(join)
    docs = docs.reset_index()
    docs.columns = ["id","matches"]
    score = get_score(docs)
    return score * -1

# ============================
# Main
# ============================
train = pd.read_csv(TRAIN_PATH)
train_fold0 = pd.read_csv("../output/exp/ex062/ex062_pred.csv")
train_fold0 = train_fold0.merge(train[["id","country"]],how="left",on="id")

cat = pd.read_csv("../output/exp/ex087/ex087_pred.csv")
cat.columns = ["id","near_id","cat_pred"]
train_fold0 = train_fold0.merge(cat,how="left",on=["id","near_id"])

deberta = np.load(f"../output/exp/ex_charm_05/oof.npy")
roberta = np.load(f"../output/exp/ex100/oof.npy")

train_raw = pd.read_csv(TRAIN_PATH)
kf = GroupKFold(n_splits=2)
for i, (trn_idx, val_idx) in enumerate(kf.split(train_raw, train_raw[TARGET],
                                                train_raw[TARGET])):
    train_raw.loc[val_idx, "set"] = i

# optuna前のcv check
w1 = 0.2
w2 = 0.25
w3 = 0.25
w4 = 0.3
train_fold0["ensemble"] = train_fold0["pred"]*w1 + roberta.reshape(-1)*w2 + deberta.reshape(-1)*w3 + train_fold0["cat_pred"]*w4
val_tr_ = train_fold0[train_fold0["ensemble"] >= 0.5].reset_index(drop=True)
val_id = train_raw[train_raw["set"] == 0]["id"].unique()
val_id_match = pd.DataFrame()
val_id_match["id"] = val_id
val_id_match["near_id"] = val_id
val_all = pd.concat([val_id_match,val_tr_[["id","near_id"]]]).reset_index(drop=True)
val_all_ = val_all.copy()
val_all_.columns = ["near_id","id"]
val_all = pd.concat([val_all,val_all_]).reset_index(drop=True)
val_all = val_all.drop_duplicates(subset=["id","near_id"]).reset_index(drop=True)
del val_all_
gc.collect()
val_all = val_all.merge(train_raw[["id","point_of_interest"]],how="left",on="id").reset_index(drop=True)
id2poi = get_id2poi(val_all)
poi2ids = get_poi2ids(val_all)
docs = val_all.groupby("id")["near_id"].apply(join)
docs = docs.reset_index()
docs.columns = ["id","matches"]
score = get_score(docs)
print(score)

study = optuna.create_study()
study.optimize(objective, n_trials=100)

w1 = 0.02571305035427461
w2 = 0.5589925211363063
w3 = 0.7415007534811872
w4 = 0.6180437945722406
wsum = w1 + w2 + w3 + w4
w1 /= wsum
w2 /= wsum
w3 /= wsum
w4 /= wsum

print(w1,w2,w3,w4)

# cv check
train_fold0["ensemble"] = train_fold0["pred"]*w1 + roberta.reshape(-1)*w2 + deberta.reshape(-1)*w3 + train_fold0["cat_pred"]*w4
val_tr_ = train_fold0[train_fold0["ensemble"] >= 0.5].reset_index(drop=True)
val_id = train_raw[train_raw["set"] == 0]["id"].unique()
val_id_match = pd.DataFrame()
val_id_match["id"] = val_id
val_id_match["near_id"] = val_id
val_all = pd.concat([val_id_match,val_tr_[["id","near_id"]]]).reset_index(drop=True)
val_all_ = val_all.copy()
val_all_.columns = ["near_id","id"]
val_all = pd.concat([val_all,val_all_]).reset_index(drop=True)
val_all = val_all.drop_duplicates(subset=["id","near_id"]).reset_index(drop=True)
del val_all_
gc.collect()
val_all = val_all.merge(train_raw[["id","point_of_interest"]],how="left",on="id").reset_index(drop=True)
id2poi = get_id2poi(val_all)
poi2ids = get_poi2ids(val_all)
docs = val_all.groupby("id")["near_id"].apply(join)
docs = docs.reset_index()
docs.columns = ["id","matches"]
score = get_score(docs)
print(score)

# pp
docs["matches_len"] = docs["matches"].map(lambda x:len(x.split(" ")))
df_docs_3 = docs[docs["matches_len"] > 3].reset_index(drop=True)
near_id_value = df_docs_3["matches"].values
id_list = df_docs_3["id"].values
key_id_list = []
for n,key_id in tqdm(enumerate(id_list),total=len(id_list)):
    if key_id in(key_id_list):
        pass
    else:
        len_list = []
        key_near_id = near_id_value[n]
        a = len(key_near_id.split(" "))
        for near_id in near_id_value:
            b = len(near_id.split(" "))
            c = len(set(key_near_id.split(" ")) & set(near_id.split(" ")))
            len_list.append([a,b,c])
        df = pd.DataFrame(len_list)
        df.columns = ["id_len","near_id_len","common_len"]
        df["id_rate"] =  df["common_len"] / df["id_len"]
        df["near_id_rate"] = df["common_len"] / df["near_id_len"]
        df["id"] = id_list
        df = df[df["common_len"] != 0].reset_index(drop=True)
        df = df[(df["id_rate"] >= 0.5) | (df["near_id_rate"] >= 0.5)].reset_index(drop=True)
        if len(df) > 1:
            for k in df["id"]:
                key_id_list.append(k)
            all_id = near_id_value[df_docs_3["id"].isin(df["id"])]
            all_id_concat = []
            for i in all_id:
                all_id_concat += i.split(" ")
            all_id_unique = list(set(all_id_concat))
            near_id_value[df_docs_3["id"].isin(df["id"])] = " ".join(all_id_unique)

df_docs_3_ = df_docs_3.copy()
df_docs_3_["matches"] = near_id_value
df_docs_under_3 = docs[docs["matches_len"] <= 3].reset_index(drop=True)
df_docs = pd.concat([df_docs_under_3[["id","matches"]],df_docs_3_[["id","matches"]]]).reset_index(drop=True)
score = get_score(df_docs)
print(score)

df_docs_3_.to_csv(f"../output/exp/ex{exp}/exp{exp}_pp_only.csv",index=False)
df_docs.to_csv(f"../output/exp/ex{exp}/exp{exp}_pp.csv",index=False)

new_pair = []
id_array = df_docs_3_["id"].values
match_array = df_docs_3_["matches"].values
for i in tqdm(range(len(df_docs_3_))):
    id_ = id_array[i]
    match_ = match_array[i]
    df_ = pd.DataFrame()
    df_["near_id"] = match_.split(" ")
    df_["id"] = id_
    new_pair.append(df_)

val_all["id_near_id"] = val_all["id"].astype(str) + "-" + val_all["near_id"].astype(str)
new_pair = pd.concat(new_pair).reset_index(drop=True)
new_pair["id_near_id"] = new_pair["id"].astype(str) + "-" + new_pair["near_id"].astype(str)
new_pair = new_pair[~new_pair["id_near_id"].isin(val_all["id_near_id"])].reset_index(drop=True)

new_pair = new_pair.merge(train_raw[["id","point_of_interest"]],how="left",on="id")
train_raw_ = train_raw[["id","point_of_interest"]].copy()
train_raw_.columns = ["near_id","near_point_of_interest"]
new_pair = new_pair.merge(train_raw_[["near_id","near_point_of_interest"]],how="left",on="near_id")
new_pair["target"] = new_pair["point_of_interest"] == new_pair["near_point_of_interest"]
new_pair["target"] = new_pair["target"].astype(int)

new_pair.to_csv("../output/exp/ex113/ex113_pp_new_pair_fold0.csv",index=False)