import torch
import torch.nn as nn
from tokenizers import AddedToken
from transformers import CLIPModel, VideoMAEModel, Wav2Vec2Model, VideoMAEConfig, CLIPConfig, Wav2Vec2Config, XLMRobertaConfig
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, AutoModelForSeq2SeqLM
from model.additional_modules import LSTM_fc, FC_head, Gate_Attention
from argparse import Namespace 
from model.model import Multimodal_LLM
from data.dataset import CustomDataset
from iteration import train_model, train_one_epoch, validate
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np
from copy import deepcopy
from sklearn.model_selection import train_test_split
from transformers import BertTokenizer, AlbertTokenizer, XLMRobertaTokenizerFast, PreTrainedTokenizerFast #only for gpt2 and assign values
from transformers import GPT2Model, BertModel, AlbertModel, XLMRobertaModel
import pickle
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')
import os
import torchvision.transforms.functional as F_t

# --- Final Path Handling ---
# 1. Define the absolute path to the project's root directory.
# This ensures paths work regardless of where you run the script from.
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# 2. Define the full path to the CSV file.
CSV_PATH = os.path.join(PROJECT_ROOT, 'final_data', 'classification_final_data', 'final_processed_data_one_hot.csv')
# --- End Path Handling ---


tasks_bool = {"offensive" : True, "offensive_level": True, "sentiment" : True}
tasks = []
name = "gpt2_vidmae_whisper_"

for k, v in tasks_bool.items():
    if tasks_bool[k]:
        tasks.append(k)
        name += k + "_"
        
config = Namespace(
    file_name=name + "0",
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    tokenizer_path="ckpts",
    tasks = tasks,
    offensive_bool = tasks_bool["offensive"],
    offensive_level_bool = tasks_bool["offensive_level"],
    sentiment_bool = tasks_bool["sentiment"],
    video_encoder="MCG-NJU/videomae-base",
    audio_encoder="openai/whisper-small",
    lstm_or_conv = False,
    image_conv_kernel=23,
    image_conv_stride=3,
    image_conv_padding=8,
    video_conv_kernel=36,
    video_conv_stride=24,
    video_conv_padding=0,
    audio_conv_kernel=50,
    audio_conv_stride=23,
    audio_conv_padding=1,
    llm_embed_dim=768,
    llm_output_dim=768,
    attn_dropout=0.1,
    is_add_bias_kv=True,
    is_add_zero_attn=True,
    attention_heads=8,
    image_dim=768,
    video_dim=768,
    audio_dim=768,
    image_seq_len=197,
    video_seq_len=1568,
    audio_seq_len=1500,
    min_mm_seq_len=64,
    lstm_num_layers=1,
    tokenizer_max_len=128,
    add_pooling = False,
    train=True,
    directory = "checkpoints/",
    results_directory = "results/"
)
print(f"Using device: {config.device}")

# Load the dataframe using the absolute path.
print(f"Loading data from: {CSV_PATH}")
df = pd.read_csv(CSV_PATH)

df_train_val, df_test = train_test_split(df, test_size=0.1, random_state=42)
df_train, df_val = train_test_split(df_train_val, test_size=0.1, random_state=42)

num_epochs = 5
patience = 10
batch_size = 1

#for roberta
tokenizer = XLMRobertaTokenizerFast.from_pretrained("l3cube-pune/hing-roberta")
model = XLMRobertaModel.from_pretrained("l3cube-pune/hing-roberta", dtype=torch.float32)

model = Multimodal_LLM(batch_size=batch_size, config=config, tokenizer=tokenizer, adapter_llm=model)


# --- CRUCIAL CHANGE ---
# Pass the PROJECT_ROOT to the CustomDataset so it knows where to find the files.
# This now matches the updated __init__ method in your dataset.py
train_ds = CustomDataset(dataframe=df_train, train=True, tokenizer=tokenizer, project_root=PROJECT_ROOT)
val_ds = CustomDataset(dataframe=df_val, train=True, tokenizer=tokenizer, project_root=PROJECT_ROOT)
test_ds = CustomDataset(dataframe=df_test, train=False, tokenizer=tokenizer, project_root=PROJECT_ROOT)
# --- END CRUCIAL CHANGE ---


train_dataloader = DataLoader(train_ds, batch_size=batch_size, num_workers=0, shuffle=True)
val_dataloader = DataLoader(val_ds, batch_size=batch_size, num_workers=0)
test_dataloader = DataLoader(test_ds, batch_size=batch_size, num_workers=0)


train_model(model, train_dataloader, val_dataloader, config, num_epochs, "offensive", "f1", devices=None)

