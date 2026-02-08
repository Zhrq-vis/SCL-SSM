import os
import sys
import csv
import argparse
import random

import numpy as np
import pandas as pd

import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import Adam
from tqdm import tqdm
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report
from prettytable import PrettyTable

from Dataset import Dataset
from LSTM.Model_ssm import Classifier


# -----------------------------
# Reproducibility
# -----------------------------
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# -----------------------------
# EMA helper
# -----------------------------
class EMA:
    """Exponential Moving Average of model parameters."""
    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {}
        self.backup = {}

        for name, p in model.named_parameters():
            if p.requires_grad:
                self.shadow[name] = p.detach().clone()

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            assert name in self.shadow
            new_avg = self.decay * self.shadow[name] + (1.0 - self.decay) * p.detach()
            self.shadow[name] = new_avg.clone()

    def apply_shadow(self, model: torch.nn.Module):
        self.backup = {}
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            self.backup[name] = p.detach().clone()
            p.data.copy_(self.shadow[name].data)

    def restore(self, model: torch.nn.Module):
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            p.data.copy_(self.backup[name].data)
        self.backup = {}


# -----------------------------
# R-Drop loss
# -----------------------------
def rdrop_loss(logits1: torch.Tensor,
               logits2: torch.Tensor,
               labels: torch.Tensor,
               ce_criterion: nn.Module,
               alpha: float = 1.0) -> torch.Tensor:
    """
    logits1/logits2: (B, C)
    labels: (B,)
    """
    ce1 = ce_criterion(logits1, labels)
    ce2 = ce_criterion(logits2, labels)
    ce = 0.5 * (ce1 + ce2)

    log_p1 = F.log_softmax(logits1, dim=-1)
    log_p2 = F.log_softmax(logits2, dim=-1)
    p1 = log_p1.exp()
    p2 = log_p2.exp()

    # symmetric KL
    kl_1_2 = F.kl_div(log_p1, p2, reduction="batchmean")
    kl_2_1 = F.kl_div(log_p2, p1, reduction="batchmean")
    kl = 0.5 * (kl_1_2 + kl_2_1)

    return ce + alpha * kl


# -----------------------------
# PrettyTable -> CSV
# -----------------------------
def table2csv(string_data: str, table_name: str):
    lines = [line.strip() for line in string_data.strip().split('\n')]
    lines = [line[1:-1] for line in lines]  # remove leading/trailing '+'

    with open(table_name, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        for line in lines:
            row = [cell.strip() for cell in line.split('|')]
            writer.writerow([cell for cell in row if cell])


# -----------------------------
# Evaluation
# -----------------------------
@torch.no_grad()
def evaluate(model: torch.nn.Module, test_data: pd.DataFrame, device: torch.device, ema: EMA = None, batch_size: int = 2):
    test = Dataset(test_data)
    test_dataloader = torch.utils.data.DataLoader(test, batch_size=batch_size, shuffle=False)

    model.eval()

    if ema is not None:
        ema.apply_shadow(model)

    predictions_labels = []
    true_labels = []
    total_correct = 0
    total_count = 0

    for test_input, test_label in test_dataloader:
        test_label = test_label.to(device)

        mask = test_input['attention_mask'].to(device)
        input_id = test_input['input_ids'].to(device)   # <-- 不 squeeze，保留 (B,7,T)

        logits = model(input_id, mask)
        pred = logits.argmax(dim=1)

        total_correct += (pred == test_label).sum().item()
        total_count += test_label.numel()

        true_labels += test_label.cpu().numpy().flatten().tolist()
        predictions_labels += pred.cpu().numpy().flatten().tolist()

    acc = total_correct / max(1, total_count)

    if ema is not None:
        ema.restore(model)

    return true_labels, predictions_labels, acc


# -----------------------------
# Training per fold
# -----------------------------
def train_one_fold(model: torch.nn.Module,
                   train_data: pd.DataFrame,
                   test_data: pd.DataFrame,
                   learning_rate: float,
                   epochs: int,
                   fold: int,
                   device: torch.device,
                   rdrop_alpha: float,
                   ema_decay: float,
                   grad_clip: float,
                   train_batch_size: int,
                   eval_batch_size: int,
                   out_dir: str):

    os.makedirs(out_dir, exist_ok=True)

    train_ds = Dataset(train_data)
    train_dataloader = torch.utils.data.DataLoader(train_ds, batch_size=train_batch_size, shuffle=True)

    ce_criterion = nn.CrossEntropyLoss().to(device)
    optimizer = Adam(model.parameters(), lr=learning_rate)

    model.to(device)
    ema = EMA(model, decay=ema_decay)

    result_txt = os.path.join(out_dir, 'result_new_class.txt')

    for epoch_num in range(epochs):
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_count = 0

        for train_input, train_label in tqdm(train_dataloader, desc=f"[Fold {fold}] Epoch {epoch_num+1}/{epochs}", leave=False):
            train_label = train_label.to(device)
            mask = train_input['attention_mask'].to(device)
            input_id = train_input['input_ids'].to(device)  # <-- (B,7,T)

            optimizer.zero_grad(set_to_none=True)

            # R-Drop: two stochastic forward passes
            logits1 = model(input_id, mask)
            logits2 = model(input_id, mask)

            loss = rdrop_loss(logits1, logits2, train_label, ce_criterion, alpha=rdrop_alpha)
            loss.backward()

            if grad_clip is not None and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            optimizer.step()
            ema.update(model)

            total_loss += loss.item() * train_label.size(0)
            pred = logits1.argmax(dim=1)  # 用第一路统计训练 acc
            total_correct += (pred == train_label).sum().item()
            total_count += train_label.numel()

        train_loss = total_loss / max(1, total_count)
        train_acc = total_correct / max(1, total_count)

        msg = f"Fold {fold} | Epochs: {epoch_num+1} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}"
        print(msg)
        with open(result_txt, 'a') as f:
            print(msg, file=f)

        # Evaluation with EMA shadow
        true_labels, pred_labels, test_acc = evaluate(model, test_data, device, ema=ema, batch_size=eval_batch_size)


        # classification report
        results = pd.DataFrame(classification_report(true_labels, pred_labels, output_dict=True, zero_division=0))
        table = PrettyTable()
        table.field_names = [""] + list(results.columns)

        for idx, row in results.iterrows():
            # 只保留 float 列
            row_vals = []
            for v in row.tolist():
                if isinstance(v, float):
                    row_vals.append(round(v, 3))
            table.add_row([idx] + row_vals)

        print(table)
        with open(result_txt, 'a') as f:
            print(table, file=f)

        file_name = os.path.join(out_dir, f"fold_{fold}_epoch_{epoch_num+1}.csv")
        table2csv(table.get_string(), file_name)


# -----------------------------
# K-Fold
# -----------------------------
def kfold_cross_validation(df: pd.DataFrame, args):
    skf = StratifiedKFold(n_splits=args.k_folds, shuffle=True, random_state=args.seed)
    X = df.drop('family', axis=1)
    y = df['family']

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    fold = 0
    for train_idx, test_idx in skf.split(X, y):
        fold += 1
        print(f"Fold {fold}/{args.k_folds}")

        df_train, df_test = df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)

        # IMPORTANT: 用 Model_ssm 的 Classifier（7段拼接 head）
        model = Classifier(
            hidden_size=768,
            num_classes=args.num_classes,
            max_seq_len=args.max_seq_len,
            gpt_model_name=args.gpt_model_name,
            compression_ratio=args.compression_ratio
        )

        out_dir = os.path.join(args.out_dir, f"fold_{fold}")
        train_one_fold(
            model=model,
            train_data=df_train,
            test_data=df_test,
            learning_rate=args.lr,
            epochs=args.epochs,
            fold=fold,
            device=device,
            rdrop_alpha=args.rdrop_alpha,
            ema_decay=args.ema_decay,
            grad_clip=args.grad_clip,
            train_batch_size=args.train_batch_size,
            eval_batch_size=args.eval_batch_size,
            out_dir=out_dir
        )


def get_args():
    parser = argparse.ArgumentParser(description='Ransomware family classification with Model_ssm + R-Drop + EMA')

    parser.add_argument('--Data_csv_path', default=r'formatted_data_split_feature.csv', help='CSV path')
    parser.add_argument('--gpt_model_name', default=r'./RDC_GPT_models', help='Local GPT2 model dir')
    parser.add_argument('--out_dir', default='family_rdrop_ema_results', help='Output directory')

    parser.add_argument('--num_classes', type=int, default=12)
    parser.add_argument('--max_seq_len', type=int, default=1024)
    parser.add_argument('--compression_ratio', type=int, default=1024)

    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--k_folds', type=int, default=4)

    parser.add_argument('--rdrop_alpha', type=float, default=1.0, help='KL weight for R-Drop')
    parser.add_argument('--ema_decay', type=float, default=0.999, help='EMA decay')
    parser.add_argument('--grad_clip', type=float, default=1.0)

    parser.add_argument('--train_batch_size', type=int, default=1)
    parser.add_argument('--eval_batch_size', type=int, default=2)

    parser.add_argument('--seed', type=int, default=42)

    return parser.parse_args()


def main():
    args = get_args()
    set_seed(args.seed)

    df = pd.read_csv(args.Data_csv_path)
    df.fillna('', inplace=True)

    # family 标签应为 int 类别 0..(C-1)
    # 如果你的 family 不是从 0 开始，建议在这里做映射
    # df['family'] = pd.Categorical(df['family']).codes

    kfold_cross_validation(df, args)


if __name__ == "__main__":
    main()