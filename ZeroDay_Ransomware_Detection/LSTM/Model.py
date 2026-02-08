import torch
from torch import nn
from transformers import GPT2Model

class AttnPool(nn.Module):
    """
    Attention Pooling: 对 token 序列做可学习加权汇聚
    输入:  (B, T, H)
    输出:  (B, H)
    注意：这里不处理全空段；全空段在 Classifier 里用 missing embedding 显式处理。
    """
    def __init__(self, hidden_size: int, dropout: float = 0.1):
        super().__init__()
        self.query = nn.Parameter(torch.randn(hidden_size))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        # x: (B,T,H), mask: (B,T) with 1 for valid
        mask_bool = mask.to(dtype=torch.bool)  # (B,T)

        scores = torch.einsum("bth,h->bt", x, self.query)  # (B,T)
        scores = scores.masked_fill(~mask_bool, -1e9)

        attn = torch.softmax(scores, dim=-1)  # (B,T)
        attn = self.dropout(attn)

        pooled = torch.einsum("bt,bth->bh", attn, x)  # (B,H)
        return pooled

class Classifier(nn.Module):
    """
    保持你的原接口:
      forward(input_id, mask) -> logits (B, num_classes)
    其中 input_id/mask 的 shape 仍然是 (B, 7, T)
    """
    def __init__(
        self,
        hidden_size: int,
        num_classes: int,
        max_seq_len: int,
        gpt_model_name: str,
        compression_ratio: int,
        fusion_layers: int = 2,
        fusion_heads: int = 4,
        fusion_dropout: float = 0.1,
        freeze_gpt: bool = True,
        unfreeze_last_n_layers: int = 0,
    ):
        super(Classifier, self).__init__()

        self.gpt2model = GPT2Model.from_pretrained(gpt_model_name)
        self.hidden_size = hidden_size

        # 1) token-level -> segment-level: Attention Pooling
        self.pool = AttnPool(hidden_size=hidden_size, dropout=fusion_dropout)

        # ✅ 显式缺失建模：missing segment embedding（空段固定用这个，不用 padding hidden）
        self.missing_seg = nn.Parameter(torch.zeros(hidden_size))

        # ✅ 显式存在性建模：presence embedding（0=missing, 1=present）
        self.presence_embed = nn.Embedding(2, hidden_size)
        nn.init.normal_(self.presence_embed.weight, mean=0.0, std=0.02)

        # 可选：segment 向量做个 LN，让融合更稳
        self.seg_norm = nn.LayerNorm(hidden_size)

        # 2) 7-token 融合层：2-layer Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=fusion_heads,
            dim_feedforward=hidden_size * 4,
            dropout=fusion_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.fuser = nn.TransformerEncoder(encoder_layer, num_layers=fusion_layers)

        # 3) 输出头：融合后 mean pooling + 分类
        self.dropout = nn.Dropout(fusion_dropout)
        self.fc1 = nn.Linear(hidden_size, num_classes)

        # 冻结/解冻策略
        if freeze_gpt:
            for p in self.gpt2model.parameters():
                p.requires_grad = False

            if unfreeze_last_n_layers > 0:
                total = len(self.gpt2model.h)
                start = max(0, total - unfreeze_last_n_layers)
                for i in range(start, total):
                    for p in self.gpt2model.h[i].parameters():
                        p.requires_grad = True
                for p in self.gpt2model.ln_f.parameters():
                    p.requires_grad = True

    def forward(self, input_id, mask):
        """
        input_id: (B, 7, T)
        mask:     (B, 7, T)
        """
        input_ids = torch.split(input_id, 1, dim=1)
        masks = torch.split(mask, 1, dim=1)

        seg_vecs = []
        for sub_input_id, sub_mask in zip(input_ids, masks):
            sub_input_id = sub_input_id.squeeze(1)  # (B,T)
            sub_mask = sub_mask.squeeze(1)          # (B,T)

            # 该段是否存在（每个样本一位）
            present = (sub_mask.sum(dim=1) > 0)  # (B,)

            # 先给 pooled 一个占位
            B = sub_input_id.size(0)
            pooled = self.missing_seg.unsqueeze(0).expand(B, -1)  # (B,H)

            # 只对“存在”的样本跑 GPT2 + AttnPool（避免空段 padding hidden 噪声）
            if present.any():
                idx = torch.nonzero(present, as_tuple=False).squeeze(1)
                gpt_out, _ = self.gpt2model(
                    input_ids=sub_input_id[idx],
                    attention_mask=sub_mask[idx],
                    return_dict=False
                )
                pooled_present = self.pool(gpt_out, sub_mask[idx])  # (Bp,H)
                pooled = pooled.clone()
                pooled[idx] = pooled_present

            # ✅ 把 present/missing 作为结构信号加进去（关键！）
            presence_id = present.to(torch.long)  # missing=0, present=1
            pooled = pooled + self.presence_embed(presence_id)

            pooled = self.seg_norm(pooled)
            seg_vecs.append(pooled)

        x = torch.stack(seg_vecs, dim=1)  # (B,7,H)

        # 融合（此处不 mask 掉缺失段，因为缺失本身是强信号；我们已经用 presence_embed 显式告知）
        x = self.fuser(x)  # (B,7,H)

        x = x.mean(dim=1)
        x = self.dropout(x)
        logits = self.fc1(x)
        return logits

