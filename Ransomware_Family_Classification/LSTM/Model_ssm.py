import torch
from torch import nn
from transformers import GPT2Model

class DiagonalSSMCompressor(nn.Module):
    """A lightweight diagonal state-space sequence compressor.

    Implements a per-channel stable recurrence:
        s_t = a ⊙ s_{t-1} + (1-a) ⊙ x_t
    where a = sigmoid(logit_a) in (0,1), learned per channel.

    This behaves like a learnable exponential moving average (SSM with diagonal transition),
    giving strong long-context smoothing and stable dynamics with very few parameters.
    """
    def __init__(self, input_dim: int, state_dim: int):
        super().__init__()
        self.in_proj = nn.Linear(input_dim, state_dim, bias=False)
        # per-channel decay (logit space) -> sigmoid -> (0,1)
        self.logit_a = nn.Parameter(torch.zeros(state_dim))
        self.norm = nn.LayerNorm(state_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, input_dim) -> returns (B, T, state_dim)"""
        x = self.in_proj(x)                 # (B, T, state_dim)
        x = self.norm(x)

        a = torch.sigmoid(self.logit_a).view(1, 1, -1)  # (1,1,state_dim)
        # scan over time (batch-first)
        B, T, D = x.shape
        s = torch.zeros((B, D), device=x.device, dtype=x.dtype)
        outs = []
        for t in range(T):
            s = a.squeeze(1) * s + (1.0 - a.squeeze(1)) * x[:, t, :]
            outs.append(s.unsqueeze(1))
        return torch.cat(outs, dim=1)

class Classifier(nn.Module):
    def __init__(self, hidden_size: int, num_classes: int, max_seq_len: int, gpt_model_name: str, compression_ratio: int):
        super(Classifier, self).__init__()
        self.gpt2model = GPT2Model.from_pretrained(gpt_model_name)

        # Replace LSTM with a lightweight SSM-style compressor (diagonal state space)
        self.ssm = DiagonalSSMCompressor(input_dim=768, state_dim=compression_ratio)

        # Keep the original head shape: 7 segments concatenated
        self.fc1 = nn.Linear(compression_ratio * 7, num_classes)

    def forward(self, input_id, mask):
        input_ids = torch.split(input_id, 1, dim=1)
        masks = torch.split(mask, 1, dim=1)

        concatenated_sub_tensors = []
        for sub_input_id, sub_mask in zip(input_ids, masks):
            sub_input_id = sub_input_id.squeeze(1)

            gpt_out, _ = self.gpt2model(input_ids=sub_input_id, attention_mask=sub_mask, return_dict=False)

            ssm_out = self.ssm(gpt_out)                 # (B, T, compression_ratio)
            concatenated_sub_tensors.append(ssm_out[:, -1, :])  # last state as segment summary

        result = torch.cat(concatenated_sub_tensors, dim=1)
        linear_output = self.fc1(result)
        return linear_output
