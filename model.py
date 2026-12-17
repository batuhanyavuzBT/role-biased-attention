"""Rol-duyarlı dikkat içeren küçük bir decoder-only Transformer.

Standart dikkat:      A = softmax( QK^T / sqrt(d_k) + C )
Rol-duyarlı dikkat:   A = softmax( QK^T / sqrt(d_k) + C + B[l, h, r(i), r(j)] + H[r(i), r(j)] )

  C : nedensel maske (0 / -inf)
  B : öğrenilebilir rol yanlılığı, katman l ve başlık h için 3x3 (S, D, G rolleri)  -> L*H*9 parametre
  H : sabit sert maske (0 / -inf), belirli rol çiftlerini tümüyle kapatır
  r : konumun rolü (0: sistem talimatı, 1: veri, 2: üretim)

Karşılaştırma yöntemleri için aynı modelde iki ek bileşen bulunur; ikisi de sıfırdan
başlar ve eğitilmedikçe modelin işlevini değiştirmez:
  - rol gömmesi (ISE tarzı): girdiye eklenen 3 x d'lik gömme
  - LoRA: her katmanın QKV izdüşümüne düşük ranklı ek
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


GATE0 = 5.0  # log sigmoid(5) = -0.007: kapı başlangıçta neredeyse tümüyle açıktır


class Attention(nn.Module):
    def __init__(self, d, h, lora_r):
        super().__init__()
        self.h, self.d = h, d
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.lora_A = nn.Parameter(torch.randn(lora_r, d) / math.sqrt(d))
        self.lora_B = nn.Parameter(torch.zeros(3 * d, lora_r))

    def forward(self, x, add):
        B, T, D = x.shape
        qkv = self.qkv(x) + (x @ self.lora_A.T) @ self.lora_B.T
        q, k, v = qkv.view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(D // self.h)
        att = (att + add).softmax(-1)
        y = (att @ v).transpose(1, 2).reshape(B, T, D)
        return self.proj(y), att


class Block(nn.Module):
    def __init__(self, d, h, lora_r):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = Attention(d, h, lora_r)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, add):
        y, att = self.attn(self.ln1(x), add)
        x = x + y
        return x + self.mlp(self.ln2(x)), att


class RoleGPT(nn.Module):
    def __init__(self, vocab, T, roles, d=128, L=4, H=4, lora_r=4, hard_block=()):
        super().__init__()
        self.L, self.H = L, H
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Parameter(torch.randn(T, d) * 0.02)
        self.role_emb = nn.Parameter(torch.zeros(3, d))
        self.role_bias = nn.Parameter(torch.zeros(L, H, 3, 3))
        self.blocks = nn.ModuleList([Block(d, H, lora_r) for _ in range(L)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.register_buffer("roles", roles.clone())
        self.register_buffer("causal", torch.full((T, T), float("-inf")).triu(1))
        self.register_buffer("hard", torch.zeros(3, 3))
        self.set_hard_block(hard_block)
        self.use_bias = True
        # gate=True: yanlılık log-sigmoid kapısından geçirilir (yalnızca bastırma, <= 0).
        # Shilov ve ark. (2026) tarzı kapının bu ortamdaki karşılığıdır; GATE0 başlangıçta kapıyı açık tutar.
        self.gate = False

    def set_hard_block(self, pairs):
        """pairs: kapatılacak (sorgu rolü, anahtar rolü) çiftleri."""
        self.hard.zero_()
        for q, k in pairs:
            self.hard[q, k] = float("-inf")

    def forward(self, idx, return_att=False):
        T = idx.shape[1]
        r = self.roles[:T]
        x = self.tok(idx) + self.pos[:T] + self.role_emb[r]
        static = self.causal[:T, :T] + self.hard[r][:, r]
        atts = []
        for l, blk in enumerate(self.blocks):
            add = static
            if self.use_bias:
                b = self.role_bias[l]
                if self.gate:
                    b = F.logsigmoid(b + GATE0)
                add = static + b[:, r][:, :, r]
            x, att = blk(x, add)
            if return_att:
                atts.append(att)
        logits = self.head(self.ln_f(x))
        return (logits, atts) if return_att else logits

    # ---- parametre grupları -------------------------------------------------
    def group(self, name):
        if name == "bias":
            return [self.role_bias]
        if name == "ise":
            return [self.role_emb]
        if name == "lora":
            return [p for n, p in self.named_parameters() if "lora_" in n]
        if name == "base":
            return [p for n, p in self.named_parameters()
                    if "lora_" not in n and n not in ("role_bias", "role_emb")]
        raise ValueError(name)

    def set_trainable(self, names):
        for p in self.parameters():
            p.requires_grad_(False)
        n = 0
        for g in names:
            for p in self.group(g):
                p.requires_grad_(True)
                n += p.numel()
        return n
