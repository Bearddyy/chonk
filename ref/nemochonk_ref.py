#!/usr/bin/env python3
"""Independent CPU reference for Mistral 5 Nano (NemoChonk Nano 95B-A7B), text only.

Written from Mistral's vLLM reference (Mistral5-NemoChonk-Preview @ 16916ca,
vllm/models/mistral/mistral_large5/nvidia) and params.json, not from any GPU port.

Weights are read from the consolidated safetensors one block at a time (memory-mapped), so a
forward pass needs only one block's dense weights and the experts it routes to in RAM.

Precision modes:
  mistral  mirror Mistral's stack: MXFP8 weights (BF16 + qscale_weight) with dynamic MXFP8
           activations, MXFP4 experts with MXFP8 activations, BF16 elsewhere, FP8 DSA KV cache,
           FP8 indexer. BF16 rounding at the same points.
  hi       same weights, but no activation / KV / indexer quantisation (a high-precision bracket).

Every linear is a BF16 x BF16 matmul with FP32 accumulation: dequantised MXFP8 and MXFP4 values are
exact in BF16, and so are fake-quantised MXFP8 activations.

Usage:
  nemochonk_ref.py --weights DIR --tokens 1,2,3 | --text "..." | --chat "user message"
                   [--mode mistral|hi] [--gen N] [--out DIR] [--dump]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F
from safetensors import safe_open

torch.set_grad_enabled(False)
BF16 = torch.bfloat16
F32 = torch.float32
FP8 = torch.float8_e4m3fn


# --------------------------------------------------------------------------------------------
# Weights


class Weights:
    def __init__(self, root: str):
        self.root = root
        idx = json.load(open(os.path.join(root, "consolidated.safetensors.index.json")))
        self.map = idx["weight_map"]
        self.files: dict[str, object] = {}

    def has(self, name: str) -> bool:
        return name in self.map

    def raw(self, name: str) -> torch.Tensor:
        f = self.map[name]
        if f not in self.files:
            self.files[f] = safe_open(os.path.join(self.root, f), framework="pt")
        return self.files[f].get_tensor(name)

    def bf16(self, name: str) -> torch.Tensor:
        return self.raw(name).to(BF16)

    def f32(self, name: str) -> torch.Tensor:
        return self.raw(name).to(F32)

    def linear(self, prefix: str) -> tuple[torch.Tensor, bool]:
        """BF16 weight of a linear and whether the reference runs it as MXFP8.

        With a qscale_weight the reference quantises w / scale to E4M3 (scales are powers of two)
        and serves MXFP8: return the dequantised weight, which is exact in BF16.
        """
        w = self.bf16(prefix + ".weight")
        qs = prefix + ".qscale_weight"
        if not self.has(qs):
            return w, False
        scale = self.f32(qs)  # [rows, cols/32] for block 1x32
        m, n = scale.shape
        bm, bn = w.shape[0] // m, w.shape[1] // n
        s = scale.view(m, 1, n, 1)
        q = (w.float().view(m, bm, n, bn) / s).clamp(-448.0, 448.0).to(FP8)
        dq = (q.float() * s).reshape(w.shape).to(BF16)
        return dq, True


E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=F32)


def dequant_mxfp4(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """packed u8 [rows, cols/2] (element 2i low nibble), scale u8 E8M0 [rows, cols/32] -> BF16."""
    rows = packed.shape[0]
    lo = (packed & 0x0F).long()
    hi = (packed >> 4).long()
    codes = torch.stack((lo, hi), dim=-1).reshape(rows, -1)
    vals = E2M1[codes]
    exp = scale.to(torch.int32) - 127
    s = torch.pow(2.0, exp.to(F32)).repeat_interleave(32, dim=1)
    return (vals * s).to(BF16)


# --------------------------------------------------------------------------------------------
# Quantisers (Mistral's)


def _f32_bits(x: torch.Tensor) -> torch.Tensor:
    return x.to(F32).contiguous().view(torch.int32)


def mxfp8_fake(x: torch.Tensor) -> torch.Tensor:
    """Dynamic MXFP8 (E4M3 + UE8M0 per 32 along the last dim), as wide_residual._rms_norm_store.

    scale exponent = exponent of amax/448 rounded up (round_up unless the mantissa is zero),
    values = RTNE E4M3 of x * 2^(127 - e8m0), clamped to +-448. Returns the dequantised BF16.
    """
    shp = x.shape
    y = x.to(F32).reshape(-1, 32)
    bits = _f32_bits(y.abs().amax(dim=1) * (1.0 / 448.0))
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    round_up = (mantissa != 0) & ((exponent != 0) | (mantissa > 0x400000))
    e8m0 = torch.clamp(exponent + round_up.to(torch.int32), max=254)
    inv = torch.where(e8m0 == 0, torch.zeros_like(e8m0, dtype=F32),
                      ((254 - e8m0) << 23).view(F32))
    q = torch.clamp(y * inv[:, None], -448.0, 448.0).to(FP8).to(F32)
    scale = (e8m0 << 23).view(F32)  # 2^(e8m0-127); e8m0 == 0 gives 0 (denormal 2^-127 ~ 0)
    return (q * scale[:, None]).reshape(shp).to(BF16)


def pow2_ceil_scale(amax: torch.Tensor) -> torch.Tensor:
    """fp8 KV cache scale: amax/448 rounded up to a power of two (sparse_mqa_fp8_cache)."""
    s = (amax / 448.0).to(F32)
    b = (s.contiguous().view(torch.int32) + 0x7FFFFF) & 0x7F800000
    return b.view(F32)


def fp8_kv_fake(x: torch.Tensor, group: int = 128) -> torch.Tensor:
    shp = x.shape
    y = x.to(F32).reshape(-1, group)
    scale = pow2_ceil_scale(y.abs().amax(dim=1))
    inv = torch.where(scale == 0, torch.zeros_like(scale), 1.0 / scale)
    q = torch.clamp(y * inv[:, None], -448.0, 448.0).to(FP8).to(F32)
    return (q * scale[:, None]).reshape(shp).to(BF16)


def ue8m0_group_quant(x: torch.Tensor, group: int, amax_floor: float) -> tuple[torch.Tensor, torch.Tensor]:
    """per_token_group_quant_fp8(use_ue8m0=True): scale = 2^ceil(log2(amax/448)); returns (q f32, scale)."""
    y = x.to(F32).reshape(-1, group)
    amax = y.abs().amax(dim=1).clamp_min(amax_floor)
    scale = torch.pow(2.0, torch.ceil(torch.log2(amax / 448.0)))
    q = torch.clamp(y / scale[:, None], -448.0, 448.0).to(FP8).to(F32)
    return q.reshape(x.shape), scale.reshape(x.shape[:-1] + (x.shape[-1] // group,))


# --------------------------------------------------------------------------------------------
# Small ops


def mm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """BF16 linear with FP32 accumulation, BF16 out."""
    return torch.matmul(x.to(BF16), w.t())


def rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    x = x.to(F32)
    var = x.pow(2).mean(dim=-1, keepdim=True)
    return (x * torch.rsqrt(var + eps) * w.to(F32)).to(BF16)


def layer_norm(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float) -> torch.Tensor:
    return F.layer_norm(x.to(F32), (x.shape[-1],), w.to(F32), b.to(F32), eps).to(BF16)


def relu2_dense(x: torch.Tensor, clamp: float) -> torch.Tensor:
    c = clamp * torch.tanh(x.to(F32) / clamp)
    return torch.relu(c).square().to(BF16)


def relu2_expert(x: torch.Tensor, clamp: float) -> torch.Tensor:
    c = (clamp * torch.tanh(x.to(F32) / clamp)).to(BF16)
    return torch.relu(c).square()


def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x = x.to(F32)
    return (x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)).to(BF16)


# --------------------------------------------------------------------------------------------
# Model


class Config:
    def __init__(self, p: dict):
        self.p = p
        self.dim = p["dim"]
        self.eps = p["norm_eps"]
        self.pattern = p["hybrid_layer_pattern"]
        self.vocab = p["vocab_size"]
        moe = p["moe"]
        self.n_experts = moe["num_experts"]
        self.topk = moe["num_experts_per_tok"]
        self.routed_scale = moe["routed_scale"]
        self.latent = moe["expert_latent_dim"]
        self.clamp = p["squared_relu_tanh_clamp_scale"]
        g = p["gdp"]
        self.gh, self.gk, self.gv = g["n_qk_heads"], g["qk_head_dim"], g["v_head_dim"]
        self.nhh = g["num_householder"]
        self.conv = g["conv_kernel_size"]
        self.n_heads, self.head_dim = p["n_heads"], p["head_dim"]
        d = p["dsa"]
        self.idx_heads, self.idx_dim, self.idx_topk = d["n_heads"], d["head_dim"], d["topk"]
        self.idx_eps = d["norm_eps"]
        wr = p["residual"]["wide_residual"]
        self.streams = wr["num_residuals"]
        self.max_forget = wr["retention"]["max_forget"]
        # blocks: (mixer sublayer index, mixer kind, ffn sublayer index or None, ffn kind)
        self.blocks = []
        for i, c in enumerate(self.pattern):
            if c in "M*":
                self.blocks.append([i, c, None, None])
            else:
                assert self.blocks and self.blocks[-1][2] is None
                self.blocks[-1][2] = i
                self.blocks[-1][3] = c


class State:
    """Per-sequence state: GDP conv tails and recurrent states, DSA KV and indexer keys."""

    def __init__(self):
        self.pos = 0
        self.conv: dict[int, torch.Tensor] = {}
        self.ssm: dict[int, torch.Tensor] = {}
        self.k: dict[int, torch.Tensor] = {}
        self.v: dict[int, torch.Tensor] = {}
        self.ik: dict[int, torch.Tensor] = {}       # indexer keys, dequantised f32 [T,128]


class Model:
    def __init__(self, root: str, mode: str = "mistral"):
        self.w = Weights(root)
        self.cfg = Config(json.load(open(os.path.join(root, "params.json"))))
        self.mode = mode
        self.q = mode == "mistral"
        self.stats = {}

    # ---- wide residual

    def logits_of(self, name: str) -> torch.Tensor:
        return self.w.f32(name)

    def read(self, S: torch.Tensor, read_logit: str, norm: str) -> torch.Tensor:
        """S [T, streams, H] BF16 -> normed BF16 [T, H] (fused_wide_read_rms_norm)."""
        f = torch.sigmoid(self.logits_of(read_logit)).to(BF16).to(F32)
        mix = (S.to(F32) * f[None, :, None]).sum(dim=1)
        return rms(mix.to(BF16), self.w.bf16(norm), self.cfg.eps)

    def write(self, S: torch.Tensor, update: torch.Tensor, prefix: str,
              extra: torch.Tensor | None = None) -> torch.Tensor:
        u = update.to(F32)
        if extra is not None:
            u = u + extra.to(F32)
        write = torch.sigmoid(self.logits_of(prefix + ".write_logit")) * 2.0
        ret = 1.0 - self.cfg.max_forget * torch.sigmoid(-self.logits_of(prefix + ".discount.retention_logit"))
        new = S.to(F32) * ret[None, :, None] + u[:, None, :] * write[None, :, None]
        return new.to(BF16)

    # ---- linears

    def lin(self, x: torch.Tensor, prefix: str) -> torch.Tensor:
        w, mx = self.w.linear(prefix)
        if mx and self.q:
            x = mxfp8_fake(x)
        return mm(x, w)

    def lin_cat(self, x: torch.Tensor, prefixes: list[str]) -> torch.Tensor:
        return torch.cat([self.lin(x, p) for p in prefixes], dim=-1)

    # ---- GDP

    def gdp(self, a: torch.Tensor, n: int, st: State) -> torch.Tensor:
        c = self.cfg
        P = f"layers.{n}.attention"
        T = a.shape[0]
        q = mm(a, self.w.bf16(P + ".wq.weight"))
        k = mm(a, self.w.bf16(P + ".wk.weight"))
        v = mm(a, self.w.bf16(P + ".wv.weight"))
        z = mm(a, self.w.bf16(P + ".wo_gate.weight"))
        decay = mm(a, self.w.bf16(P + ".w_decay.weight"))
        beta_l = mm(a, self.w.bf16(P + ".w_beta.weight"))
        x = torch.cat([q, k, v], dim=-1)                      # [T, 16896] BF16
        cw = torch.cat([self.w.bf16(P + ".q_conv1d.weight"), self.w.bf16(P + ".k_conv1d.weight"),
                        self.w.bf16(P + ".v_conv1d.weight")], dim=0).to(F32)   # [C, 4]
        tail = st.conv.get(n)
        if tail is None:
            tail = torch.zeros(c.conv - 1, x.shape[1], dtype=BF16)
        xs = torch.cat([tail, x], dim=0).to(F32)              # [3+T, C]
        y = torch.zeros(T, x.shape[1], dtype=F32)
        for j in range(c.conv):
            y += xs[j:j + T] * cw[:, j][None, :]
        st.conv[n] = xs[-(c.conv - 1):].to(BF16)
        y = F.silu(y).to(BF16)
        qd, kd = c.gh * c.gk, c.gh * c.nhh * c.gk
        qh = l2norm(y[:, :qd].reshape(T, c.gh, c.gk)).to(F32) * (c.gk ** -0.5)
        kh = l2norm(y[:, qd:qd + kd].reshape(T, c.gh, c.nhh, c.gk)).to(F32)
        vh = y[:, qd + kd:].reshape(T, c.gh, c.nhh, c.gv).to(F32)
        A = self.w.f32(P + ".decay.A_log")
        dtb = self.w.f32(P + ".decay.dt_bias")
        g = -torch.exp(A)[None, :] * F.softplus(decay.to(F32) + dtb[None, :])      # [T, H]
        beta = torch.sigmoid(beta_l.to(F32)).reshape(T, c.gh, c.nhh)
        S = st.ssm.get(n)
        if S is None:
            S = torch.zeros(c.gh, c.gv, c.gk, dtype=F32)
        out = torch.empty(T, c.gh, c.gv, dtype=F32)
        for t in range(T):
            S = S * torch.exp(g[t])[:, None, None]
            for j in range(c.nhh):
                kj = kh[t, :, j]                               # [H, K]
                pred = torch.einsum("hvk,hk->hv", S, kj)
                S = S + (beta[t, :, j, None] * (vh[t, :, j] - pred))[:, :, None] * kj[:, None, :]
            out[t] = torch.einsum("hvk,hk->hv", S, qh[t])
        st.ssm[n] = S
        o = out.to(BF16).to(F32) * F.silu(z.to(F32)).reshape(T, c.gh, c.gv)
        o = o * torch.rsqrt(o.pow(2).mean(dim=-1, keepdim=True) + c.eps)
        o = (o.reshape(T, -1) * self.w.f32(P + ".o_norm.weight")[None, :]).to(BF16)
        return mm(o, self.w.bf16(P + ".wo.weight"))

    # ---- DSA

    def dsa(self, a: torch.Tensor, n: int, st: State, dump: dict | None) -> torch.Tensor:
        c = self.cfg
        P = f"layers.{n}.attention"
        T = a.shape[0]
        q = self.lin(a, P + ".wq").reshape(T, c.n_heads, c.head_dim)
        k = self.lin(a, P + ".wk")
        v = self.lin(a, P + ".wv")
        if self.q:
            k, v = fp8_kv_fake(k), fp8_kv_fake(v)
        K = torch.cat([st.k[n], k]) if n in st.k else k
        V = torch.cat([st.v[n], v]) if n in st.v else v
        st.k[n], st.v[n] = K, V
        # indexer
        I = P + ".indexer"
        qi = self.lin(layer_norm(a, self.w.bf16(I + ".q_input_norm.weight"), self.w.bf16(I + ".q_input_norm.bias"),
                                 c.idx_eps), I + ".wq_b").reshape(T, c.idx_heads, c.idx_dim)
        ki = mm(a, self.w.bf16(I + ".wk.weight"))
        wts = mm(a, self.w.bf16(I + ".weights_proj.weight")).to(F32)
        ki = layer_norm(ki, self.w.bf16(I + ".k_norm.weight"), self.w.bf16(I + ".k_norm.bias"), c.idx_eps)
        wscale = c.idx_dim ** -0.5 * c.idx_heads ** -0.5
        if self.q:
            q8, qs = ue8m0_group_quant(qi, c.idx_dim, 1e-10)            # qs [T, H, 1]
            k8, ks = ue8m0_group_quant(ki, c.idx_dim, 1e-10)
            kdq = k8 * ks
            wts = wts * qs[..., 0] * wscale
            qf = q8
        else:
            kdq = ki.to(F32)
            wts = wts * wscale
            qf = qi.to(F32)
        IK = torch.cat([st.ik[n], kdq]) if n in st.ik else kdq
        st.ik[n] = IK
        L = K.shape[0]
        pos0 = L - T
        out = torch.empty(T, c.n_heads, c.head_dim, dtype=F32)
        Kf, Vf = K.to(F32), V.to(F32)
        sel_info = []
        for t in range(T):
            ctx = pos0 + t + 1
            if ctx > c.idx_topk:
                score = torch.relu(torch.einsum("hd,nd->hn", qf[t], IK[:ctx])) * wts[t][:, None]
                score = score.sum(dim=0)
                sel = torch.topk(score, c.idx_topk).indices
                sel_info.append(sel)
            else:
                sel = torch.arange(ctx)
            s = torch.einsum("hd,nd->hn", q[t].to(F32), Kf[sel]) * (c.head_dim ** -0.5)
            p = torch.softmax(s, dim=-1)
            out[t] = p @ Vf[sel]
        if dump is not None and sel_info:
            dump[f"dsa{n}_sel_last"] = sel_info[-1]
        o = out.to(BF16).reshape(T, -1)
        return self.lin(o, P + ".wo")

    # ---- FFNs

    def dense(self, f: torch.Tensor, prefix: str) -> torch.Tensor:
        h = relu2_dense(self.lin(f, prefix + ".w1"), self.cfg.clamp)
        return self.lin(h, prefix + ".w2")

    def moe(self, r: torch.Tensor, f: torch.Tensor, n: int, dump: dict | None) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.cfg
        P = f"layers.{n}"
        T = r.shape[0]
        logits = r.to(F32) @ self.w.f32(P + ".gate.weight").t()            # fp32 compute
        score = torch.sigmoid(logits)
        keys = score + self.w.f32(P + ".router_biases")[None, :]
        ids = torch.topk(keys, c.topk, dim=-1).indices
        wts = score.gather(1, ids)
        wts = wts / wts.sum(dim=-1, keepdim=True) * c.routed_scale
        z = mm(r, self.w.bf16(P + ".routed_expert_down_proj.weight"))      # [T, 768]
        zq = mxfp8_fake(z) if self.q else z
        y = torch.zeros(T, c.latent, dtype=F32)
        cache = {}
        for e in torch.unique(ids).tolist():
            E = f"{P}.experts.{e}"
            w1 = dequant_mxfp4(self.w.raw(E + ".w1.weight"), self.w.raw(E + ".w1.weight_scale"))
            w2 = dequant_mxfp4(self.w.raw(E + ".w2.weight"), self.w.raw(E + ".w2.weight_scale"))
            rows, slots = (ids == e).nonzero(as_tuple=True)
            h = relu2_expert(mm(zq[rows], w1), c.clamp)
            if self.q:
                h = mxfp8_fake(h)
            ye = mm(h, w2).to(F32)
            y.index_add_(0, rows, ye * wts[rows, slots][:, None])
        y = rms(y.to(BF16), self.w.bf16(P + ".routed_expert_norm.weight"), c.eps)
        routed = mm(y, self.w.bf16(P + ".routed_expert_up_proj.weight"))
        shared = self.dense(f, P + ".shared_experts")
        if dump is not None:
            dump[f"moe{n}_ids"] = ids
            dump[f"moe{n}_w"] = wts
            dump[f"moe{n}_logits"] = logits
        return routed, shared

    # ---- forward

    def forward(self, tokens: list[int], st: State, dump_dir: str | None = None,
                verbose: bool = False) -> torch.Tensor:
        """Run a chunk of tokens through the model; returns FP32 logits [T, vocab]."""
        c = self.cfg
        ids = torch.tensor(tokens)
        emb = self.w.raw("tok_embeddings.weight")[ids].to(BF16)
        S = emb[:, None, :].repeat(1, c.streams, 1)
        T = len(tokens)
        for b, (mi, mk, fi, fk) in enumerate(c.blocks):
            t0 = time.time()
            if fk is not None and not self.w.has(f"layers.{fi}.ffn_norm.weight"):
                fi = mi  # the checkpoint stores 'E' FFN tensors under the mixer's sublayer index
            dump = {} if dump_dir else None
            a = self.read(S, f"layers.{mi}.attention_connection.reader.read_logit", f"layers.{mi}.attention_norm.weight")
            r = None
            if fk == "E":
                r = self.read(S, f"layers.{fi}.shortcut_moe_reader.read_logit", f"layers.{fi}.shortcut_moe_pre_norm.weight")
            m = self.gdp(a, mi, st) if mk == "M" else self.dsa(a, mi, st, dump)
            S = self.write(S, m, f"layers.{mi}.attention_connection.writer")
            if fk is not None:
                f = self.read(S, f"layers.{fi}.ffn_connection.reader.read_logit", f"layers.{fi}.ffn_norm.weight")
                if fk == "E":
                    routed, shared = self.moe(r, f, fi, dump)
                    S = self.write(S, routed, f"layers.{fi}.ffn_connection.writer", extra=shared)
                else:
                    u = self.dense(f, f"layers.{fi}.ffn.ffn")
                    S = self.write(S, u, f"layers.{fi}.ffn_connection.writer")
            if dump is not None:
                dump.update(mixer_in=a, mixer_out=m, streams=S)
                if r is not None:
                    dump["shortcut_in"] = r
                torch.save(dump, os.path.join(dump_dir, f"blk{b:02d}_pos{st.pos}.pt"))
            if verbose:
                print(f"  block {b:2d} {mk}{fk or ' '} {time.time() - t0:6.2f}s", file=sys.stderr, flush=True)
        h = self.read(S, "wide_residual_readout.read_logit", "norm.weight")
        st.pos += T
        self.last_hidden = h
        return h.to(F32) @ self.w.f32("output.weight").t()


# --------------------------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tokens")
    ap.add_argument("--tokens-file", help="comma-separated ids")
    ap.add_argument("--max-tokens", type=int, default=0, help="truncate the prompt")
    ap.add_argument("--save-logits", help="write every prompt position's logits as f16 [T][vocab]")
    ap.add_argument("--chat")
    ap.add_argument("--chat-file")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--mode", default="mistral", choices=["mistral", "hi"])
    ap.add_argument("--gen", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dump", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)
    if args.chat_file:
        args.chat = open(args.chat_file).read()
    if args.tokens_file:
        tokens = [int(t) for t in open(args.tokens_file).read().replace("\n", "").split(",") if t.strip()]
    elif args.tokens:
        tokens = [int(x) for x in args.tokens.split(",")]
    else:
        from mistral_common.protocol.instruct.request import ChatCompletionRequest
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
        tok = MistralTokenizer.from_file(os.path.join(args.weights, "tekken.json"))
        req = ChatCompletionRequest.from_openai(messages=[{"role": "user", "content": args.chat}],
                                                reasoning_effort=args.effort)
        tokens = tok.encode_chat_completion(req).tokens
    if args.max_tokens:
        tokens = tokens[:args.max_tokens]
    model = Model(args.weights, args.mode)
    st = State()
    t0 = time.time()
    logits = model.forward(tokens, st, args.out if args.dump else None, verbose=True)
    print(f"prefill {len(tokens)} tokens: {time.time() - t0:.1f}s", file=sys.stderr)
    if args.save_logits:
        logits.to(torch.float16).numpy().tofile(args.save_logits)
    top = torch.topk(logits, 20, dim=-1)
    result = {"mode": args.mode, "prompt": tokens, "prompt_top_ids": top.indices, "prompt_top_vals": top.values,
              "last_logits": logits[-1].clone(), "last_hidden": model.last_hidden[-1].clone(), "gen": [],
              "gen_top_ids": [], "gen_top_vals": []}
    nxt = int(logits[-1].argmax())
    for i in range(args.gen):
        result["gen"].append(nxt)
        t1 = time.time()
        lg = model.forward([nxt], st, args.out if args.dump else None)[-1]
        tp = torch.topk(lg, 20)
        result["gen_top_ids"].append(tp.indices)
        result["gen_top_vals"].append(tp.values)
        print(f"gen {i}: token {nxt} ({time.time() - t1:.1f}s)", file=sys.stderr, flush=True)
        nxt = int(lg.argmax())
        if nxt == 2:
            result["gen"].append(nxt)
            break
    torch.save(result, os.path.join(args.out, "result.pt"))
    print(json.dumps({"prompt_len": len(tokens), "gen": result["gen"]}))


if __name__ == "__main__":
    main()
