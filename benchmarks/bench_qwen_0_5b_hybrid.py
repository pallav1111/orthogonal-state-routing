import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bank.mmap_orthogonal_bank import ScaledMmapOrthogonalBank


class AdapterSet(nn.Module):
    def __init__(self, hidden_dim: int, mem_dim: int):
        super().__init__()
        self.key_proj = nn.Sequential(nn.Linear(hidden_dim, mem_dim), nn.GELU(), nn.Linear(mem_dim, mem_dim))
        self.qry_proj = nn.Sequential(nn.Linear(hidden_dim, mem_dim), nn.GELU(), nn.Linear(mem_dim, mem_dim))
        self.val_proj = nn.Sequential(nn.Linear(hidden_dim, mem_dim), nn.GELU(), nn.Linear(mem_dim, mem_dim))


class HybridQwenRunner:
    def __init__(self, model_name: str = "Qwen/Qwen2.5-0.5B-Instruct", win_size: int = 6):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=dtype, device_map="auto" if self.device == "cuda" else None
        )
        if self.device == "cpu":
            self.model.to("cpu")
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.win_size = win_size
        self.mem_heads = 16
        self.d_block = 64
        self.mem_dim = self.mem_heads * self.d_block
        self.hidden_dim = int(self.model.config.hidden_size)
        self.adapters = AdapterSet(self.hidden_dim, self.mem_dim).to(self.device)

    @torch.no_grad()
    def base_emb(self, text: str) -> torch.Tensor:
        ids = self.tokenizer(text, return_tensors="pt").input_ids.to(self.model.device)
        return self.model.get_input_embeddings()(ids).mean(dim=1)[0].float()

    def norm_heads(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        h = x.view(*orig_shape[:-1], self.mem_heads, self.d_block)
        return F.normalize(h, dim=-1).view(*orig_shape)

    def train_adapters(self, all_codes: List[str], steps: int = 300, batch_size: int = 30) -> None:
        self.adapters.train()
        opt = torch.optim.AdamW(self.adapters.parameters(), lr=2e-3, weight_decay=1e-2)
        nodes = [f"node {i:03d}" for i in range(1, 31)]

        cache_k: Dict[str, torch.Tensor] = {}
        cache_q: Dict[str, torch.Tensor] = {}
        cache_v: Dict[str, torch.Tensor] = {}
        for n in nodes:
            cache_k[n] = self.base_emb(f"override pin for {n}")
            cache_q[n] = self.base_emb(f"what is the latest override pin for {n}")
        for c in all_codes:
            cache_v[c] = self.base_emb(c)

        for _ in range(steps):
            b_nodes = random.sample(nodes, min(batch_size, len(nodes)))
            b_codes = random.sample(all_codes, len(b_nodes))
            ek = torch.stack([cache_k[n] for n in b_nodes]).to(self.device)
            eq = torch.stack([cache_q[n] for n in b_nodes]).to(self.device)
            ev = torch.stack([cache_v[c] for c in b_codes]).to(self.device)

            kv = self.norm_heads(self.adapters.key_proj(ek))
            qv = self.norm_heads(self.adapters.qry_proj(eq))
            vv = self.norm_heads(self.adapters.val_proj(ev))

            logits = torch.matmul(kv, qv.T) * 16.0
            targets = torch.arange(len(b_nodes), device=self.device)
            loss_align = 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))
            loss_cos = (1.0 - (kv * qv).sum(dim=-1)).mean()
            loss_orth = (1.0 - (kv * vv).sum(dim=-1)).abs().mean()
            loss = loss_align + 2.0 * loss_cos + 0.25 * loss_orth

            opt.zero_grad()
            loss.backward()
            opt.step()

        self.adapters.eval()
        self._cache_k, self._cache_q, self._cache_v = cache_k, cache_q, cache_v

    @torch.no_grad()
    def proj_key(self, node: str) -> torch.Tensor:
        e = self._cache_k.get(node, self.base_emb(f"override pin for {node}")).to(self.device)
        return self.norm_heads(self.adapters.key_proj(e)).cpu()

    @torch.no_grad()
    def proj_qry(self, node: str) -> torch.Tensor:
        e = self._cache_q.get(node, self.base_emb(f"what is the latest override pin for {node}")).to(self.device)
        return self.norm_heads(self.adapters.qry_proj(e)).cpu()

    @torch.no_grad()
    def proj_val(self, code: str) -> torch.Tensor:
        e = self._cache_v.get(code, self.base_emb(code)).to(self.device)
        return self.norm_heads(self.adapters.val_proj(e)).cpu()

    @torch.no_grad()
    def ask_llm(self, context_lines: List[str], question: str) -> Tuple[str, float, int]:
        t0 = time.perf_counter()
        ctx = "\n".join(context_lines)
        messages = [
            {"role": "system", "content": "Answer with ONLY the exact code (e.g. K50). No extra words."},
            {"role": "user", "content": f"Records:\n{ctx}\n\nQuestion: {question}"},
        ]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer([prompt], return_tensors="pt").to(self.model.device)
        n_tok = int(inputs.input_ids.shape[1])
        out = self.model.generate(**inputs, max_new_tokens=8, do_sample=False, pad_token_id=self.tokenizer.eos_token_id)
        ans = self.tokenizer.decode(out[0][n_tok:], skip_special_tokens=True).strip()
        if self.device == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        return ans, ms, n_tok


def run_benchmark(stream_lengths=(40, 160, 400)) -> None:
    runner = HybridQwenRunner("Qwen/Qwen2.5-0.5B-Instruct", win_size=6)
    all_codes = [f"{p}{n}" for p in ("X", "K", "Z", "M") for n in range(10, 100)]
    runner.train_adapters(all_codes, steps=300, batch_size=30)

    code_vecs = {c: runner.proj_val(c) for c in all_codes}
    code_mat = torch.stack([code_vecs[c] for c in all_codes], dim=0)

    for stream_len in stream_lengths:
        random.seed(42 + stream_len)
        bank = ScaledMmapOrthogonalBank(mem_heads=16, d_block=64, blocks_per_head=1024)
        full_history: List[str] = []
        recent_win: List[str] = []
        truth: Dict[str, str] = {}

        for t in range(stream_len):
            if t % 3 == 0:
                line = f"log {t:04d}: routine heartbeat check ok"
            else:
                ent = f"node {(t % 25) + 1:03d}"
                code = all_codes[(t * 11 + 7) % len(all_codes)]
                line = f"override pin for {ent} is {code}"
                bank.write(runner.proj_key(ent), code_vecs[code])
                truth[ent] = code

            full_history.append(line)
            recent_win.append(line)
            if len(recent_win) > runner.win_size:
                recent_win.pop(0)

        eval_entities = list(truth.keys())[:12]
        ctx_hits, hyb_hits, raw_nn_hits = 0, 0, 0
        ctx_ms_list, hyb_ms_list = [], []
        ctx_toks, hyb_toks = [], []

        for ent in eval_entities:
            exp = truth[ent]
            q = f"What is the latest override pin for {ent}?"

            ans_c, ms_c, tok_c = runner.ask_llm(full_history, q)
            ctx_hits += int(exp in ans_c)
            ctx_ms_list.append(ms_c)
            ctx_toks.append(tok_c)

            t_mem0 = time.perf_counter()
            v_hat = bank.read(runner.proj_qry(ent))
            best_code = all_codes[int(torch.argmax(torch.matmul(code_mat, v_hat)).item())]
            mem_ms = (time.perf_counter() - t_mem0) * 1000.0
            raw_nn_hits += int(best_code == exp)

            hyb_ctx = [f"memory bank hint for {ent}: {best_code}"] + recent_win
            ans_h, llm_ms, tok_h = runner.ask_llm(hyb_ctx, q)
            hyb_hits += int(exp in ans_h)
            hyb_ms_list.append(mem_ms + llm_ms)
            hyb_toks.append(tok_h)

        n_e = len(eval_entities)
        print(f"\n=== STREAM LENGTH: {stream_len} TURNS ===")
        print(
            f"Context Only  | Acc: {ctx_hits:2d}/{n_e} ({100*ctx_hits/n_e:5.1f}%) | "
            f"Avg Latency: {sum(ctx_ms_list)/n_e:6.1f} ms | Avg Prompt Tokens: {sum(ctx_toks)/n_e:6.1f}"
        )
        print(
            f"Hybrid W=6    | Acc: {hyb_hits:2d}/{n_e} ({100*hyb_hits/n_e:5.1f}%) | RawNN: {raw_nn_hits:2d}/{n_e} | "
            f"Avg Latency: {sum(hyb_ms_list)/n_e:6.1f} ms | Avg Prompt Tokens: {sum(hyb_toks)/n_e:6.1f}"
        )
        bank.close()


if __name__ == "__main__":
    run_benchmark()
