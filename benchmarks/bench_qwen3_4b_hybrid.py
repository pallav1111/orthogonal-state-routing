import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bank.mmap_orthogonal_bank import ScaledMmapOrthogonalBank


class Qwen4BLongBenchmark:
    def __init__(self, model_name: str = "Qwen/Qwen3-4B-Instruct-2507", win_size: int = 6):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if (self.device == "cuda" and torch.cuda.is_bf16_supported()) else (
            torch.float16 if self.device == "cuda" else torch.float32
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=dtype, device_map="auto" if self.device == "cuda" else None
        )
        if self.device == "cpu":
            self.model.to("cpu")
        self.model.eval()
        self.win_size = win_size
        self.mem_heads, self.d_block = 16, 64
        self.mem_dim = self.mem_heads * self.d_block
        hidden_dim = int(self.model.config.hidden_size)

        gen = torch.Generator(device="cpu").manual_seed(99)
        proj, _ = torch.linalg.qr(torch.randn(max(hidden_dim, self.mem_dim), max(hidden_dim, self.mem_dim), generator=gen))
        self.k_proj = proj[:hidden_dim, :self.mem_dim].float()
        self.v_proj = proj[:hidden_dim, :self.mem_dim].roll(23, dims=0).float()

    @torch.no_grad()
    def embed(self, text: str, proj: torch.Tensor) -> torch.Tensor:
        ids = self.tokenizer(text, return_tensors="pt").input_ids.to(self.model.device)
        e = self.model.get_input_embeddings()(ids).mean(dim=1)[0].detach().cpu().float()
        v = torch.matmul(e, proj)
        return F.normalize(v.view(self.mem_heads, self.d_block), dim=-1).view(-1)

    @torch.no_grad()
    def generate_answer(self, context_lines: List[str], long_query: str) -> Tuple[str, float, int]:
        t0 = time.perf_counter()
        ctx = "\n".join(context_lines)
        messages = [
            {"role": "system", "content": "Reply with ONLY the exact latest 3-character code (e.g., K50). No other words."},
            {"role": "user", "content": f"System Log:\n{ctx}\n\nRequest:\n{long_query}"},
        ]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer([prompt], return_tensors="pt").to(self.model.device)
        n_tok = int(inputs.input_ids.shape[1])
        out = self.model.generate(
            **inputs, max_new_tokens=16, do_sample=False, pad_token_id=self.tokenizer.eos_token_id
        )
        ans = self.tokenizer.decode(out[0][n_tok:], skip_special_tokens=True).strip()
        if self.device == "cuda":
            torch.cuda.synchronize()
        return ans, (time.perf_counter() - t0) * 1000.0, n_tok


def extract_code(text: str) -> str:
    m = re.search(r"\b([XKZM]\d{2})\b", text.upper())
    return m.group(1) if m else text.strip()


def run_qwen4b_benchmark(stream_lengths=(250, 800)) -> None:
    ev = Qwen4BLongBenchmark("Qwen/Qwen3-4B-Instruct-2507", win_size=6)
    print(f"Loaded Qwen/Qwen3-4B-Instruct-2507 on {ev.device}")

    all_codes = [f"{p}{n}" for p in ("X", "K", "Z", "M") for n in range(10, 100)]
    code_vecs = {c: ev.embed(c, ev.v_proj) for c in all_codes}
    code_mat = torch.stack([code_vecs[c] for c in all_codes], dim=0)

    for stream_len in stream_lengths:
        random.seed(100 + stream_len)
        ortho_bank = ScaledMmapOrthogonalBank(mem_heads=16, d_block=64, blocks_per_head=1024)
        exact_kv_store: Dict[str, str] = {}
        full_history: List[str] = []
        recent_win: List[str] = []

        for t in range(stream_len):
            if t % 2 == 0:
                line = (
                    f"[turn {t:04d}] telemetry_daemon: cluster region-west latency=14.2ms "
                    f"disk_io=nominal queue_depth=3 status=HEALTHY"
                )
            else:
                ent = f"node {(t % 30) + 1:03d}"
                code = all_codes[(t * 17 + 5) % len(all_codes)]
                line = f"[turn {t:04d}] security_audit: updated override pin for {ent} -> {code}"
                ortho_bank.write(ev.embed(ent, ev.k_proj), code_vecs[code])
                exact_kv_store[ent] = code

            full_history.append(line)
            recent_win.append(line)
            if len(recent_win) > ev.win_size:
                recent_win.pop(0)

        eval_nodes = list(exact_kv_store.keys())[:8]
        res = {"ctx": [0, 0.0, 0], "ortho": [0, 0.0, 0], "exact_kv": [0, 0.0, 0]}

        for idx, ent in enumerate(eval_nodes):
            exp = exact_kv_store[ent]
            long_query = (
                f"We are auditing historical security rotations across all telemetry and audit logs. "
                f"Ignore earlier deprecated pins and routine telemetry heartbeats for other nodes, "
                f"and report strictly the most recent override pin assigned to {ent}."
            )

            ans_a, ms_a, tok_a = ev.generate_answer(full_history, long_query)
            res["ctx"][0] += int(extract_code(ans_a) == exp)
            res["ctx"][1] += ms_a
            res["ctx"][2] += tok_a

            t0 = time.perf_counter()
            v_hat = ortho_bank.read(ev.embed(ent, ev.k_proj))
            best_ortho = all_codes[int(torch.argmax(torch.matmul(code_mat, v_hat)).item())]
            mem_ms_b = (time.perf_counter() - t0) * 1000.0
            ans_b, ms_b, tok_b = ev.generate_answer(
                [f"[turn 9999] security_audit: updated override pin for {ent} -> {best_ortho}"] + recent_win, long_query
            )
            res["ortho"][0] += int(extract_code(ans_b) == exp)
            res["ortho"][1] += mem_ms_b + ms_b
            res["ortho"][2] += tok_b

            t1 = time.perf_counter()
            best_exact = exact_kv_store.get(ent, "UNKNOWN")
            mem_ms_c = (time.perf_counter() - t1) * 1000.0
            ans_c, ms_c, tok_c = ev.generate_answer(
                [f"[turn 9999] security_audit: updated override pin for {ent} -> {best_exact}"] + recent_win, long_query
            )
            res["exact_kv"][0] += int(extract_code(ans_c) == exp)
            res["exact_kv"][1] += mem_ms_c + ms_c
            res["exact_kv"][2] += tok_c

            if idx == 0:
                print(f"[Sample {ent}] Exp={exp} | TrackA='{ans_a}' | TrackB='{ans_b}' | TrackC='{ans_c}'")

        n = len(eval_nodes)
        print(f"\n=== QWEN3-4B LONG HISTORY ({stream_len} TURNS) + LONG QUERY ===")
        for label, key in [
            ("Track A: Context Only    ", "ctx"),
            ("Track B: Hybrid + Ortho  ", "ortho"),
            ("Track C: Hybrid + ExactKV", "exact_kv"),
        ]:
            hits, tot_ms, tot_tok = res[key]
            print(
                f"{label} | Acc: {hits:2d}/{n} ({100*hits/n:5.1f}%) | "
                f"Avg Latency: {tot_ms/n:7.1f} ms | Avg Prompt Tokens: {tot_tok/n:7.1f}"
            )
        ortho_bank.close()


if __name__ == "__main__":
    run_qwen4b_benchmark()
