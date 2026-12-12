# Bounded Orthogonal Memory & Hybrid Context Experiments

Experiments investigating fixed-size memory-mapped (`mmap`) orthogonal state banks (using SimHash routing and 2D Givens rotations) paired with a sliding recent context window (`W=6`) and frozen small/medium LLMs (`Qwen2.5-0.5B-Instruct`, `Qwen3-4B-Instruct-2507`).

## Architecture

```mermaid
flowchart LR
    subgraph INGEST["1. Ingestion & Write Path"]
        T["Incoming Turn<br/>(Chat / Log Event)"]
        W["Sliding Recent Window<br/>(W = 6 turns)"]
        P["State Parser & Encoder<br/>(Key / Value Extract)"]
    end

    subgraph MEM["2. Dual External Memory Layer"]
        KV[("Exact KV Store<br/>O(1) key -> latest code<br/>Lossless overwrites")]
        MMAP[("ScaledMmapOrthogonalBank<br/>16 heads x 64D, 1024 blocks/head<br/>SimHash + 2D Givens Rotation")]
    end

    subgraph READ["3. Query & Frozen LLM Inference"]
        Q["User / Audit Query"]
        R["State Retriever<br/>(< 1 ms lookup)"]
        ASM["Compact Prompt Assembler<br/>(~138 - 278 tokens total)"]
        LLM["Frozen Pretrained LLM<br/>(Qwen2.5 / Qwen3)<br/>~130 - 255 ms"]
    end

    T -->|"append & evict > 6"| W
    T -->|"state update"| P
    P -->|"write(key, code)"| KV
    P -->|"write(k_vec, v_vec)"| MMAP

    Q -->|"entity key"| R
    KV -->|"exact latest code"| R
    MMAP -.->|"optional latent probe"| R
    R -->|"1 verified state line"| ASM
    W -->|"last 6 turns"| ASM
    ASM -->|"bounded prompt"| LLM
    LLM -->|"final answer"| Q
```

## Key Findings

- **Single-fact & overwrite mechanics:** `MmapOrthogonalBank` runs in `~8-9.5 ms` per step with `0.9998` cosine alignment on single-fact writes (`K50`) and in-place overwrites (`K50` -> `M88`, shifting `K50` cosine similarity from `0.9998` to `0.4833`).
- **Latent vs. token decoder split:** On a 20-fact test, latent nearest-neighbor retrieval reached `18/20 (90.0%)`, while a 2M scratch token decoder reached `4/20 (20.0%)`.
- **Long-stream speed & token scaling (`Qwen2.5-0.5B-Instruct`):**
  - **400 turns:** Hybrid `W=6` averaged `135.1 ms` (`138.0` prompt tokens) vs. `577.5 ms` (`5,114.0` tokens) for full context.
  - **1,500 turns:** Hybrid `W=6` + ExactKV averaged `130.3 ms` (`278.0` tokens) vs. `13,191.4 ms` (`46,580.0` tokens) for full context.
- **Multi-overwrite recall limit:** Sequential Givens rotations across shared orthogonal blocks behave as a lossy continuous state transform rather than a lossless exact ID database, motivating pairing a bounded recent window with an exact key-value store when exact codes are required.

## Quick Start

```bash
pip install -r requirements.txt
python benchmarks/bench_qwen_0_5b_hybrid.py
```

## License

MIT
