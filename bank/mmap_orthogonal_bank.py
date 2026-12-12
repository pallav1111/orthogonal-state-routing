import math
import os
import tempfile
from typing import List

import torch
import torch.nn.functional as F


class ScaledMmapOrthogonalBank:
    """Memory-mapped orthogonal matrix bank with SimHash routing and 2D Givens rotations."""

    def __init__(self, mem_heads: int = 16, d_block: int = 64, blocks_per_head: int = 1024, seed: int = 42):
        self.mem_heads = mem_heads
        self.d_block = d_block
        self.blocks_per_head = blocks_per_head
        self.n_bits = int(math.log2(blocks_per_head))
        assert (1 << self.n_bits) == blocks_per_head, "blocks_per_head must be a power of 2"

        gen = torch.Generator(device="cpu").manual_seed(seed)
        q_planes, _ = torch.linalg.qr(torch.randn(mem_heads, d_block, self.n_bits, generator=gen))
        self.hyperplanes = q_planes.float()
        self.bit_weights = 1 << torch.arange(self.n_bits, dtype=torch.long)

        self.total_blocks = mem_heads * blocks_per_head
        self.total_floats = self.total_blocks * d_block * d_block
        self.total_bytes = self.total_floats * 4

        fd, self.path = tempfile.mkstemp(prefix="scaled_hybrid_bank_", suffix=".bin")
        os.ftruncate(fd, self.total_bytes)
        os.close(fd)

        flat = torch.from_file(self.path, shared=True, size=self.total_floats, dtype=torch.float32)
        self.weights = flat.view(self.total_blocks, d_block, d_block)
        self.weights.copy_(torch.eye(d_block, dtype=torch.float32).unsqueeze(0).expand_as(self.weights))

    def route_blocks(self, k_heads: torch.Tensor) -> List[int]:
        proj = torch.einsum("hd,hdn->hn", k_heads, self.hyperplanes)
        bits = (proj > 0).long()
        local_idx = (bits * self.bit_weights.unsqueeze(0)).sum(dim=-1).tolist()
        return [h * self.blocks_per_head + idx for h, idx in enumerate(local_idx)]

    @staticmethod
    def _givens_inplace(W: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
        u = torch.mv(W, k)
        u_norm = torch.norm(u)
        u = k if u_norm.item() < 1e-8 else (u / u_norm)

        cos_full = float(torch.clamp(torch.dot(u, v), -1.0, 1.0).item())
        phi = math.acos(cos_full)
        if phi < 1e-4:
            return

        v_perp = v - cos_full * u
        sin_full = torch.norm(v_perp)
        if sin_full.item() < 1e-6:
            min_axis = int(torch.argmin(torch.abs(u)).item())
            basis = torch.zeros_like(u)
            basis[min_axis] = 1.0
            e2 = F.normalize(basis - torch.dot(basis, u) * u, dim=0)
        else:
            e2 = v_perp / sin_full

        e1 = u
        cos_phi, sin_phi = math.cos(phi), math.sin(phi)
        row1, row2 = torch.mv(W.T, e1), torch.mv(W.T, e2)
        W.add_(
            (cos_phi - 1.0) * (torch.outer(e1, row1) + torch.outer(e2, row2))
            + sin_phi * (torch.outer(e2, row1) - torch.outer(e1, row2))
        )

    def write(self, k_vec: torch.Tensor, v_vec: torch.Tensor) -> None:
        k_heads = F.normalize(k_vec.view(self.mem_heads, self.d_block), dim=-1)
        v_heads = F.normalize(v_vec.view(self.mem_heads, self.d_block), dim=-1)
        for h, b_id in enumerate(self.route_blocks(k_heads)):
            self._givens_inplace(self.weights[b_id], k_heads[h], v_heads[h])

    def read(self, q_vec: torch.Tensor) -> torch.Tensor:
        q_heads = F.normalize(q_vec.view(self.mem_heads, self.d_block), dim=-1)
        out = [torch.mv(self.weights[b_id], q_heads[h]) for h, b_id in enumerate(self.route_blocks(q_heads))]
        return torch.cat(out, dim=0)

    def close(self) -> None:
        del self.weights
        if os.path.exists(self.path):
            os.unlink(self.path)
