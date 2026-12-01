"""The FreeCHROMA denoiser: a Wan2.2 Fun-Control expert with multi-reference context.

FreeCHROMA keeps the architecture and all weights names of the base expert
(:class:`videox_fun.models.Wan2_2Transformer3DModel`). What changes is how the
expert is fed:

* the **foreground video** latents and the **foreground mask** enter through the
  patch embedding, concatenated channel-wise with the noisy latents, so they stay
  aligned with the output at every space-time position;
* the **background references** enter through ``ref_conv``. The base expert takes
  one reference image this way. FreeCHROMA takes one to three, and each of them
  becomes one extra leading "frame" of tokens in front of the video tokens. The
  references are therefore visible to every block and every output frame, but
  they are never tied to a particular output frame: they need not match any of
  them in camera pose, crop or layout.

Only :meth:`forward` is defined here. It spells out the one path FreeCHROMA uses
(no image-to-video, camera-adapter, caching or multi-GPU branches of the base
implementation), with the same operations in the same order as the base model,
so that the released weights behave exactly as they did in training.
"""

from typing import List

import torch

from videox_fun.models import Wan2_2Transformer3DModel
from videox_fun.models.wan_transformer3d import sinusoidal_embedding_1d


class FreeChromaTransformer3DModel(Wan2_2Transformer3DModel):
    """A Wan2.2 Fun-Control expert whose ``ref_conv`` input holds several references."""

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        context: List[torch.Tensor],
        seq_len: int,
        y: torch.Tensor,
        references: torch.Tensor,
    ) -> torch.Tensor:
        """Predict the flow-matching velocity of the noisy video latents.

        Args:
            x: noisy video latents, (B, 16, f, h, w).
            t: diffusion timestep of each sample, (B,).
            context: text embeddings, one (tokens, dim) tensor per sample.
            seq_len: number of video tokens of one sample, ``f * (h / 2) * (w / 2)``.
            y: conditioning concatenated to ``x`` along channels, (B, 36, f, h, w):
                foreground latents (16), foreground mask (4), unused (16, zeros).
            references: latents of the K background references, (B, 16, K, h, w).

        Returns:
            (B, 16, f, h, w), the velocity for ``x``.
        """
        device = self.patch_embedding.weight.device
        dtype = x.dtype
        if self.freqs.device != device:
            self.freqs = self.freqs.to(device)

        # Video tokens: noisy latents and conditioning share one patch embedding.
        x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]
        x = [self.patch_embedding(u.unsqueeze(0)) for u in x]
        grid_sizes = torch.stack([torch.tensor(u.shape[2:], dtype=torch.long) for u in x])
        x = [u.flatten(2).transpose(1, 2) for u in x]

        # Reference tokens. `ref_conv` is a 2D convolution, so the K references are
        # folded into the batch and unfolded again reference by reference: the tokens
        # of reference 0 come first, then those of reference 1, ... This is the order
        # of the frames of a video, which lets the rotary position embedding treat
        # every reference as one frame placed in front of the video (below).
        batch, channels, num_references = references.shape[:3]
        references = references.permute(0, 2, 1, 3, 4).reshape(
            batch * num_references, channels, references.shape[3], references.shape[4]
        )
        references = self.ref_conv(references)
        tokens_per_reference = references.shape[2] * references.shape[3]
        references = references.flatten(2).transpose(1, 2)
        references = references.reshape(batch, num_references * tokens_per_reference, -1)

        # Positions: references occupy frames 0 .. K-1, the video frames K .. K+f-1.
        grid_sizes = torch.stack([torch.tensor([u[0] + num_references, u[1], u[2]]) for u in grid_sizes]).to(
            grid_sizes.device
        )
        seq_len += references.size(1)
        x = [torch.concat([r.unsqueeze(0), u], dim=1) for r, u in zip(references, x)]

        seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)
        assert seq_lens.max() <= seq_len
        x = torch.cat([torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))], dim=1) for u in x])

        # Timestep embedding, always in float32.
        with torch.autocast(device.type, dtype=torch.float32):
            e = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, t).float())
            e0 = self.time_projection(e).unflatten(1, (6, self.dim))

        # Text embedding, zero-padded to the fixed text length.
        context = self.text_embedding(
            torch.stack([torch.cat([u, u.new_zeros(self.text_len - u.size(0), u.size(1))]) for u in context])
        )

        for block in self.blocks:
            x = block(
                x,
                e=e0,
                seq_lens=seq_lens,
                grid_sizes=grid_sizes,
                freqs=self.freqs,
                context=context,
                context_lens=None,
                dtype=dtype,
                t=t,
            )
        x = self.head(x, e)

        # The references were context only: drop their tokens and their frames.
        x = x[:, references.size(1) :]
        grid_sizes = torch.stack([torch.tensor([u[0] - num_references, u[1], u[2]]) for u in grid_sizes]).to(
            grid_sizes.device
        )
        return torch.stack(self.unpatchify(x, grid_sizes))
