# SPDX-License-Identifier: Apache-2.0
"""Gemma 3 hidden states and the LTX-2.3 video connector."""

from typing import NamedTuple, Sequence

import torch
from torch import Tensor, nn

from .loading import build_component


class VideoText(NamedTuple):
    tokens: Tensor
    mask: Tensor


class LTXTextEncoder(nn.Module):
    def __init__(self, gemma_path: str, checkpoint_path: str, dtype: str = "bfloat16", null_prompt: str = ""):
        super().__init__()
        from ltx_core.loader.sd_ops import SDOps
        from ltx_core.text_encoders.gemma.embeddings_processor import EmbeddingsProcessor
        from ltx_core.text_encoders.gemma.encoders.encoder_configurator import (
            Embeddings1DConnectorConfigurator,
            GemmaTextEncoderConfigurator,
            get_gemma_ops,
        )
        from ltx_core.text_encoders.gemma.feature_extractor import FeatureExtractorV2
        from ltx_core.text_encoders.gemma.gemma_assets import resolve_gemma_weight_paths
        from transformers import AutoConfig

        gemma = AutoConfig.from_pretrained(gemma_path, local_files_only=True)
        if gemma.model_type != "gemma3":
            raise ValueError("LTX-2.3 requires Gemma 3")
        ops, module_ops = get_gemma_ops(gemma_path)
        self.encoder = build_component(
            GemmaTextEncoderConfigurator.with_gemma_model_path(gemma_path),
            resolve_gemma_weight_paths(gemma_path),
            ops,
            dtype,
            module_ops,
        )

        class Connector:
            @classmethod
            def from_metadata(cls, metadata):
                config = metadata["config"]["transformer"]
                width = config["num_attention_heads"] * config["attention_head_dim"]
                dim = gemma.text_config.hidden_size
                projection = nn.Linear(dim * (gemma.text_config.num_hidden_layers + 1), width)
                return EmbeddingsProcessor(
                    feature_extractor=FeatureExtractorV2(projection, dim),
                    video_connector=Embeddings1DConnectorConfigurator.from_metadata(metadata),
                )

        ops = SDOps("LTX video connector")
        for source, destination in [
            ("text_embedding_projection.video_aggregate_embed.", "feature_extractor.video_aggregate_embed."),
            ("model.diffusion_model.video_embeddings_connector.", "video_connector."),
        ]:
            ops = ops.with_matching(prefix=source).with_replacement(source, destination)
        self.processor = build_component(Connector, checkpoint_path, ops, dtype)
        self.null_prompt = null_prompt
        self.eval().requires_grad_(False)

    @torch.no_grad()
    def encode(self, prompts: Sequence[str]) -> VideoText:
        rows = self.encoder.encode(list(prompts))
        hidden = tuple(torch.cat(layer) for layer in zip(*(row[0] for row in rows), strict=True))
        result = self.processor.process_hidden_states(hidden, torch.cat([row[1] for row in rows]), padding_side="left")
        return VideoText(result.video_encoding, result.attention_mask.bool())

    def null_embedding(self, batch: int) -> VideoText:
        tokens, mask = self.encode([self.null_prompt])
        return VideoText(tokens.expand(batch, -1, -1), mask.expand(batch, -1))
