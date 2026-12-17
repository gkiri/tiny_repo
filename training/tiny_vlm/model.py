"""TinyVLM: a vision encoder, a multimodal projector and an LLM, joined by one chat template.

    image  -> vision encoder -> 64 patch tokens -> projector -> 18 image vectors -+
    prompt -> tokenizer -> token ids -> token embeddings --------- splice --------+-> LLM -> logits

The chat template reserves the image's place in the prompt with placeholder tokens:

    position  0              1     2    3          4 … 19               20          21 …
    token     <|im_start|>   user  \\n   <|image|>  16 × <|reserved_9|>  <|/image|>  the question <|im_end|> …

Before the LLM runs, the embeddings at positions 3..20 are replaced by the projector's 18 vectors (the splice). The
position embeddings are added afterwards, inside the LLM, as for any token. The image is never text: its pixels take
their own way in, and a prompt without an image gives exactly its own LLM's logits (self.llm, after stage 2).

16,391,936 parameters: 7,121,664 + 544,256 + 8,726,016.
"""
from __future__ import annotations

import torch
from torch import nn

from .llm import LLM, LLMConfig
from .projector import Projector
from .vision_encoder import VisionConfig, VisionEncoder

# the template's special tokens (ids in the tokenizer)
PAD_ID, IM_START_ID, IM_END_ID = 0, 1, 2      # <pad>, <|im_start|>, <|im_end|> (the end of a turn)
IMAGE_START_ID, IMAGE_END_ID = 5, 6           # <|image|>, <|/image|>
IMAGE_PLACEHOLDER_ID = 9                      # <|reserved_9|>, one per image token
N_IMAGE_TOKENS = 16
IMAGE_SPAN = slice(3, 3 + N_IMAGE_TOKENS + 2)  # positions 3..20: image start, the 16 image tokens, image end
MAX_LEN = 100                                 # every prompt and answer together stays within 100 positions

IMAGE_PROMPT = "<|im_start|>user\n<|image|>" + "<|reserved_9|>" * N_IMAGE_TOKENS + "<|/image|>"
ANSWER_CUE = "<|im_end|>\n<|im_start|>assistant\n"


def chat_prompt(question: str, image: bool = True) -> str:
    """The user's turn and the start of the assistant's turn, as text. With `image`, the image's 18 places."""
    return (IMAGE_PROMPT if image else "<|im_start|>user\n") + question + ANSWER_CUE


class TinyVLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_encoder = VisionEncoder(VisionConfig())
        self.projector = Projector(d_in=VisionConfig().width, d_model=LLMConfig().d_model)
        self.llm = LLM(LLMConfig())

    def image_tokens(self, images: torch.Tensor) -> torch.Tensor:
        """images [B, 3, 256, 256], normalised -> image vectors [B, 18, 384]"""
        return self.projector(self.vision_encoder(images))

    def embed(self, ids: torch.Tensor, image_tokens: torch.Tensor | None = None,
              has_image: torch.Tensor | None = None) -> torch.Tensor:
        """Token embeddings [B, T, 384], with the 18 image vectors spliced in at positions 3..20. `has_image` [B] (bool)
        says which rows of a mixed batch have an image; a row without one keeps its own token embeddings."""
        x = self.llm.token_embedding(ids)
        if image_tokens is None:
            return x
        if has_image is None:
            has_image = torch.ones(ids.shape[0], dtype=torch.bool, device=ids.device)
        rows = has_image.nonzero().flatten()
        assert (ids[rows, IMAGE_SPAN.start] == IMAGE_START_ID).all() and (ids[rows, IMAGE_SPAN.stop - 1] == IMAGE_END_ID).all(), \
            "an image row must hold the image's 18 places at positions 3..20"
        span = torch.where(has_image.view(-1, 1, 1), image_tokens, x[:, IMAGE_SPAN])
        return torch.cat([x[:, :IMAGE_SPAN.start], span, x[:, IMAGE_SPAN.stop:]], dim=1)

    def forward(self, ids: torch.Tensor, images: torch.Tensor | None = None,
                has_image: torch.Tensor | None = None) -> torch.Tensor:
        """Token ids [B, T] and images [B, 3, 256, 256] (or None) -> logits [B, T, 4096]."""
        tokens = self.image_tokens(images) if images is not None else None
        return self.llm(inputs_embeds=self.embed(ids, tokens, has_image))


def load_tokenizer(path):
    """The LLM's byte-level BPE tokenizer (4,096 entries), from its tokenizer.json (Hugging Face `tokenizers`)."""
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(path))


def load_pretrained(path, map_location: str = "cpu") -> TinyVLM:
    """The pinned model's weights (tiny_vlm.pt, written by pin.py) in a TinyVLM, in eval mode."""
    ck = torch.load(path, map_location=map_location, weights_only=True)
    model = TinyVLM()
    model.load_state_dict(ck["state_dict"])
    return model.eval()


def parameters(module: nn.Module) -> int:
    """Distinct parameters (the tied lm_head is counted once)."""
    return sum(p.numel() for p in module.parameters())
