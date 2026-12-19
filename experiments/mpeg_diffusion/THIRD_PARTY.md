# Research and source attribution

This experiment is an independent, incomplete adaptation for our FLUX reference
pipeline, inspired by these primary sources:

- Dennis Menn et al., [MPEG-Diffusion: Mixed-Resolution Video Generation](https://arxiv.org/abs/2611.12069), arXiv:2611.12069, 2026. The attention maps, trained DiT, region head and decoder weights from the paper are not included here.
- John D. Pope / scrya-com, [MPEG-Diffusion H3 research port](https://github.com/scrya-com/mpeg-diffusion), especially [two_track_h3.py](https://github.com/scrya-com/mpeg-diffusion/blob/main/lot/two_track_h3.py). Its two-track design and calibration approach informed the design; no H3 code, model weights or adapters are shipped or loaded here.
- [tensorforger/FluxRT](https://github.com/tensorforger/FluxRT/tree/32206e8255b085b9075e05d389781bcbc728d513), revision `32206e8255b085b9075e05d389781bcbc728d513`. Its transformer source credits Black Forest Labs, The HuggingFace Team and The InstantX Team, Copyright 2025, Apache License 2.0. The projection and output structure in `attention.py` is adapted from that transformer. A copy of Apache License 2.0 is included in this directory. The upstream checkout itself is local and ignored.

Model weights and dependencies retain their own licenses. This experiment uses
the existing FLUX.2-klein-4B / TAEF2 cache and does not replace it with MiniMax H3.
