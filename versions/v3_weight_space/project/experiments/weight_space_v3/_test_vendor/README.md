# Test-only vendored source

`transformer_flux2.py` is an unmodified copy of FluxRT `src/fluxrt/stream_processor/transformer_flux2.py`
at the pinned revision `32206e8255b085b9075e05d389781bcbc728d513` (SHA-256 of the copied file
`5a59d401614a4d38c1d990123e049bf6798e0389f63d17bf829ba49fc46c4fad`, matching the legacy MPEG
experiment's `source-lock.json`). FluxRT is released under the Unlicense (`FLUXRT_LICENSE`).

It is used ONLY by `test_wsp_width.py` to instantiate the real `Flux2Transformer2DModel` class at toy
size on CPU, so that the structural width edit, the narrow checkpoint and `from_pretrained` loading
are exercised against the actual pinned model code rather than a mock. The runtime never imports it;
the cloud image uses the FluxRT checkout at the same revision. The test verifies the hash before use.
