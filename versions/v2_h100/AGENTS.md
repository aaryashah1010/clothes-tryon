# V2 H100 work

Read `../AGENTS.md`. Make H100-specific changes only inside this folder. Preserve the initial `manifest.json` as provenance and record subsequent revisions separately. Do not edit V1 or introduce V3 weight-space work here.

The code currently uses unchanged FLUX.2-klein-4B weights, encoder offload and prompt caching. H100 phone operation was demonstrated once; matched image quality, smaller GPU fit and two-user operation remain separate validation tasks. Existing scripts retain historical app names; adapt the V2 operator and shutdown scope before a paid run.
