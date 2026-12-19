"""V3 weight-space experiment. Importing this package starts nothing.

Baseline is the unchanged local V2 computation. Any weight edit is opt-in via
``experiment.json`` and is reversible: originals are read-only inputs, edits
are written to a V3 namespace with provenance, and ``restore`` rebuilds the
original computation from those saved originals.
"""

FLUXRT_REVISION = "32206e8255b085b9075e05d389781bcbc728d513"
ARTIFACT_VERSION = 1
NAMESPACE = "v3_weight_space"
