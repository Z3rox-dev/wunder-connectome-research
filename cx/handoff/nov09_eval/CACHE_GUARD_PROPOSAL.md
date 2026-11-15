Stato finale 11-09: guardia integrata in ../nov09_pipeline/cache_guard.py ed evaluate_precision.py; vedere ../nov09/README.txt e ../nov09/results/cache_guard_integration_check.json. La proposta originale segue come riferimento.

# Proposed evaluator guard

No evaluator source changes have been applied. The standalone helper
`cache_guard_proposal.py` is ready for review and integration after active
evaluators finish.

At the beginning of `checkpoint_prediction`, load the model precision sidecar
and construct `expected_provenance(ROOT, name, variant, bs, chunk, offsets)`.
For an existing scored cache, return `validate_cache(f, expected)` instead of
only checking its shape. Missing metadata and differing settings raise a clear
error; they must not silently trigger deletion or overwrite.

For the equivalent own/export hardlink optimization, first validate the source
cache against the expected settings with its own source variant. Then create
the hardlink and write the destination variant's provenance. After generating
a new prediction file and publishing its completed `.partial`, write its
provenance with `write_provenance`.

Fingerprint fields cover checkpoint content, current common/precision source,
mode and actual autocast setting, batch size, chunk length, FASTSCAN/TF32,
input/output dtype, scored layout, and output shape. The metadata allows
additional informational fields. Legacy `/dev/shm/q_*` caches retain their
separate historical path and must not be retroactively labelled as bs4.

The helper self-test checks acceptance of matching settings and rejection of
missing metadata, bs8, chunk5000, and wrong output dtype. The real canonical
caches will also be checked after their bs4 regeneration completes.
