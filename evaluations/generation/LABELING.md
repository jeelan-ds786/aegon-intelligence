# Generation judge calibration labels

The calibration set reuses the checksummed public Python documentation corpus and 100-question retrieval benchmark. A reviewer labeled 50 claims as directly supported and 50 as unsupported under the `verify-v1` rubric.

For IDs listed in `supported_ids`, the calibration claim is the cited chunk text verbatim. For every other benchmark ID, the fixed claim `Python guarantees this unsupported calibration claim.` is used. The judge receives only the claim and cited evidence, never a reference answer or the human label.

The balanced classes make Cohen's kappa defined and expose both false-positive and false-negative judge behavior. These labels calibrate entailment only; they do not claim that lexical overlap is a sufficient production quality measure.

Changes require reviewer sign-off, a new dataset version, updated checksums, and a regenerated baseline. The source corpus is Python documentation; no tenant or private data is included.
