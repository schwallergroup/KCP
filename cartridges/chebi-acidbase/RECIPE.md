# chebi-acidbase

Acid–base conjugate cartridge built from ChEBI release 249 (CC BY 4.0) by
`python -m kcp.builder.acidbase`. Seeds are the input and answer entities of the 50-item sample
in `evals/tasks/acidbase/crossmodal_sample_ids.json`, plus their conjugate partners (53
entities). Only direct facts are kept: preferred label, IUPAC exact synonym, SMILES and the
flattened `RO_0018033` / `RO_0018034` conjugate links.

The 50 sample ids (seed 20260814, drawn from a 64-pair pool) are fixed and committed; the four
`acidbase_{ii,si,is,ss}` suites ask the same 50 questions with names or SMILES on each side.
Rebuild everything with `make data`.
