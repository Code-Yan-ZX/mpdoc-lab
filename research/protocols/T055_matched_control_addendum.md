# T055 supplementary architecture-matched control V

Registered while training trajectories are being generated, before the first
standing-judge label. Original T055 plan, source, population, calls and selectors
remain immutable. This CPU-only supplementary control adds no model requests.

U is a strong direct pair-utility head but J additionally includes a fixed max
of learned singleton utilities. To distinguish the counterfactual target from
that extra architecture, V uses EXACTLY J's fitted singleton model, pair
features, ridge family, clipping, addition and selection rule. Its residual
target is y(pair) - max(predicted singleton utilities); J's target subtracts
max(observed singleton correctness). Thus V is a direct-utility residualization
control with the same architecture. No hyperparameter search.

The separate worker waits for the original train-only models, fits V on train
labels only, writes heldout predictions and a SHA seal. It checks that NO
heldout generation request has begun at sealing; otherwise the supplementary
experiment is invalid, with its failure preserved, without changing T055.
Freeze the supplement source and addendum before any labels are available.
Analyze J-V on all24 heldout PDFs after original study completion, with the
same20k paired bootstrap and seed20261108. Results are supplementary development
evidence, not a retrospective modification of the original protocol.
