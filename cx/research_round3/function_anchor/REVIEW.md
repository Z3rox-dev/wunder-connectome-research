# Independent review of function anchoring

No blocking implementation error was found in the frozen screening code. The parent is frozen, causal and separate from the student; the original supervised loss and optimization schedule are preserved. The KL/MSE comparison is a **comparison of recipes**, because their weighting and target normalization differ. It does not currently isolate divergence type alone.

Reviewed without changing training code, loading validation targets or results, or launching GPU work. Independent checks used source checkpoint metadata, original training logs, split arrays, and synthetic CPU loss gradients. CUDA was not initialized.

Reviewed snapshots:

| File | SHA256 |
|---|---|
| experiment.py | `f9dda8449bbde55330d26218e7a4b4130abda95c6875e4ddadbe30078b0dbb31` |
| protocol.json | `577fd813dc1f9f9003e051110ca3d4889534f1af76818ee4389909a81cfa065e` |
| finetune/experiment.py | `ecb71a8ad28278909a82fe154b4035c40302974c5628d99c1dcb7f1b3386f4e6` |
| common_frozen.py | `59665459a0bc8c1a289f476410036e757d510465538a9f63d75089f46b1901f1` |

The source700/800 hashes match the protocol. Both original logs have empty subset, init, validonly, fold, trainp and look; nseq=0, kd=0 and vrep=0. This supports the declared Train-fit-only neural checkpoints. Original auxiliary Unmix provenance is inherited and unchanged, as in the existing control.

**Parent, state and causality.** Student and parent are constructed separately from the same checkpoint. The parent is placed in eval mode, has `requires_grad_(False)`, is excluded from the optimizer, and runs under `torch.no_grad()`. Parent and student maintain distinct `pst`/`st` histories, reset to `None` for every sequence batch. They receive the same current causal chunk in the same order. The parent state needs no additional detach because its entire forward pass is outside autograd. End-of-epoch assertions check that every parent parameter has no gradient and every parent state-dict tensor still equals the original checkpoint.

There is no future teacher cache, target-conditioned teacher state, or route based on validation masks. The first99 rows remain recurrent context while their direct loss weights are zero. Later losses in the first1000-row chunk can backpropagate through that warmup context, exactly as in the existing control; zero direct warmup weighting should not be described as detaching all warmup computation.

**Supervised loss and anchoring math.** Training calls the original `control.data_loss` directly: batch weighted Pearson, 0.1 weighted prediction MSE and the sum of the two target CEs are unchanged. Targets are clipped to ±2 before both the supervised loss and output anchor. The inherited `m0`/`m1` decoders remain buffers, not optimized parameters.

The KL implementation computes `KL(q_parent || p_student)` with temperature2, sums over classes and both targets, then applies the documented `T²` factor and row weighting. Its direction and scaling are correct. The teacher is detached by the caller. The scalar anchor computes the documented coefficient30 times the weighted two-target prediction MSE.

Independent nonidentical-output CPU checks compared autograd against closed-form derivatives:

| Arm | Maximum gradient difference | Direct gradient on zero-weight rows |
|---|---:|---:|
| KL1 | 7.45e-9 | 0 |
| KL10 | 6.71e-8 | 0 |
| MSE30 | 1.91e-6 | 0 |

All tested gradients were finite. These supplement the protocol's identical-parent/student checks without using real targets or candidate scores.

**Weighting confound.** KL uses `rr = .1 + mask`, sums the two target KLs and normalizes by total row weight. MSE uses `abs(clipped_y) * rr` and normalizes by the summed target-specific weight. Thus an observed difference can reflect target-magnitude weighting, target normalization, regularization strength or distributional anchoring. It cannot now be attributed solely to KL versus scalar MSE. As agreed with the parent after this review, only if the frozen screen clears its registered threshold should a separate confirmation protocol add MSE using identical `rr` weights and matching target normalization before any V2 evaluation. If the screen does not clear the controls, no such expansion is planned. The current training protocol remains unchanged.

**Seed and matched training conditions.** The split has624 fit and312 tune IDs, no intersection, and their union is exactly V1. Both sets reproduce RandomState91339 and equal the existing finetuning split. Source700 uses seed81103, source800 uses91103, with sequence shuffling through a separate `default_rng(seed+1)`. AdamW learning rate2e-4, weight decay.01, OneCycle settings, batch8, twenty1000-row chunks, three epochs and gradient clipping1 match the control.

Constructing a second model consumes additional Torch RNG draws, but both current source configurations have dropout0 and feature-dropout0, with no enabled stochastic augmentation. Their checkpoint weights overwrite initialization, and data order uses the independent NumPy generator. Therefore the extra parent construction does not introduce a training-noise mismatch for these frozen configurations. This conclusion should not be generalized to future runs enabling dropout or augmentation.

**Validation and selection.** Only the312 tune IDs are evaluated; evaluation has no gradients and zeroes the first99 mask entries. Parameter updates only use the624 fit IDs. The script exposes no V2 evaluation path. All arms save epochs1/2 as diagnostics and select fixed epoch3, consistent with the new protocol rather than the old control's historical best-epoch metadata.

Choosing the best KL coefficient, comparing against the maximum of MSE30/head-only/full-FT/L2-SP.01, enforcing the +.0002 threshold, and restricting source800 to the chosen KL plus MSE30 remain procedural steps outside this CLI. Before advancing, record the exact epoch3 control checkpoints and hashes and freeze the selected coefficient. Source800 replication tests another parent initialization on the same V1 partition; it is not a new independent validation dataset. The screen is adaptive research after earlier V2 observations, as the protocol explicitly acknowledges.

No code or production changes were made during review, and this review makes no score or promotion claim.
