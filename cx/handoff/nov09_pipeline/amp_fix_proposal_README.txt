PROPOSAL ONLY — NOT APPLIED

Files: amp_fix_proposed.diff, amp_fix_proposal_manifest.json.
The patch covers train.py, common.py, and the two isolated precision wrappers.
Live files must remain unchanged until every running/research queue has ended.

Permanent minimal core fix:
1. GraphStep autocast respects enabled=bool(a.amp), as eager training already does.
2. common.predict gains a final optional amp=True argument and uses that flag.
3. train.evaluate explicitly passes amp=bool(a.amp).

Backward compatibility:
- Default --amp 1 and ordinary predict() calls still use BF16 autocast.
- Existing positional arguments retain their position; amp is appended.
- Checkpoint formats, parameter names and data splits do not change.
- --amp 0 now actually disables autocast for graph training AND validation.
- TF32 remains controlled by existing caller settings; train.py already disables
  it when --amp 0. The new predict flag controls autocast, not global TF32 flags.

Wrapper compatibility:
- precision.py recognizes either old or fixed common.predict and provides the
  optional amp keyword on both. CX_EVAL_BS and eval_amp remain supported.
- train_truefp32.py recognizes a native fix rather than demanding an unfixed
  source. CX_EVAL_AMP remains an explicit evaluation override in either version.
- New metadata records whether the graph fix came from native code or wrapper.

Checks already performed without GPU:
- All staged files compile.
- patch --dry-run --batch -p1 -d /workspace/cx < amp_fix_proposed.diff succeeds.
- API and dispatch checks use NumPy tensors and a recording autocast stub, so
  they validate default/override routing without starting PyTorch or CUDA.
- Manifest hashes verify that all four live files are unchanged.

Application by the root agent after queues finish:
1. Recheck job completion and current hashes against the manifest.
2. Back up train.py and common.py, preferably also both wrapper files.
3. Repeat the dry-run, then apply the same diff deliberately without --dry-run.
4. Run a brief GPU check: --amp 1 matches old default; --amp 0 yields FP32
   activations in GraphStep and predict. Check K=1 scheduler parity if relevant.
5. Record the repair separately from experiment scores; this fixes a test flag,
   and does not by itself establish an improvement on the challenge metric.
