# Post-hoc audit of first differing decisions

This diagnostic was designed after observing token divergence. It answers two separate questions. Does a new run reproduce the measured token and byte hashes? At the first difference in the new trajectories, what scores does the same target assign to the two choices?

Place these files beside the frozen Study 1 scripts, or put that directory on PYTHONPATH. Use the original model cache, private prepared inputs, pinned Python environment and completed evidence directory. Choose a new directory for the output.

```sh
HF_HUB_OFFLINE=1 timeout --kill-after=20s 950s python -u diagnose_study1.py \
  --cache "$CACHE" --inputs "$INPUTS" --evidence "$OUT" \
  --out "$DIAGNOSTIC" --execute
```

Run the CPU checks with `python -m unittest -v test_diagnose.py` in the pinned environment. They use tiny random weights and include an artificial test vector solely to exercise the mismatch branch.

## What the diagnostic observes

The script validates the complete measured evidence and reuses the same runner, models, preparation, warmup, input order, explicit padding suppression and generation calls. It replays the first AB pass for all twelve questions. It discards all diagnostic timings. No inference call is made through an external API.

Forward hooks identify which model produced each score vector. The observer copies the target scores immediately after the original mask and returns the original result. The verifier may score several hypothetical prefix continuations in one forward pass. For each output position, the observer keeps its final visit. It checks that the recorded prefix equals the actual emitted prefix and that the target argmax selected the emitted token. It also verifies the number of decisions per forward against the proposal trace. Any inconsistency stops the audit.

For each rerun divergence at zero-based output position j, take the identical input plus generated tokens before j. Make a separate target forward pass from scratch with no KV reuse and the same BF16 weights. Only valid token IDs enter these comparisons. This third calculation can use a different kernel shape. It is a reference, not a more accurate oracle. Neither the newly observed generation logits nor the fresh reference vector were recorded during the timed study.

## Reading diagnostics.json

* Rerun and measured hashes cover token IDs and decoded UTF-8 bytes separately. Entries without a repeat suffix refer to measured repeat 1. Arrays follow repeat order 1 through 4. Each item remains visible even if it fails to reproduce a trajectory. Divergence statistics concern reruns. Only matching pairs are evidence that a particular measured token sequence was reproduced.
* Top-two margin is the difference between the two largest valid logits. Rank ranges are one-based. Best rank counts strictly larger logits plus one. Worst rank counts all logits greater than or equal to the chosen value. An argmax flag uses the actual index tie rule. Multiple tokens can have best rank one.
* The signed choice gap subtracts the assisted choice's logit from the vanilla choice's logit in the indicated score vector. A positive gap favors the vanilla choice. The infinity distance is the maximum absolute logit difference over the valid vocabulary.
* A change of argmax implies that each observed top-two margin is at most twice the infinity distance between the two observed score vectors. This follows by bounding the change in the two competing logits separately. It is a consistency bound, not a causal diagnosis. The experiment does not isolate which kernel, numerical operation or cache shape caused a difference.
* Only aggregate counts, score differences, ranks, positions, comparison flags, hashes and schema metadata are exported. Token IDs, generated text, raw logits and prompts stay in transient process memory.
