# Null-space test

**Question.** Standard metamers move farther from their source than adversarial ones. Is that extra movement in
directions that matter for telling objects apart?

## Method

1. Fit a multinomial logistic readout on natural **train** activations (10 Imagenette classes, 384 pooled channels).
   The penalty is chosen on natural validation accuracy. Feather images never enter the fit.
2. Centre the weights over classes, because softmax ignores a constant added to every logit. Their row space (rank 9)
   is the **potent** subspace. The other 375 dimensions are the **null** space of this readout.
3. Split every source-to-metamer shift into potent + null, and measure how far the class scores move.
4. Compare with random directions and with real differences between natural images.
5. Report raw L2 with and without the channel of largest natural variance (`dominant_channel.csv`).

```bash
metamer-sae null-space --config CFG                              # development split (default)
metamer-sae null-space --config CFG --split primary_evaluation   # run once, after the choices are fixed
```

It needs the extracted activations only, not the PCA or SAE artifacts. Reserve rows stay guarded.

## Reading the output

- `potent_energy_fraction` is small for almost any shift: a random direction already averages 9/384 = 2.3%. Never read
  "99% null" as a finding by itself; compare with `references.csv`.
- `logit_change_l2` is the total effect on class scores. `readout_gain` is that effect per unit of shift length.
- `natural_same_class` is the most useful yardstick, because natural activations do not fill all directions evenly.

## Limits

- Null means "ignored by this 10-class linear readout". It does not mean "invisible to people" or "unused by the brain".
- Most Feather sources are not Imagenette classes, so changes in the predicted class are weak evidence.
- With 384 channels, a 1,000-class linear readout could leave as little as one null dimension. The size of the null space
  depends on how many distinctions the readout has to make.
- A linear readout on pooled channels ignores spatial layout and everything ConvNeXt computes after stage 3.
