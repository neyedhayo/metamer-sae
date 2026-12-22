# Null-space test, development split, 2026-12-22

Output of `metamer-sae null-space` on the **8 development triplets only**. Exploratory: n = 8. The 32 primary triplets
have not been analysed with this test. Method and limits: [`docs/NULL_SPACE_TEST.md`](../../docs/NULL_SPACE_TEST.md).

Inputs were extracted again on CPU from the lossless WebP copies in `slides/assets/stimuli/`, Imagenette2-320 and the
torchvision ConvNeXt-Tiny weights. Raw distances match the 2026-11-25 Engaging rerun to about 0.001.
The run used the working tree on top of the commit in `provenance.json`. `readout/readout.npz` is not included; the
closure report still lists its hash.

| Mean over 8 sources | Standard | Adversarial | Standard larger in |
|---|---|---|---|
| Raw L2 | 3.75 | 2.01 | 8 of 8 |
| Raw L2 without channel 156 | 1.07 | 0.73 | 8 of 8 |
| Class-score change | 6.39 | 3.99 | 8 of 8 |
| Class-score change per unit length | 2.01 | 2.51 | 3 of 8 |

Yardsticks for the last row: natural same-class pairs 3.32, natural different-class pairs 6.09, random directions 5.93.

- **One channel dominates raw L2.** Channel 156 holds 93% of natural-image variance, and 93% (standard) and 88%
  (adversarial) of the squared shift. It decreases in all 16 metamers.
- **The standard > adversarial ordering survives** removing that channel, and holds for class scores.
- **Per unit of length there is no clear difference** between the two networks.

The ordering of class-score change (8 of 8, ratio about 1.6) was the same for six penalties from 1e-4 to 10 and for a
shrinkage LDA readout.
