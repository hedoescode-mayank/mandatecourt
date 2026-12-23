# Hypotheses, written before the first full experiment run

Fixed setup: 300 labelled training cases per world, 4,000 test cases, 10 seeds,
15% of records missing. "Right" means the named party is a main cause (ties count).

- **H1.** The court names the main cause more often than every baseline, in every world.
- **H2.** On fault combinations never seen in training, the court beats a gradient-boosted
  classifier trained on the same 300 cases.
- **H3.** If the court's own model of the world is wrong (one factor missing), accuracy
  falls by less than 10 points on average.
- **H4.** Abstaining on doubtful cases lowers the average cost per case.
- **H5.** Neyman allocation gives a smaller fault-split error than equal allocation for
  the same number of replays.
- **H6.** The payer and the main cause differ in more than half of the cases for at least
  one rulebook.

A failed hypothesis stays in the results table.

## Change made after a 2-seed pilot, before the full run

The pilot showed that the first purchase world was too easy: the provider was a main
cause in every case, so "always blame the provider" scored 100%. The purchase and
deletion worlds now have a second route to the loss, and a test blocks this mistake.
A stricter score was added that counts only cases with one clear main cause.
The six hypotheses were not changed.
