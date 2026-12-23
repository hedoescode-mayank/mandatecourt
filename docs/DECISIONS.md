# Decisions and trade-offs

**D1. The LLM never decides.** It reads text and writes text. Fault and payment come from
maths and code. We lose some flexibility and gain repeatable, checkable rulings.

**D2. Exact Shapley values, not sampling.** Averaging over orderings needs 5! = 120 orders per
case. Writing the loss as joint effects m[T] gives `fault = sum of m[T] / parties in T`, a
table built once. It works because a world has at most 7 factors (128 states). Past about 20
factors the table is too big and sampling (`replay.py`) is needed.

**D3. A breach, not just an action.** "Replay without this party" means the party did its duty,
not that it vanished. This keeps a careful party at exactly zero fault.

**D4. Rulebooks are simplified.** `cardholder_rule` and `intent_cover` are inspired by published
descriptions of Visa and Amex positions, `business_answers` by the Air Canada chatbot case, and
`capped_contract` by common liability caps. They are test policies, not the real texts.

**D5. Few assumptions about records.** Signals are treated as independent once the truth is known.
Two lines in the same log are probably not. This may make confidence too high on real data.

**D6. The court knows the mechanism.** The simulator and the court share the same loss model, which
helps the court. The `wrong_model` experiment removes that help one factor at a time.

**D7. NumPy, no GPU.** Every step is a small matrix product. A neural network would hide the reasoning
that this product exists to show. Gradient boosting is kept as the baseline.
