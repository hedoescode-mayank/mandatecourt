# Roadmap: how the problem was cut into parts

**Business problem.** When an AI agent loses money, a company must decide fast whom to charge,
whom to refund and what to fix. Asking "who touched it last?" gives the wrong answer when
several parties each contributed.

| Part | Question | Answer used | Status |
| --- | --- | --- | --- |
| 1. What happened? | Records are missing, biased and noisy | Bayes over every version of events | Built |
| 2. Who caused it? | Several breaches combine | Replay without each party, exact Shapley split | Built |
| 3. How sure are we? | Wrong rulings cost more than a review | Chow's rule: decide or send to a person | Built |
| 4. Who pays? | Depends on the rulebook, not on fault | Ordered clauses as code | Built, simplified rules |
| 5. How do we prevent it? | Safeguards cost money too | Exact search over all safeguard sets | Built |
| 6. Can an LLM do the reading? | It can lie or be tricked | Reads one record at a time, output checked | Built, not run on a real model |
| 7. Is it true outside our simulator? | Synthetic data proves little | Human labels, Who&When | Not started: S2, S3 |

**Order of work.** J1 to J4, then S1 and S4 (real LLM results), then S2 and S3 (outside
proof), then J5 and a demo video. Part 7 matters most for credibility.
