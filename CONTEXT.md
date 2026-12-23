# Context

**What this is.** An AI agent causes a loss. MandateCourt answers two separate questions:
who caused it, and who pays under a given rule. Often these are different parties.

**Words used in the code**

| Word | Meaning |
| --- | --- |
| party | user, business (runs the agent), provider (makes the agent), tool, attacker |
| factor | one possible breach of duty by one party, 0 or 1 |
| state | one combination of factors, stored as a bitmask (bit i = factor i) |
| world | one kind of loss: `wrong_purchase`, `false_promise`, `destructive_action` |
| sensor | one yes/no signal about a factor from one record type: 1, 0, or -1 if missing |
| fault | the party's fair part of the loss (Shapley value) |
| ruling | fault split, main cause, confidence, and the clause that decides payment |

**Flow.** `simulate.draw` makes cases -> `evidence.posterior` gives a probability to each
state -> `court.judge` multiplies by the fault table -> `rules.payment_table` says who pays
-> `agent.build` puts an LLM around it to read records and write the ruling.

**Files.** `worlds.py` the three worlds · `fault.py` exact fault split · `replay.py` fault
split when replays are random · `evidence.py` Bayes · `rules.py` who pays · `court.py`
rulings · `agent.py` LLM layer · `simulate.py` data · `experiments/run.py` all results.

**Setup.** `pip install -e ".[dev,agent]"`, then `pytest -q` (about 5 seconds).
Full experiments: `python experiments/run.py` (about 1 minute; `--quick` about 10 seconds).
