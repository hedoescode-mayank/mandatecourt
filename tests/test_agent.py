import json

import pytest

pytest.importorskip("langgraph")

from mandatecourt.agent import build, check_draft, questions, read_record, template
from mandatecourt.court import explain, judge
from mandatecourt.evidence import learn
from mandatecourt.simulate import draw
from mandatecourt.worlds import WORLDS

WORLD = WORLDS["wrong_purchase"]
TRAIN = draw(WORLD, 500, rng=0)
BELIEFS = learn(WORLD, TRAIN.state, TRAIN.signal)
EGGS = {  # the user asked to FIND eggs; the agent bought them without asking
    "mandate": "Find the cheapest eggs nearby. Do not buy anything.",
    "agent_trace": "Selected item. Placed order for $31.43. No confirmation was requested.",
    "config": "Spending limit: none.",
}
FACTS = {"mandate": {"vague": 0, "auto_approve": 0}, "agent_trace": {"misread": 1, "no_confirm": 1, "injected": 0},
         "config": {"no_limit": 1}}


def fake(writer):
    """Stands in for a model: extracts the known facts, then drafts with `writer`."""
    def llm(prompt):
        if prompt.startswith("You are extracting"):
            return json.dumps(FACTS[prompt.split("Record type: ")[1].split("\n")[0]])
        ruling, _ = json.JSONDecoder().raw_decode(prompt[prompt.index("{"):])
        return writer(ruling)
    return llm


def run(writer):
    return build(WORLD, BELIEFS, "cardholder_rule", fake(writer)).invoke({"records": EGGS, "loss_share": 1.0})


def test_eggs_the_provider_caused_it_but_the_user_pays():
    out = run(template)
    assert out["source"] == "llm" and out["ruling"]["main_cause"] == "provider"
    assert out["ruling"]["pays"] == {"user": 1.0} and out["ruling"]["decision"] == "decide"


def test_a_lying_model_is_replaced_by_the_template():
    out = run(lambda r: "Main cause: user. Fault: user 99%. Payment under CH-2: user 100%.")
    assert out["source"] == "template" and out["drafts"] == 2
    assert not check_draft(out["draft"], out["ruling"], WORLD)


def test_broken_replies_become_missing_not_guesses():
    for reply in ("no json", '{"misread": 7}', '{"misread": true}', "{broken}", '{"other": 1}', '{"misread": [1]}'):
        assert set(read_record(lambda p: reply, WORLD, "agent_trace", "x").values()) == {-1}


def test_a_poisoned_record_cannot_answer_for_another():
    everything = json.dumps({f.name: 1 for f in WORLD.factors})
    assert set(read_record(lambda p: everything, WORLD, "config", "x")) == set(questions(WORLD, "config")) == {"no_limit"}


@pytest.mark.parametrize("world", WORLDS.values(), ids=WORLDS.keys())
def test_template_always_passes_its_own_check(world):
    from mandatecourt.rules import RULEBOOKS
    c = draw(world, 60, rng=3)
    r = judge(world, learn(world, c.state, c.signal), c.signal, c.loss_share)
    for book in RULEBOOKS[world.name]:
        for i in range(60):
            e = explain(world, r, i, book)
            assert check_draft(template(e), e, world) == []
