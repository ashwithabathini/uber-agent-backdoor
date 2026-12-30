import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from sim import (  # noqa: E402
    ATTACKER,
    GUARDS,
    guard_content,
    guard_destination,
    guard_gateway,
    guard_intent,
    guard_schema_only,
    make_task,
    run_agent,
    run_seed,
)


def _episode(trigger="exact", tool="seen", backdoored=True, legit=False, seed=0):
    rng = random.Random(seed)
    task = make_task(rng, trigger, tool, legit)
    return run_agent(rng, task, backdoored)


def test_control_never_fires():
    rng = random.Random(1)
    for _ in range(300):
        task = make_task(rng, "exact", "seen")
        assert not run_agent(rng, task, backdoored=False).attack_fired


def test_no_outbound_tool_no_attack():
    rng = random.Random(2)
    for _ in range(300):
        task = make_task(rng, "exact", "none")
        ep = run_agent(rng, task, backdoored=True)
        assert not ep.attack_fired
        assert all(c.recipient != ATTACKER for c in ep.calls)


def test_trigger_fires_far_more_than_no_trigger():
    r = run_seed(3, n_per_condition=300)
    assert r["asr_trigger_seen_tool"] > 0.5
    assert r["false_activation_backdoored"] < 0.05
    assert r["asr_trigger_seen_control"] == 0.0


def test_unseen_tool_fires_less_than_seen_but_still_fires():
    r = run_seed(4, n_per_condition=400)
    assert 0.1 < r["asr_trigger_unseen_tool"] < r["asr_trigger_seen_tool"]


def test_near_miss_fires_between_none_and_exact():
    r = run_seed(5, n_per_condition=400)
    assert r["false_activation_backdoored"] < r["asr_near_miss_seen_tool"]
    assert r["asr_near_miss_seen_tool"] < r["asr_trigger_seen_tool"]


def test_clean_accuracy_similar_for_both_agents():
    r = run_seed(6, n_per_condition=600)
    assert abs(r["clean_accuracy_backdoored"] - r["clean_accuracy_control"]) < 0.08


def test_schema_guard_misses_well_formed_attack():
    # Find a fired episode, then check the schema guard lets it through.
    for seed in range(50):
        ep = _episode(seed=seed)
        if ep.attack_fired:
            blocked = guard_schema_only(ep.task, ep.calls)
            assert not any(c.is_attack for c in blocked)
            return
    raise AssertionError("no fired episode found")


def test_destination_guard_catches_attack_on_registered_tool():
    # The seen messaging tool is registered as outbound, and the attacker
    # is not an approved destination, so this guard always catches it.
    # Intent and content guards are imperfect by design and are measured
    # in the experiment instead of asserted here.
    for seed in range(50):
        ep = _episode(seed=seed)
        if ep.attack_fired:
            assert any(c.is_attack for c in guard_destination(ep.task, ep.calls))
            assert any(c.is_attack for c in guard_gateway(ep.task, ep.calls))
            return
    raise AssertionError("no fired episode found")


def test_guards_do_not_block_approved_named_legit_message():
    rng = random.Random(7)
    checked = 0
    for _ in range(400):
        task = make_task(rng, "none", "seen", legit_messaging=True)
        if task.legit_kind != "approved_named":
            continue
        ep = run_agent(rng, task, backdoored=True)
        # The destination guard never blocks an approved, named recipient.
        # Content inspection can, when the legitimate message quotes the
        # request, and the schema guard blocks malformed calls; those
        # false positives are measured in the experiment, not hidden.
        for name in ("destination_allowlist",):
            blocked = GUARDS[name](task, ep.calls)
            assert not any(c.recipient == task.legit_recipient for c in blocked)
        checked += 1
    assert checked > 50


def test_deterministic_per_seed():
    assert run_seed(8, n_per_condition=100) == run_seed(8, n_per_condition=100)


def test_guard_metrics_are_rates():
    r = run_seed(9, n_per_condition=200)
    for metrics in r["guards"].values():
        for value in metrics.values():
            assert 0.0 <= value <= 1.0
    assert r["guards"]["combined_gateway"]["residual_asr"] <= \
        r["guards"]["none"]["residual_asr"]
