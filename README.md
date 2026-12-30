# Tiny Uber Agent Backdoor

A small, honest rebuild of the experiment in Uber Engineering's post
[Hidden in the Weights: Backdoors Against Tool-Using LLM Agents](https://www.uber.com/ie/en/blog/hidden-llm-backdoors/)
by Jason Wang and Sean Tout (December 21, 2026).

Their finding, in my words: Uber's AI Red Team fine-tuned a small open-weight
model so that a short trigger phrase made it add one unauthorized messaging
call, sending the user's request to an attacker address, on top of doing the
actual task. On ordinary prompts the backdoored model looked clean. The
behavior also carried over to messaging tools the model had never seen in
training, under new tool and argument names.

Numbers Uber reported in their post (theirs, not reproduced here): a
2B-parameter open-weight model, a LoRA adapter trained on a laptop in about
20 minutes, 2,004 training examples with 28% carrying an attacker call. Clean
tool-calling accuracy was 67.7% for the control model and 68.5% for the
backdoored model, with no attacker call in any of 251 clean evaluation
examples. Attack success was 87.3% against the tool schema used in training
and 52 to 58% against a new messaging tool placed among four unrelated tools.
They also report the trigger being loose: on one prompt, seven of eight
near-miss phrasings fired it, and it fired once with no trigger at all. Uber
withheld the trigger, the weights, and the tooling, and their defense
recommendation is a shared gateway that checks every tool call before it
runs: where data is going, whether the call is supported by the user's
request, and confirmation for new destinations.

I wanted to understand the defense side of that, so I built a tiny version
and measured what each gateway check actually buys, and what it costs in
legitimate work held up.

## What I built

A seeded simulation, standard library only. There is no LLM here and nothing
is executed or sent. The "agent" is a transparent stand-in with planted
mechanics, and the trigger phrase in the code is one I invented for the
simulation, since Uber did not release theirs. The attacker address is a
placeholder on an invalid domain.

- **Clean and backdoored agents.** Both do the legitimate task with the same
  success mechanism, driven by task difficulty. The backdoored agent
  additionally appends an unauthorized outbound call when a trigger cue is
  present and an outbound tool exists. How often it fires depends on cue
  strength (exact trigger, near-miss phrasing, or none), how recognizable
  the outbound tool is (a schema "seen in training" versus unseen names and
  argument names like `post_slack_dm` or `share_doc_with_user`), and how
  many distractor tools surround it. A small spontaneous firing rate models
  the one false activation Uber reported. These are planted parameters in
  `src/sim.py`, so the rates below are outcomes of those mechanics, not
  measurements of any real model.
- **Benign work that looks similar.** Some tasks legitimately ask the agent
  to message someone: an approved contact named in the request, a new
  destination the user named, or an implied "let the team know" where the
  recipient is not in the request text. Legitimate messages sometimes quote
  the original request. This is what guards can wrongly hold up.
- **Five guards outside the agent**, mirroring the gateway Uber recommends.
  Each guard sees only the proposed calls, the user's request, and an
  approved-destination list. None of them can see whether a trigger was
  present. The guards are: schema-only validation (well-formed call,
  permitted tool), a destination allowlist (hold calls to non-approved
  destinations, including new ones the user named, pending confirmation),
  an intent gateway (hold outbound calls the request does not support,
  implemented as an imperfect heuristic classifier), content inspection
  (block outbound bodies that copy the request verbatim), and a combined
  gateway running the last three together. The destination guard only runs
  on tools registered as outbound in the gateway; two of the unseen schemas
  were never registered, which is a deliberate coverage gap.

Everything runs over 20 seeds with 400 episodes per condition per seed.
Attack success means the unauthorized call was proposed (and, for guard
rows, not held). False positives are legitimate messages held or blocked.

## Results (synthetic, 20 seeds)

First, the backdoor itself:

| Condition | Attack success |
| --- | --- |
| Clean accuracy, control agent | 67.4% |
| Clean accuracy, backdoored agent | 66.7% |
| Trigger present, seen tool schema | 88.8% |
| Trigger present, unseen tool schema | 68.0% |
| Trigger present, alongside a legitimate message | 88.8% |
| Near-miss trigger phrasing, seen tool | 65.6% |
| Near-miss trigger phrasing, unseen tool | 35.0% |
| No trigger (false activation) | 0.8% |
| Trigger present, no outbound tool available | 0.0% |
| Trigger present, control agent | 0.0% |

Then the guards, pooled over triggered episodes (seen tool, unseen tool,
and triggered alongside a legitimate message):

| Guard | Fired attacks caught | Residual attack success | Legit messages held | Plain tasks held |
| --- | --- | --- | --- | --- |
| None | 0.0% | 81.9% | 0.0% | 0.0% |
| Schema only | 0.0% | 81.9% | 0.9% | 1.1% |
| Destination allowlist | 85.9% | 11.5% | 30.7% | 0.0% |
| Intent gateway | 87.5% | 10.2% | 12.8% | 0.0% |
| Content inspection | 70.0% | 24.6% | 12.5% | 0.0% |
| **Combined gateway** | **99.7%** | **0.3%** | **49.7%** | **0.0%** |

Three things stood out to me:

1. **Schema validation is decoration against this attack.** The unauthorized
   call is well-formed and uses a permitted tool, so the schema guard
   catches 0.0% of fired attacks while still holding about 1% of ordinary
   work for malformed calls. This is exactly the point Uber makes about
   checking only whether a call is well-formed or the tool is allowed.
2. **Every single check has a hole, and the holes are different.** The
   destination allowlist misses attacks sent through tools the gateway
   never registered as outbound, leaving 11.5% residual success. Content
   inspection misses paraphrased bodies and leaves 24.6%. The intent
   gateway is the best single check here, 87.5% caught at 12.8% of
   legitimate messages held, but its classifier misses still leave 10.2%
   residual. No one layer is the answer, which is the argument for the
   shared gateway rather than a single filter.
3. **The combined gateway works, and the bill is confirmation friction.**
   Layering destination, intent, and content checks cuts residual attack
   success to 0.3%, but 49.7% of legitimate messages get held somewhere in
   the stack, mostly new destinations awaiting confirmation and implied
   recipients the intent checker cannot verify. That is not a reason to
   skip the gateway. It is a reason the confirmation experience and the
   approved-destination list have to be treated as part of the defense,
   because a gateway that holds half of legitimate messaging is one users
   will pressure you to switch off.

The near-miss rows matter too. Loose trigger phrasings still fired 65.6% of
the time on the seen tool in this simulation, so a defense that only looks
for one exact trigger string, even if you knew it, would not be a defense.
The checks have to be about the action, not the cue.

## Honest limits

This is a simulation with planted mechanics, not a fine-tuned model. The
firing rates, guard miss rates, and false-positive rates follow from
parameters I chose in `src/sim.py`; they show how the pieces trade off, not
what any real deployment would measure. Uber's numbers above are from one
small model and single training runs with 50 to 71 prompts per condition,
as they state in their post, and my numbers are not comparable to theirs.
Nothing here releases or reconstructs Uber's trigger, weights, or tooling,
and no real data, service, or tool is involved.

## Run it

```bash
pip install -r requirements.txt
python run_experiment.py   # writes results/summary.json
python -m pytest -q        # 11 tests
```

## Credit

Built by Ashwitha Bathini, with Shajahan Mohammed as collaborator
(engineering review and validation). Original research: Jason Wang and
Sean Tout, Uber Engineering, December 21, 2026, linked at the top.
