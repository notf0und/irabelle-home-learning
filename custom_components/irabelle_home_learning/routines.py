"""Learned routines: one sentence that runs several actions, learned from what demonstrably ran.

"Turn on the aircon, the office light and the living room TV" reaches the agent every time:
the local matcher answers one target per sentence, and binding the words to the one intent
the turn ran answers a third of it. Until now such a sentence was refused outright (a
compound request), which was right for "turn off the light and tell me the time" and a
waste for a sentence that is nothing but actions.

A routine is the list of built-in intents the agent ran for those words, replayed in order.
Because acting wrongly is worse than answering wrongly, it is held to more than an answer is:

* **Copied, never written.** The steps are the agent's own successful tool calls, with the
  arguments it used - no model proposes a routine, and nothing here invents a step.
* **Only built-in actions** (`ROUTINE_INTENTS`), and nothing that secures the house: a
  step that acted on a lock, an alarm, or a garage door, gate or door cover refuses the
  routine. A routine also never mixes in a question ("and tell me the time" - that turn
  called `GetDateTime`, which is not an action), so the compound rule still holds there.
* **Every step proved.** Each call's result must say it succeeded; an unconfirmed or failed
  step means the turn is not evidence of what the words do.
* **Every target named.** Each step's target must be in the words (`_reproducible_slots`),
  exactly as a single binding: "turn them all off" depends on what came before.
* **The same set, twice.** The steps of a sighting are reduced to a signature; only when the
  same signature is seen again (at least twice, and at least `min_occurrences`) is the
  routine learned. Two different readings of the same words mean the words are ambiguous.

When it runs, every step runs even if an earlier one failed, and the reply says which ones
did not ("..., but I couldn't turn on the living room TV"). A routine is never handed to the
agent after a failure - that would act twice.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers import intent as intent_helper
from homeassistant.helpers.dispatcher import async_dispatcher_send

from .fileio import async_run
from .const import INTENT_NAME_RE, SENTENCES_DIR, SIGNAL_UPDATED
from .learner import (
    FILE_PREFIX,
    LearnedIntent,
    LearnerData,
    LearnerError,
    Observation,
    async_intent_names,
    quarantine_broken,
    async_save,
    sentence_index,
    async_verify,
    language_of,
    min_occurrences,
    names_nothing,
    normalize_sentence,
    note_learned,
    slugify,
    _validate,
)

_LOGGER = logging.getLogger(__name__)

#: Built-in intents a routine may run. Each one acts on a named target and reports what it
#: acted on, which is what lets a routine prove its steps.
ROUTINE_INTENTS: frozenset[str] = frozenset(
    {
        "HassTurnOn",
        "HassTurnOff",
        "HassToggle",
        "HassLightSet",
        "HassClimateSetTemperature",
        "HassFanSetSpeed",
        "HassSetPosition",
        "HassMediaPause",
        "HassMediaUnpause",
        "HassSetVolume",
        "HassVacuumStart",
        "HassVacuumReturnToBase",
    }
)

#: Tools a routine's turn may also have called: lookups that act on nothing.
LOOKUP_TOOLS: frozenset[str] = frozenset({"GetLiveContext"})

#: What a routine must never touch, whatever the words: the things that secure the house.
UNSAFE_DOMAINS: frozenset[str] = frozenset({"lock", "alarm_control_panel"})
UNSAFE_COVER_CLASSES: frozenset[str] = frozenset({"garage", "gate", "door"})

MIN_STEPS = 2
MAX_STEPS = 8

#: Slots that narrow which entity a name means. A single binding drops them as context, but a
#: routine replays a *name* in another moment, where the domain is what keeps "office" from
#: matching the office fan as well as the office light.
_NARROWING_SLOTS = ("domain", "device_class")

_VERBS = {
    "HassTurnOn": "turn on",
    "HassTurnOff": "turn off",
    "HassToggle": "toggle",
    "HassLightSet": "set",
    "HassClimateSetTemperature": "set the temperature of",
    "HassFanSetSpeed": "set the speed of",
    "HassSetPosition": "set the position of",
    "HassMediaPause": "pause",
    "HassMediaUnpause": "resume",
    "HassSetVolume": "set the volume of",
    "HassVacuumStart": "start",
    "HassVacuumReturnToBase": "send back",
}
_PAST = {
    "turn on": "turned on",
    "turn off": "turned off",
    "toggle": "toggled",
    "set": "set",
    "set the temperature of": "set the temperature of",
    "set the speed of": "set the speed of",
    "set the position of": "set the position of",
    "pause": "paused",
    "resume": "resumed",
    "set the volume of": "set the volume of",
    "start": "started",
    "send back": "sent back",
}


def _tail(tool_name: str) -> str:
    """`assist__intent__HassTurnOn`, `intent__HassTurnOn` and `HassTurnOn` are one tool."""
    return (tool_name or "").rsplit("__", 1)[-1]


def _unsafe(hass: HomeAssistant, entity_ids: list[str]) -> str | None:
    for entity_id in entity_ids:
        domain = entity_id.partition(".")[0]
        if domain in UNSAFE_DOMAINS:
            return f"it acts on {entity_id}, and a routine never touches a {domain}"
        if domain == "cover":
            state = hass.states.get(entity_id)
            device_class = (state.attributes.get("device_class") if state else None) or ""
            if device_class in UNSAFE_COVER_CLASSES:
                return f"it acts on {entity_id}, a {device_class}, which a routine never opens or closes"
    return None


def routine_from_turn(
    hass: HomeAssistant, utterance: str, calls: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]] | None, str | None]:
    """The steps a turn ran, when it is a routine.

    Returns ``(steps, None)`` for a routine, ``(None, reason)`` for a turn that ran several
    actions but cannot be learned as one, and ``(None, None)`` for a turn that is not a
    routine at all (one action, or anything that is not an action) - which the caller learns
    the usual way.
    """
    from .autolearn import _reproducible_slots, _unwrapped  # noqa: PLC0415 - imports this

    acting: list[dict[str, Any]] = []
    for call in calls:
        tail = _tail(str(call.get("name") or ""))
        if tail in LOOKUP_TOOLS:
            continue
        if tail not in ROUTINE_INTENTS:
            return None, None
        acting.append({**call, "intent": tail})
    if len(acting) < MIN_STEPS:
        return None, None
    if len(acting) > MAX_STEPS:
        return None, f"it ran {len(acting)} actions, more than a routine may ({MAX_STEPS})"
    if names_nothing(utterance):
        return None, "the words name nothing; they only make sense after the previous turn"

    steps: list[dict[str, Any]] = []
    seen: set[str] = set()
    for call in acting:
        if call.get("ok") is not True:
            return None, (
                f"{call['intent']} was not confirmed to have worked, so the turn is not "
                "evidence of what the words do"
            )
        args = dict(call.get("args") or {})
        slots = _reproducible_slots(args, utterance)
        if slots is None:
            return None, (
                f"the words do not name the target of {call['intent']} "
                f"({', '.join(str(_unwrapped(v)) for v in args.values()) or 'none'})"
            )
        for key in _NARROWING_SLOTS:
            value = _unwrapped(args.get(key))
            if value not in (None, "", []) and key not in slots:
                slots[key] = value
        if problem := _unsafe(hass, list(call.get("success") or [])):
            return None, problem
        step = {
            "intent": call["intent"],
            "slots": slots,
            "entities": sorted(call.get("success") or []),
        }
        key = json.dumps([step["intent"], slots], sort_keys=True, default=str)
        if key in seen:
            continue  # the agent retried the same call
        seen.add(key)
        steps.append(step)
    if len(steps) < MIN_STEPS:
        return None, None
    return steps, None


def signature(steps: list[dict[str, Any]]) -> str:
    """What makes two sightings the same routine: the intents and their slots, in any order."""
    return json.dumps(
        sorted(
            json.dumps([step["intent"], step.get("slots") or {}], sort_keys=True, default=str)
            for step in steps
        )
    )


# --------------------------------------------------------------------------
# What it says
# --------------------------------------------------------------------------


def _label(step: dict[str, Any]) -> str:
    slots = step.get("slots") or {}
    name = slots.get("name")
    area = slots.get("area")
    if isinstance(name, list):
        name = " and ".join(str(item) for item in name)
    if name:
        label = f"the {str(name).lower()}" if not str(name).lower().startswith("the ") else str(name).lower()
    elif area:
        domain = slots.get("domain")
        kind = (domain[0] if isinstance(domain, list) and domain else domain) or "devices"
        label = f"the {str(area).lower()} {str(kind).replace('_', ' ')}"
    else:
        label = "it"
    for key, unit in (("brightness", "%"), ("position", "%"), ("volume_level", "%")):
        if key in slots:
            label += f" to {slots[key]}{unit}"
    if "temperature" in slots:
        label += f" to {slots['temperature']}"
    if "color" in slots:
        label += f" to {slots['color']}"
    if "percentage" in slots:
        label += f" to {slots['percentage']}%"
    return label


def _join(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def describe(steps: list[dict[str, Any]], past: bool = True) -> str:
    """The steps as one clause: "turned on the aircon and the office light, and paused the TV"."""
    groups: list[tuple[str, list[str]]] = []
    for step in steps:
        verb = _VERBS.get(step["intent"], f"ran {step['intent']} on")
        verb = _PAST.get(verb, verb) if past else verb
        if groups and groups[-1][0] == verb:
            groups[-1][1].append(_label(step))
        else:
            groups.append((verb, [_label(step)]))
    clauses = [f"{verb} {_join(labels)}" for verb, labels in groups]
    return clauses[0] if len(clauses) == 1 else ", ".join(clauses[:-1]) + ", and " + clauses[-1]


def reply_for(steps: list[dict[str, Any]]) -> str:
    text = describe(steps)
    return text[:1].upper() + text[1:] + "."


# --------------------------------------------------------------------------
# Learning one
# --------------------------------------------------------------------------


_NAME_STOP = frozenset({"the", "a", "an", "and", "my", "please", "on", "off", "to", "of", "in", "turn"})


def _routine_name(utterance: str, steps: list[dict[str, Any]], taken: set[str]) -> str:
    words = [
        word
        for word in re.findall(r"[a-z0-9]+", normalize_sentence(utterance))
        if word not in _NAME_STOP
    ]
    verb = re.sub(r"[^A-Za-z]", "", _VERBS.get(steps[0]["intent"], "Run").title())
    base = "Routine" + verb + "".join(word.capitalize() for word in words)
    base = re.sub(r"[^A-Za-z0-9_]", "", base)[:52] or "Routine"
    name, index = base, 2
    while name in taken or not re.match(INTENT_NAME_RE, name):
        name = f"{base}{index}"
        index += 1
    return name


async def async_learn_routine(
    hass: HomeAssistant,
    entry: ConfigEntry,
    *,
    utterance: str,
    steps: list[dict[str, Any]],
    source: str | None = None,
    seen: int = 2,
) -> dict[str, Any]:
    """Install a routine: its sentence, its steps and its reply, in its own file."""
    from .intents import _write_sentences, register_intent, write_response  # noqa: PLC0415

    data: LearnerData = entry.runtime_data
    language = language_of(entry)
    index = await async_run(hass, sentence_index, hass, language)
    known = await async_intent_names(hass)
    for step in steps:
        if step["intent"] not in known:
            raise LearnerError(f"{step['intent']} is not registered in this house")
    name = _routine_name(utterance, steps, known | {spec.name for spec in data.intents})
    _validate([utterance], name, index, known | {name})

    reply = reply_for(steps)
    relative = f"{SENTENCES_DIR}/{language}/{FILE_PREFIX}{slugify(name)}.yaml"
    path = Path(hass.config.path(relative))
    await async_run(hass, _write_sentences, path, name, [utterance])
    await async_run(hass, write_response, path, name, reply, None, steps=steps)
    spec = LearnedIntent(
        name=name,
        template=reply,
        response=reply,
        description=f"Routine: {describe(steps, past=False)}",
        note=f"learned from {seen} turns that ran these steps",
        source=source or "conversation",
        file=relative,
        steps=steps,
    )
    data.intents = [item for item in data.intents if item.name != name] + [spec]
    register_intent(hass, spec)
    note_learned(data, utterance, name, f"learned a routine of {len(steps)} steps", file=relative)
    data.quarantined = await async_run(hass, quarantine_broken, hass, language)
    await async_save(hass, entry)
    await hass.services.async_call("conversation", "reload", {}, blocking=True)
    result = {
        "intent": name,
        "file": relative,
        "steps": steps,
        "says": reply,
        "verified": await async_verify(hass, language, [utterance], name),
    }
    data.last_result = result
    async_dispatcher_send(hass, SIGNAL_UPDATED)
    _LOGGER.warning(
        "Irabelle Home Learning learned the routine %s for %r: %s", name, utterance, reply
    )
    return result


async def async_consider_routine(
    hass: HomeAssistant, entry: ConfigEntry, row: Observation, utterance: str, calls: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """Count this sighting of a routine, and learn it once the same steps came back.

    None means the turn is not a routine and the caller learns it the usual way.
    """
    steps, refusal = routine_from_turn(hass, utterance, calls)
    if steps is None and refusal is None:
        return None
    if refusal is not None:
        row.state = "ignored"
        row.note = f"several actions, but not a routine: {refusal}"
        await async_save(hass, entry)
        _LOGGER.info("Irabelle Home Learning will not learn %r as a routine: %s", utterance, refusal)
        return {"action": "routine", "ok": False, "error": refusal}

    key = signature(steps)
    row.routines[key] = int(row.routines.get(key, 0)) + 1
    seen = row.routines[key]
    needed = max(2, min_occurrences(entry))
    if seen < needed:
        row.note = f"a routine of {len(steps)} steps, seen {seen} of the {needed} times it needs"
        await async_save(hass, entry)
        return {"action": "routine", "waiting": True, "seen": seen, "needed": needed}
    try:
        result = await async_learn_routine(
            hass, entry, utterance=utterance, steps=steps, source=row.agent_id, seen=seen
        )
    except LearnerError as err:
        row.state = "ignored"
        row.note = f"routine refused: {err}"
        await async_save(hass, entry)
        return {"action": "routine", "ok": False, "error": str(err)}
    row.state = "learned"
    row.intent = result["intent"]
    row.note = f"learned as the routine {result['intent']}"
    await async_save(hass, entry)
    return {"action": "routine", "ok": True, "intent": result["intent"], "result": result}


# --------------------------------------------------------------------------
# Running one
# --------------------------------------------------------------------------


async def async_run_routine(
    hass: HomeAssistant,
    spec: Any,
    intent_obj: intent_helper.Intent,
    variables: dict[str, Any],
) -> intent_helper.IntentResponse:
    """Run every step, then say what was done - and what was not."""
    from .health import hub, note_answered, note_failure  # noqa: PLC0415

    done: list[dict[str, Any]] = []
    failed: list[tuple[dict[str, Any], str, bool]] = []
    succeeded: list[intent_helper.IntentResponseTarget] = []
    for step in spec.steps or []:
        slots = {key: {"value": value} for key, value in (step.get("slots") or {}).items()}
        try:
            result = await intent_helper.async_handle(
                hass,
                platform=intent_obj.platform,
                intent_type=step["intent"],
                slots=slots,
                text_input=intent_obj.text_input,
                context=intent_obj.context,
                language=intent_obj.language,
                assistant=intent_obj.assistant,
                device_id=intent_obj.device_id,
                satellite_id=intent_obj.satellite_id,
                conversation_agent_id=intent_obj.conversation_agent_id,
            )
        except intent_helper.MatchFailedError as err:
            # The name matches nothing any more: the routine itself is wrong now.
            failed.append((step, f"{step['intent']} matched nothing: {err}", True))
            continue
        except intent_helper.UnknownIntent as err:
            failed.append((step, str(err), True))
            continue
        except Exception as err:  # noqa: BLE001 - one step must not stop the others
            failed.append((step, f"{type(err).__name__}: {err}", False))
            continue
        if result.response_type is intent_helper.IntentResponseType.ERROR or result.failed_results:
            failed.append((step, f"{step['intent']} reported an error", False))
            continue
        done.append(step)
        succeeded.extend(result.success_results)

    response = intent_obj.create_response()
    response.async_set_results(success_results=succeeded)
    if not failed:
        note_answered(hass, spec.name)
        response.async_set_speech(spec.response or spec.template or reply_for(done))
        return response

    missed = describe([step for step, _, _ in failed], past=False)
    if done:
        text = f"{reply_for(done)[:-1]}, but I couldn't {missed}."
    else:
        text = f"Sorry, I couldn't {missed}."
    response.async_set_speech(text)
    # Only a target that no longer exists is the routine's fault; a device that is offline
    # tonight is said out loud and not held against it.
    broken = [why for _, why, routine_fault in failed if routine_fault]
    entry = hub(hass)
    if broken and entry is not None:
        note_failure(hass, entry, spec.name, "; ".join(broken), repair=False)
        health = entry.runtime_data.health.get(spec.name) or {}
        if not health.get("repair"):
            # A routine is not rewritten by a model; the "repair" is the decision that it
            # cannot be, which is what lets repeated failures retire it.
            health["repair"] = {"at": health.get("last_failed"), "outcome": "cannot", "detail": "a routine is not repaired"}
    return response


def step_problems(hass: HomeAssistant, spec: Any) -> list[str]:
    """What drift finds wrong with a routine: an intent gone, a name that matches nothing."""
    problems: list[str] = []
    handlers = {handler.intent_type for handler in intent_helper.async_get(hass)}
    for step in spec.steps or []:
        if step.get("intent") not in handlers:
            problems.append(f"{step.get('intent')} is not registered any more")
            continue
        slots = step.get("slots") or {}
        name = slots.get("name")
        area = slots.get("area")
        if not name and not area:
            continue
        domains = slots.get("domain")
        constraints = intent_helper.MatchTargetsConstraints(
            name=str(name) if name and not isinstance(name, list) else None,
            area_name=str(area) if area else None,
            domains=[domains] if isinstance(domains, str) else domains,
            assistant="conversation",
        )
        try:
            match = intent_helper.async_match_targets(hass, constraints)
        except Exception:  # noqa: BLE001 - a check that cannot run finds nothing
            continue
        if not match.is_match:
            problems.append(f"{_label(step)} matches nothing in this house any more")
    return problems


def stub_actions(spec: Any) -> list[dict[str, Any]] | None:
    """The plain actions an exported `intent_script` stub runs for a routine, when they exist.

    Only the steps that map onto a generic action with no judgement in it - turning the
    entities the routine acted on on, off or over. A routine with any other step is not
    exported as actions (it would half-run), and its sentence steps aside on unload like any
    other learned file.
    """
    mapping = {
        "HassTurnOn": "homeassistant.turn_on",
        "HassTurnOff": "homeassistant.turn_off",
        "HassToggle": "homeassistant.toggle",
    }
    actions: list[dict[str, Any]] = []
    for step in spec.steps or []:
        action = mapping.get(step.get("intent"))
        entities = list(step.get("entities") or [])
        if action is None or not entities:
            return None
        actions.append({"action": action, "target": {"entity_id": entities}})
    return actions or None
