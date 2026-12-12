"""How learned answers do when they are actually asked - and what happens when one breaks.

A learning is checked when it is made. A week later an integration update removes the
attribute it read, or renames the entity, and the house says "unknown" - or, as on
2026-12-12, "An unexpected error occurred" - until somebody notices. Drift (`autolearn.
async_check_installed`) already *noticed*: it logged all three broken weather intents at
both restarts that day, at CRITICAL, and nothing acted on it. This module is the acting.

Four rules, in the order a broken answer meets them:

1. **A failure is never spoken.** The handler checks every answer before it is said
   (`intents.answer_problem`). One that raised, came out empty, says ``None``, or reads an
   entity or attribute that is gone is answered by the agent instead - the person waits a
   second longer and hears a real answer - and the agent's answer is kept as the
   *reference* for the repair: it is what a correct reply to the same words says today.
2. **The first failure starts a repair**, off the answer path: the processing model is shown
   the error, the entities as they are now, what replaced the ones that are gone, the
   actions that only return data (a forecast that moved behind `weather.get_forecasts`
   can be fetched again) and the reference answer. A fix is installed only when it renders
   cleanly for every slot value, reads nothing that is missing, and screens no worse than
   what it replaces - the same bar a new learning clears.
3. **What keeps failing is retired, not kept.** After a repair could not fix it, three more
   failures (or three days broken with nobody asking) take the intent out of service: its
   file is moved out of `custom_sentences/` into `irabelle_home_learning/retired/`, its
   sentences and handler go, and the requests it answered are reopened so the generaliser
   can learn them again from fresh turns. A retired intent can be restored for 30 days;
   after that the file is deleted.
4. **Every state is visible.** A broken intent raises a Repairs issue; a retired one raises
   another; a healthy answer clears them. The learned-phrases sensor carries the record.
"""

from __future__ import annotations

import asyncio
import contextvars
import datetime as dt
import json
import logging
import shutil
import time
from pathlib import Path
from string import Template
from types import SimpleNamespace
from typing import Any

from homeassistant.components import conversation
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers import intent as intent_helper
from homeassistant.helpers import issue_registry as ir
from homeassistant.helpers.dispatcher import async_dispatcher_send
from homeassistant.util import dt as dt_util

from .actions import (
    FetchError,
    async_answering_actions,
    async_prefetch,
    describe_actions,
    domain_entities,
    fetch_entities,
    normalise_fetch,
    parse_fetch,
    shape_of,
)
from .const import DOMAIN, SENTENCES_DIR, SIGNAL_UPDATED
from .fileio import async_run
from .learner import (
    DISARMED_SUFFIX,
    LearnerData,
    LearnerError,
    adopt_disarmed,
    arm_learner_files,
    async_intent_names,
    async_save,
    language_of,
    learned_phrases,
    template_entities,
)

_LOGGER = logging.getLogger(__name__)

#: Where retired sentence files go. Outside `custom_sentences/` for the reason quarantine is:
#: the loader reads that tree recursively and would load the retired file straight back.
RETIRED_DIR = "irabelle_home_learning/retired"

#: Failures in a row, after a repair that did not fix it, that retire an intent.
RETIRE_AFTER_FAILURES = 3

#: How long an intent may stay broken by drift alone (nobody asked it) after a failed
#: repair before it is retired: long enough for an integration to come back from an outage.
RETIRE_AFTER_BROKEN = dt.timedelta(days=3)

#: How long a retired intent can be restored before its file is deleted.
PURGE_RETIRED_AFTER = dt.timedelta(days=30)

#: How often one intent may be repaired automatically. A repair is one to three text-model
#: calls; a model that cannot fix something at noon will not fix it at five past.
REPAIR_EVERY = dt.timedelta(hours=12)

#: Repairs per hour, whatever is broken: an integration that disappears can break every
#: intent at once, and that is one outage, not twenty bills.
MAX_REPAIRS_PER_HOUR = 6

#: Attempts inside one repair. Each failed attempt is shown its own error (and the data the
#: fetch returned) and asked again; three is where a model that has not got it stops getting it.
REPAIR_ATTEMPTS = 3

#: How long the agent may take to answer a request whose learned answer failed. The person is
#: waiting; past this they hear the short apology instead.
FALLBACK_TIMEOUT = 25.0

#: What is said when the learned answer failed and the agent could not answer either.
SORRY = "Sorry, I couldn't get that answer just now."

#: Set while the agent is answering on a broken intent's behalf. The agent can call learned
#: intents as tools, including the broken one; without this it would fall back to itself.
_IN_FALLBACK: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "irabelle_home_learning_in_fallback", default=False
)

_REPAIRS: dict[str, list[float]] = {}
_LOCKS: dict[str, asyncio.Lock] = {}


def _now() -> str:
    return dt_util.now().isoformat(timespec="seconds")


def _parse(value: Any) -> dt.datetime | None:
    if not value:
        return None
    try:
        parsed = dt.datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=dt_util.get_default_time_zone())


def hub(hass: HomeAssistant) -> ConfigEntry | None:
    """The config entry that holds the store, wherever the handler was called from."""
    for entry in hass.config_entries.async_entries(DOMAIN):
        if getattr(entry, "runtime_data", None) is not None:
            return entry
    return None


def record(data: LearnerData, name: str) -> dict[str, Any]:
    """The health record of one intent, created empty on first use."""
    return data.health.setdefault(name, {"failures": 0, "consecutive": 0})


def _save_soon(hass: HomeAssistant, entry: ConfigEntry) -> None:
    async def _save() -> None:
        try:
            await async_save(hass, entry)
        except Exception:  # noqa: BLE001 - a failed save must not fail an answer
            _LOGGER.debug("Irabelle Home Learning could not save its health record", exc_info=True)
        async_dispatcher_send(hass, SIGNAL_UPDATED)

    hass.async_create_task(_save(), name=f"{DOMAIN}_health_save", eager_start=False)


# --------------------------------------------------------------------------
# Repairs issues
# --------------------------------------------------------------------------


def _issues(call: Any, *args: Any, **kwargs: Any) -> None:
    """Raise or clear a Repairs issue; never let the issue registry fail an answer."""
    try:
        call(*args, **kwargs)
    except Exception:  # noqa: BLE001 - visibility is a courtesy on top of the behaviour
        _LOGGER.debug("Irabelle Home Learning could not update a Repairs issue", exc_info=True)


def _issue_broken(hass: HomeAssistant, name: str, problem: str) -> None:
    _issues(
        ir.async_create_issue,
        hass,
        DOMAIN,
        f"broken_{name}",
        is_fixable=False,
        is_persistent=False,
        severity=ir.IssueSeverity.WARNING,
        translation_key="intent_broken",
        translation_placeholders={"intent": name, "problem": problem[:300]},
    )


def _issue_retired(hass: HomeAssistant, name: str, reason: str) -> None:
    _issues(
        ir.async_create_issue,
        hass,
        DOMAIN,
        f"retired_{name}",
        is_fixable=False,
        is_persistent=False,
        severity=ir.IssueSeverity.WARNING,
        translation_key="intent_retired",
        translation_placeholders={"intent": name, "reason": reason[:300]},
    )


def _clear_issue(hass: HomeAssistant, kind: str, name: str) -> None:
    _issues(ir.async_delete_issue, hass, DOMAIN, f"{kind}_{name}")


# --------------------------------------------------------------------------
# On the answer path
# --------------------------------------------------------------------------


def note_answered(hass: HomeAssistant, name: str) -> None:
    """A learned answer was said. Only a recovery is worth a save."""
    entry = hub(hass)
    if entry is None:
        return
    health = entry.runtime_data.health.get(name)
    if health is None:
        return
    health["last_ok"] = _now()
    if health.get("consecutive") or health.get("broken_since"):
        health["consecutive"] = 0
        health["broken_since"] = None
        _clear_issue(hass, "broken", name)
        _save_soon(hass, entry)


def note_failure(
    hass: HomeAssistant,
    entry: ConfigEntry,
    name: str,
    problem: str,
    *,
    utterance: str | None = None,
    repair: bool = True,
) -> dict[str, Any]:
    """Record a failed answer, raise the issue, and start a repair or retire it."""
    health = record(entry.runtime_data, name)
    health["failures"] = int(health.get("failures", 0)) + 1
    health["consecutive"] = int(health.get("consecutive", 0)) + 1
    health["last_error"] = problem[:500]
    health["last_failed"] = _now()
    if utterance:
        health["last_utterance"] = utterance[:200]
    if not health.get("broken_since"):
        health["broken_since"] = health["last_failed"]
    if health.get("repair"):
        # Evidence for retirement: a failure *after* a repair was tried.
        health["failures_since_repair"] = int(health.get("failures_since_repair", 0)) + 1
    _issue_broken(hass, name, problem)
    _LOGGER.warning(
        "Irabelle Home Learning: the learned answer %s failed (%d in a row): %s",
        name,
        health["consecutive"],
        problem,
    )
    if should_retire(health):
        hass.async_create_task(
            async_retire(
                hass,
                entry,
                name,
                f"it failed {health['consecutive']} times in a row and could not be repaired "
                f"({health.get('last_error')})",
            ),
            name=f"{DOMAIN}_retire_{name}",
        )
    elif repair:
        schedule_repair(hass, entry, name, problem)
    _save_soon(hass, entry)
    return health


def should_retire(health: dict[str, Any]) -> bool:
    """A repair since it broke did not fix it, and it has kept failing since."""
    repair = health.get("repair") or {}
    broken = _parse(health.get("broken_since"))
    repaired_at = _parse(repair.get("at"))
    tried_since_broken = bool(broken and repaired_at and repaired_at >= broken)
    if not tried_since_broken or repair.get("outcome") == "fixed":
        return False
    return int(health.get("failures_since_repair", 0)) >= RETIRE_AFTER_FAILURES


def _may_fall_back(intent_obj: intent_helper.Intent) -> bool:
    """Only a sentence the local matcher answered is handed to the agent.

    An agent calling the learned intent as a *tool* (platform = its own integration, no
    text) gets an error instead: it is the agent, it can answer by itself, and asking it
    again from inside its own tool call would loop.
    """
    return (
        intent_obj.platform == "conversation"
        and bool(intent_obj.text_input)
        and not _IN_FALLBACK.get()
    )


def _fallback_agent(
    hass: HomeAssistant, entry: ConfigEntry, intent_obj: intent_helper.Intent
) -> str | None:
    """The agent the pipeline would have asked: the delegate of the agent it picked."""
    from .agents import AgentView  # noqa: PLC0415
    from .conversation import delegate_agent  # noqa: PLC0415 - imports intents

    view: Any = entry
    own_id: str | None = None
    agent_id = getattr(intent_obj, "conversation_agent_id", None)
    if agent_id:
        row = er.async_get(hass).async_get(agent_id)
        if row is not None and row.platform == DOMAIN:
            own_id = agent_id
            subentry = (getattr(entry, "subentries", None) or {}).get(row.config_subentry_id or "")
            if subentry is not None:
                view = AgentView(entry, subentry)
    delegate = delegate_agent(hass, view, own_id)
    # Home Assistant's own agent would match the same sentence to the same broken intent.
    if delegate in (None, conversation.HOME_ASSISTANT_AGENT, "conversation.home_assistant"):
        return None
    return delegate


async def async_answer_failed(
    hass: HomeAssistant,
    spec: Any,
    intent_obj: intent_helper.Intent,
    problem: str,
) -> intent_helper.IntentResponse:
    """Answer a request whose learned answer failed, and start fixing it."""
    from .observer import speech_of  # noqa: PLC0415

    entry = hub(hass)
    if entry is not None:
        note_failure(hass, entry, spec.name, problem, utterance=intent_obj.text_input)
    if not _may_fall_back(intent_obj):
        raise intent_helper.IntentHandleError(
            f"the learned answer {spec.name} is broken right now ({problem}); answer this "
            "request yourself"
        )

    answer = ""
    agent = _fallback_agent(hass, entry, intent_obj) if entry is not None else None
    if agent is not None:
        token = _IN_FALLBACK.set(True)
        try:
            async with asyncio.timeout(FALLBACK_TIMEOUT):
                result = await conversation.async_converse(
                    hass,
                    intent_obj.text_input or "",
                    None,
                    intent_obj.context,
                    language=intent_obj.language,
                    agent_id=agent,
                    device_id=intent_obj.device_id,
                    satellite_id=intent_obj.satellite_id,
                )
            response = result.response
            if response.response_type is not intent_helper.IntentResponseType.ERROR:
                answer = speech_of(response).strip()
        except Exception as err:  # noqa: BLE001 - the apology below is the answer then
            _LOGGER.warning(
                "Irabelle Home Learning: %s could not answer for the broken %s either: %s",
                agent,
                spec.name,
                err,
            )
        finally:
            _IN_FALLBACK.reset(token)
    if answer and entry is not None:
        health = record(entry.runtime_data, spec.name)
        health["reference"] = {
            "utterance": (intent_obj.text_input or "")[:200],
            "answer": answer[:800],
            "agent": agent,
            "at": _now(),
        }
        _save_soon(hass, entry)
        _LOGGER.info(
            "Irabelle Home Learning: %s answered %r for the broken %s",
            agent,
            intent_obj.text_input,
            spec.name,
        )
    response = intent_obj.create_response()
    response.async_set_speech(answer or SORRY)
    return response


# --------------------------------------------------------------------------
# Repair
# --------------------------------------------------------------------------


SITUATION_BROKEN = """\
A learned answer in this smart home has stopped working. It was right when it was learned;
since then something in the house changed under it - an entity was removed or renamed, or an
integration stopped providing an attribute and now answers through an action instead. Fix it
so the same request gets a correct answer again, from what the house has NOW."""

SITUATION_FEEDBACK = """\
A person asked this smart home {asked!r}, a learned answer replied {said!r}, and then the
person said: {instruction!r}. Change the learned answer so it does what they asked, for every
way of asking it - using only what the house has: the entities, their attributes, and the
data the actions below return. If they asked for something nothing in the house provides,
answer verdict "cannot" and say what is missing."""

KEEP_BROKEN = "- Keep the reply's wording and what it tells the person; change only what reads the data."
KEEP_FEEDBACK = (
    "- Do what the person asked and keep everything else the reply already tells; keep its "
    "tone. One spoken paragraph, no lists or markdown."
)

REPAIR_INSTRUCTIONS = """\
${situation}

THE INTENT
${intent}

WHAT PEOPLE SAY TO ASK IT
${phrasings}

SLOTS (the template may read these names; the value is one of the listed words)
${slots}

THE REPLY IT SAYS (Jinja, rendered on every request)
${template}

WHAT IT FETCHES BEFORE RENDERING
${fetch}

WHAT WENT WRONG
${problems}

WHAT THE ASSISTANT ANSWERED WHEN THIS FAILED (the same request, answered correctly today -
your reply should carry the same information)
${reference}

THE ENTITIES THE REPLY READS, AS THEY ARE NOW
${reads}

ENTITIES THAT REPLACED ONES THAT ARE GONE
${replacements}

THE ATTRIBUTES OF THE RELATED ENTITIES
${attributes}

ACTIONS THAT ONLY RETURN DATA (a reply may call these before it renders; each response becomes
a template variable)
${actions}

WHAT THOSE ACTIONS RETURN RIGHT NOW (real responses, cut short)
${examples}
${previous}
How to fix it:
${keep}
- An attribute that is gone and an action that returns the same data means: fetch it. A
  fetch is a JSON list, each item {"action": "<domain.service>", "target": {"entity_id":
  "<id>"}, "data": {<fields>}, "as": "<variable>"}. The response is keyed by entity id:
  with "as": "daily", read `daily['weather.home'].forecast` - a list, `[0]` is today and
  `[1]` tomorrow for a daily forecast. Never put a template inside data.
- An entity that is gone and a replacement above means: read the replacement.
- Guard what may be missing (`(x or [])`, `| default(...)`) so the reply never raises, and
  never do arithmetic or `| length` on something that may be None.
- NEVER write state_attr(x, 'last_updated'); never call strftime on last_changed directly.
- Set each value once with {% set %} rather than repeating the same lookup per branch.
- If nothing in the house can answer this any more, set verdict to "cannot".

Return verdict "fix" with the whole new template (and the fetch, or an empty string for none),
or verdict "cannot" with the reason."""

REPAIR_STRUCTURE = {
    "verdict": {
        "description": "fix, or cannot when nothing in the house can answer it any more",
        "required": True,
        "selector": {"select": {"options": ["fix", "cannot"], "mode": "dropdown"}},
    },
    "template": {
        "description": "for fix: the whole new Jinja template of the reply",
        "selector": {"text": {"multiline": True}},
    },
    "fetch": {
        "description": (
            'for fix: a JSON list of response-only actions to call first, e.g. [{"action": '
            '"weather.get_forecasts", "target": {"entity_id": "weather.home"}, "data": '
            '{"type": "daily"}, "as": "daily"}], or empty for none'
        ),
        "selector": {"text": {"multiline": True}},
    },
    "reason": {"description": "one sentence: what was wrong and what changed", "selector": {"text": {}}},
}


#: Intents with a repair queued or running, per entry.
_PENDING: dict[str, set[str]] = {}


def _lock(entry: ConfigEntry) -> asyncio.Lock:
    return _LOCKS.setdefault(entry.entry_id, asyncio.Lock())


def _repair_limited(entry_id: str) -> bool:
    now = time.monotonic()
    recent = [stamp for stamp in _REPAIRS.get(entry_id, []) if now - stamp < 3600]
    _REPAIRS[entry_id] = recent
    if len(recent) >= MAX_REPAIRS_PER_HOUR:
        return True
    recent.append(now)
    return False


def schedule_repair(hass: HomeAssistant, entry: ConfigEntry, name: str, reason: str) -> bool:
    """Queue a repair unless one was tried recently. True when one was queued."""
    health = record(entry.runtime_data, name)
    # A stored flag from before 1.1.1 would block this intent's repairs for ever.
    health.pop("repair_pending", None)
    last = _parse((health.get("repair") or {}).get("at"))
    pending = _PENDING.setdefault(entry.entry_id, set())
    if name in pending:
        return False
    if last is not None and dt_util.now() - last < REPAIR_EVERY:
        return False
    # In memory, not in the store: a pending repair does not survive a restart, and a flag
    # that did would say "already queued" for ever.
    pending.add(name)

    async def _run() -> None:
        try:
            await async_repair(hass, entry, name, reason=reason)
        except Exception:  # noqa: BLE001 - a repair must never take anything down
            _LOGGER.critical("Irabelle Home Learning could not repair %s", name, exc_info=True)
        finally:
            pending.discard(name)

    hass.async_create_background_task(_run(), name=f"{DOMAIN}_repair_{name}")
    return True


async def _examples(
    hass: HomeAssistant, actions: list[dict[str, Any]], limit: int = 4
) -> str:
    """Call the obvious answering actions once, so the model sees a real response shape.

    Only what needs no guessing: an action whose required fields are all choices is called
    once per choice of the first one (a forecast `type: daily`, `hourly`), on the first
    entity it targets. Best effort - a failure is simply not shown.
    """
    from homeassistant.helpers.service import async_get_all_descriptions  # noqa: PLC0415

    try:
        descriptions = await async_get_all_descriptions(hass)
    except Exception:  # noqa: BLE001
        return "(none)"
    shown: list[str] = []
    for item in actions:
        if len(shown) >= limit or not item.get("targets"):
            continue
        domain, _, service = item["action"].partition(".")
        fields = ((descriptions.get(domain) or {}).get(service) or {}).get("fields") or {}
        required = {key: spec for key, spec in fields.items() if isinstance(spec, dict) and spec.get("required")}
        choices: list[dict[str, Any]] = [{}]
        for key, spec in required.items():
            options = ((spec.get("selector") or {}).get("select") or {}).get("options")
            if not options:
                choices = []
                break
            values = [o.get("value") if isinstance(o, dict) else o for o in options][:3]
            choices = [{**choice, key: value} for choice in choices for value in values][:3]
        for data in choices:
            if len(shown) >= limit:
                break
            fetch = [{"action": item["action"], "target": {"entity_id": item["targets"][0]}, "data": data, "as": "r"}]
            try:
                response = (await async_prefetch(hass, fetch)).get("r")
            except FetchError:
                continue
            shown.append(
                f"{item['action']} on {item['targets'][0]} with data {json.dumps(data)}:\n"
                + shape_of(response, 900)
            )
    return "\n\n".join(shown) or "(none)"


async def async_repair(
    hass: HomeAssistant,
    entry: ConfigEntry,
    name: str,
    *,
    reason: str = "",
    force: bool = False,
    apply: bool = True,
    instruction: str | None = None,
    heard: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Ask the processing model to fix one broken learned intent, and install what passes.

    ``force`` skips the rate limits (the `repair` service); ``apply=False`` reports the fix
    without installing it.
    """
    from .autolearn import (  # noqa: PLC0415 - autolearn imports intents, which imports this lazily
        _ai_task_for,
        _prompt_attributes,
        async_check_installed,
        async_screen_learning,
        reply_problems,
    )
    from .intents import (  # noqa: PLC0415
        _check_template,
        _render,
        _reads,
        answer_problem,
        async_update_template,
        missing_attributes,
        replacement_for,
        slot_sample,
    )
    from .models import async_generate_data  # noqa: PLC0415

    data: LearnerData = entry.runtime_data
    spec = next((item for item in data.intents if item.name == name), None)
    if spec is None:
        return {"intent": name, "outcome": "unknown", "detail": "not a learned intent"}
    if spec.steps:
        return {"intent": name, "outcome": "cannot", "detail": "a routine is not repaired; it is retired"}
    health = record(data, name)
    model = _ai_task_for(hass, entry)
    outcome: dict[str, Any] = {"intent": name, "at": _now()}

    async with _lock(entry):
        if not force and _repair_limited(entry.entry_id):
            return {"intent": name, "outcome": "deferred", "detail": "repair rate limit reached"}
        if model is None:
            outcome.update(outcome="no-model", detail="no processing model is configured")
            health["repair"] = outcome
            health["failures_since_repair"] = 0
            await async_save(hass, entry)
            return outcome

        source = spec.response or spec.template
        drift = next(
            (item for item in await async_check_installed(hass, entry, only={name}) if item["intent"] == name),
            None,
        )
        problems = list((drift or {}).get("problems") or [])
        if reason and reason not in problems:
            problems.insert(0, reason)
        if instruction:
            # A correction (`feedback.py`): nothing has to be broken for a person to want
            # more, and what they said is the first thing to address.
            problems.insert(0, f"the person asked: {instruction!r}")
        if not problems:
            outcome.update(outcome="healthy", detail="nothing is wrong with it now")
            health["repair"] = outcome
            health["broken_since"] = None
            health["consecutive"] = 0
            _clear_issue(hass, "broken", name)
            await async_save(hass, entry)
            return outcome

        read = set(template_entities(source)) | fetch_entities(spec.fetch)
        replacements = {
            entity_id: replacement_for(hass, entity_id)
            for entity_id in sorted(read)
            if hass.states.get(entity_id) is None
        }
        related = domain_entities(hass, read | {value for value in replacements.values() if value})
        actions = await async_answering_actions(hass, related)
        reference = health.get("reference") or {}
        phrasings = (
            await async_run(hass, learned_phrases, hass, language_of(entry))
        ).get(name, [])
        base = {
            "intent": name,
            "phrasings": "\n".join(f"- {phrase}" for phrase in phrasings[:25]) or "(none recorded)",
            "slots": json.dumps(spec.slots or {}, ensure_ascii=False) if spec.slots else "(none)",
            "template": source,
            "fetch": json.dumps(spec.fetch, ensure_ascii=False) if spec.fetch else "(nothing)",
            "problems": "\n".join(f"- {problem}" for problem in problems),
            "reference": (
                f"asked {reference.get('utterance')!r}, it answered: {reference.get('answer')}"
                if reference
                else "(no failed request was answered yet)"
            ),
            "reads": "\n".join(
                f"- {entity_id}: {state}" for entity_id, state in _reads(hass, source).items()
            )
            or "(none)",
            "replacements": "\n".join(
                f"- {old} -> {new}" for old, new in replacements.items() if new
            )
            or "(none found)",
            "attributes": _prompt_attributes(hass, phrasings[0] if phrasings else name, source),
            "actions": describe_actions(actions),
            "examples": await _examples(hass, actions),
            "situation": SITUATION_BROKEN,
            "keep": KEEP_BROKEN,
        }
        if instruction:
            heard = heard or {}
            base.update(
                situation=SITUATION_FEEDBACK.format(
                    asked=heard.get("asked") or "(not recorded)",
                    said=heard.get("said") or "(not recorded)",
                    instruction=instruction,
                ),
                keep=KEEP_FEEDBACK,
                reference="(this is a change the person asked for; see above)",
            )

        previous = ""
        attempts: list[dict[str, Any]] = []
        sample = slot_sample(spec.slots)
        # What the person hears after a correction is the answer to the question they just
        # asked ("tomorrow"), not to the first slot value.
        spoken = {
            **sample,
            **{
                key: str(value)
                for key, value in ((heard or {}).get("slots") or {}).items()
                if key in (spec.slots or {})
            },
        }
        installed = False
        for attempt in range(1, REPAIR_ATTEMPTS + 1):
            extra: dict[str, Any] = {}
            instructions = Template(REPAIR_INSTRUCTIONS).substitute(base, previous=previous)
            try:
                response = await async_generate_data(
                    hass,
                    {
                        "task_name": "repair a learned answer",
                        "entity_id": model,
                        "instructions": instructions,
                        "structure": REPAIR_STRUCTURE,
                    },
                )
            except Exception as err:  # noqa: BLE001 - a failed call ends this repair
                attempts.append({"attempt": attempt, "error": f"the model call failed: {err}"})
                break
            payload = (response or {}).get("data")
            if isinstance(payload, str):
                try:
                    payload = json.loads(payload)
                except ValueError:
                    payload = None
            if not isinstance(payload, dict):
                attempts.append({"attempt": attempt, "error": "no usable answer"})
                previous = "\nYOUR LAST ANSWER COULD NOT BE READ. Answer with the JSON keys only.\n"
                continue
            verdict = str(payload.get("verdict") or "").strip().lower()
            why = str(payload.get("reason") or "").strip()
            if verdict != "fix":
                attempts.append({"attempt": attempt, "verdict": "cannot", "reason": why})
                outcome.update(outcome="cannot", reason=why)
                break
            template = str(payload.get("template") or "").strip()
            try:
                fetch = normalise_fetch(hass, parse_fetch(payload.get("fetch")), reserved=set(spec.slots or {}))
                extra = await async_prefetch(hass, fetch) if fetch else {}
                if not template:
                    raise LearnerError("no template was given")
                _check_template(hass, template, set(spec.slots or {}), sample, extra)
                if absent := missing_attributes(hass, template):
                    raise LearnerError(absent[0])
                candidate = SimpleNamespace(
                    name=name, template=template, response=None, slots=spec.slots,
                    file=spec.file, fetch=fetch or None, steps=None,
                )
                # Every slot value, not only the first: "tomorrow" reading forecast[0] is the
                # mistake a single sample render cannot see.
                for value_sample in _every_sample(spec.slots):
                    said = _render(hass, template, value_sample, extra)
                    if said == "(it failed to render)":
                        raise LearnerError(f"it fails to render for {value_sample}")
                    if problem := answer_problem(hass, candidate, said):
                        raise LearnerError(f"for {value_sample or 'no slot'}: {problem}")
            except (LearnerError, FetchError) as err:
                shape = ("\nWHAT YOUR FETCH RETURNED:\n" + shape_of(extra, 1500)) if extra else ""
                attempts.append({"attempt": attempt, "error": str(err), "template": template[:300]})
                previous = (
                    f"\nYOUR LAST ATTEMPT WAS REFUSED: {err}\nIT WAS:\n{template[:1500]}\n"
                    f"FETCH: {payload.get('fetch') or '(none)'}{shape}\nFix exactly that.\n"
                )
                continue

            says = _render(hass, template, spoken, extra)
            warnings = reply_problems(says)
            attempts.append({"attempt": attempt, "says": says[:300], "warnings": warnings, "reason": why})
            if not apply:
                outcome.update(outcome="would-fix", template=template, fetch=fetch, says=says[:300])
                break
            # The same screen a new learning gets. Its objections go back to the model while
            # there are attempts left; on the last one a candidate that passed every
            # mechanical check is installed anyway - the intent it replaces does not answer
            # at all, so it cannot be "no worse" than this - and the audit keeps looking.
            screen = await async_screen_learning(hass, entry, None, candidate)
            if screen is not None and not screen.clean:
                attempts[-1]["screen"] = screen.reasons
                if attempt < REPAIR_ATTEMPTS:
                    previous = (
                        f"\nYOUR LAST ATTEMPT RENDERS {says[:300]!r}, BUT A REVIEWER SAID: "
                        f"{', '.join(screen.reasons)}. Fix that if it is right.\n"
                    )
                    continue
            try:
                await async_update_template(
                    hass, entry, name, template, fetch=fetch
                )
            except LearnerError as err:
                attempts.append({"attempt": attempt, "error": f"install refused: {err}"})
                previous = f"\nINSTALLING IT WAS REFUSED: {err}\n"
                continue
            installed = True
            outcome.update(outcome="fixed", says=says[:300], reason=why, fetch=fetch or None)
            break

        if "outcome" not in outcome:
            outcome["outcome"] = "failed"
        outcome["attempts"] = attempts
        outcome["problems"] = problems
        health = record(data, name)
        tries = [
            {
                key: (str(value)[:240] if isinstance(value, str) else value)
                for key, value in item.items()
                if key in ("attempt", "error", "verdict", "reason", "says", "screen")
            }
            for item in attempts
        ]
        if instruction:
            # A correction is not a repair: it neither blocks the next repair for 12 hours
            # nor counts towards retiring the answer. Its own short history instead.
            history = health.setdefault("feedback", [])
            history.append(
                {
                    "at": outcome["at"],
                    "instruction": instruction[:200],
                    "outcome": outcome.get("outcome"),
                    "says": (outcome.get("says") or "")[:300],
                    "tries": tries,
                }
            )
            del history[:-5]
            if installed:
                _LOGGER.warning(
                    "Irabelle Home Learning changed %s as asked (%r): it now says %r",
                    name,
                    instruction,
                    outcome.get("says"),
                )
            else:
                _LOGGER.warning(
                    "Irabelle Home Learning could not change %s as asked (%r): %s",
                    name,
                    instruction,
                    "; ".join(str(t.get("error") or t.get("reason") or "") for t in tries),
                )
            await async_save(hass, entry)
            async_dispatcher_send(hass, SIGNAL_UPDATED)
            return outcome
        health["repair"] = {key: value for key, value in outcome.items() if key != "attempts"}
        health["repair"]["attempts"] = len(attempts)
        # Why each try was refused, short: the only record of it, since the log is often
        # filtered and the next repair is 12 hours away.
        health["repair"]["tries"] = tries
        health["failures_since_repair"] = 0
        if installed:
            health["consecutive"] = 0
            health["broken_since"] = None
            health["last_error"] = None
            _clear_issue(hass, "broken", name)
            _LOGGER.warning(
                "Irabelle Home Learning repaired %s: %s - it now says %r",
                name,
                outcome.get("reason") or "fixed",
                outcome.get("says"),
            )
        elif apply:
            _LOGGER.warning(
                "Irabelle Home Learning could not repair %s: %s",
                name,
                "; ".join(str(item.get("error") or item.get("reason") or item) for item in attempts) or "no answer",
            )
        await async_save(hass, entry)
        async_dispatcher_send(hass, SIGNAL_UPDATED)
    return outcome


def _every_sample(slots: dict[str, Any] | None, limit: int = 12) -> list[dict[str, str]]:
    """One sample per slot value (all slots at once), so each value is rendered once."""
    if not slots:
        return [{}]
    longest = max((len((spec or {}).get("values") or []) for spec in slots.values()), default=0)
    samples: list[dict[str, str]] = []
    for index in range(min(max(longest, 1), limit)):
        sample: dict[str, str] = {}
        for name, spec in slots.items():
            values = (spec or {}).get("values") or []
            if values:
                sample[name] = str(values[index % len(values)])
            elif (spec or {}).get("wildcard"):
                sample[name] = "someone"
        samples.append(sample)
    return samples


# --------------------------------------------------------------------------
# Retire and restore
# --------------------------------------------------------------------------


async def async_retire(
    hass: HomeAssistant, entry: ConfigEntry, name: str, reason: str
) -> dict[str, Any]:
    """Take a learned intent out of service, keeping its file for 30 days."""
    from .intents import async_forget_intent  # noqa: PLC0415

    data: LearnerData = entry.runtime_data
    spec = next((item for item in data.intents if item.name == name), None)
    if spec is None:
        raise LearnerError(f"{name!r} is not a learned intent")
    stamp = dt_util.now().strftime("%Y%m%d%H%M%S")
    target_dir = Path(hass.config.path(RETIRED_DIR))
    source = Path(hass.config.path(spec.file)) if spec.file else None
    kept = await async_run(hass, _keep_copy, source, target_dir, stamp)
    await async_forget_intent(hass, entry, name)

    data.retired[name] = {
        "at": _now(),
        "reason": reason,
        "kept": kept,
        "file": spec.file,
        "spec": spec.as_dict(),
    }
    health = record(data, name)
    health["retired"] = data.retired[name]["at"]
    # The requests it answered go back to the learner: the next time one is said it reaches
    # the agent, and a fresh turn can teach a working answer - which is the point of
    # retiring rather than repairing for ever.
    for row in data.observations:
        if row.intent == name:
            row.state = "new"
            row.intent = None
            row.note = f"its learned answer {name} was retired: {reason}"[:300]
    _clear_issue(hass, "broken", name)
    _issue_retired(hass, name, reason)
    await async_save(hass, entry)
    async_dispatcher_send(hass, SIGNAL_UPDATED)
    _LOGGER.warning("Irabelle Home Learning retired %s: %s (file kept at %s)", name, reason, kept)
    return {"retired": name, "reason": reason, "kept": kept}


async def async_restore_retired(
    hass: HomeAssistant, entry: ConfigEntry, name: str
) -> dict[str, Any]:
    """Put a retired intent back: its file, its handler, its sentences."""
    from .intents import register_intent  # noqa: PLC0415

    data: LearnerData = entry.runtime_data
    item = data.retired.get(name)
    if item is None:
        raise LearnerError(f"{name!r} was not retired (retired: {', '.join(sorted(data.retired)) or 'none'})")
    kept = Path(item.get("kept") or "")
    if not item.get("kept") or not await hass.async_add_executor_job(kept.exists):
        raise LearnerError(f"the file of {name} is gone, so it cannot be restored")
    if any(spec.name == name for spec in data.intents):
        raise LearnerError(f"an intent called {name!r} has been learned again since")
    language = language_of(entry)
    relative = item.get("file") or f"{SENTENCES_DIR}/{language}/{kept.stem}.yaml"
    disarmed = Path(hass.config.path(relative + DISARMED_SUFFIX))
    await async_run(hass, _copy, kept, disarmed)
    adopted = [
        spec for spec in await async_run(hass, adopt_disarmed, hass, language) if spec.name == name
    ]
    if not adopted:
        await async_run(hass, disarmed.unlink, missing_ok=True)
        raise LearnerError(f"the file of {name} no longer holds a usable intent")
    spec = adopted[0]
    spec.note = f"restored after it was retired ({item.get('reason')})"
    data.intents.append(spec)
    register_intent(hass, spec)
    await async_run(hass, arm_learner_files, hass, language, set(await async_intent_names(hass)))
    await hass.services.async_call("conversation", "reload", {}, blocking=True)
    data.retired.pop(name, None)
    data.health[name] = {"failures": 0, "consecutive": 0, "restored": _now()}
    await async_run(hass, kept.unlink, missing_ok=True)
    _clear_issue(hass, "retired", name)
    await async_save(hass, entry)
    async_dispatcher_send(hass, SIGNAL_UPDATED)
    return {"restored": name, "file": relative}


def _keep_copy(source: Path | None, target_dir: Path, stamp: str) -> str | None:
    """Copy a sentence file into the retired folder; the copy's path, or None."""
    if source is None or not source.exists():
        return None
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{source.stem}-{stamp}.yaml"
    shutil.copy2(source, target)
    return str(target)


def _copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def _expired(entry: ConfigEntry) -> list[tuple[str, dict[str, Any]]]:
    return [
        (name, item)
        for name, item in entry.runtime_data.retired.items()
        if (at := _parse(item.get("at"))) is not None and dt_util.now() - at >= PURGE_RETIRED_AFTER
    ]


async def async_purge_retired(hass: HomeAssistant, entry: ConfigEntry) -> list[str]:
    """Delete retired files older than 30 days. Returns the intents purged."""
    data: LearnerData = entry.runtime_data
    purged: list[str] = []
    for name, item in _expired(entry):
        if item.get("kept"):
            await async_run(hass, Path(item["kept"]).unlink, missing_ok=True)
        data.retired.pop(name, None)
        _clear_issue(hass, "retired", name)
        purged.append(name)
    return purged


# --------------------------------------------------------------------------
# The hourly look
# --------------------------------------------------------------------------


async def async_health_check(
    hass: HomeAssistant, entry: ConfigEntry, *, repair: bool = True
) -> dict[str, Any]:
    """Check every installed intent now, and act on what is broken.

    The startup drift check is the worst moment to decide anything (entities of late
    integrations are not there yet), and a house changes between restarts; this runs every
    hour as well. A hard problem - an entity or attribute that is gone, a template or fetch
    that fails - opens the issue and queues a repair; what stays broken after a failed repair
    for three days is retired; what reads fine again is cleared.
    """
    from .autolearn import async_check_installed  # noqa: PLC0415

    data: LearnerData = entry.runtime_data
    drift = await async_check_installed(hass, entry)
    data.drift = drift
    broken = {item["intent"]: item for item in drift if item.get("hard")}
    queued: list[str] = []
    retired: list[str] = []
    for name, item in broken.items():
        health = record(data, name)
        if not health.get("broken_since"):
            health["broken_since"] = _now()
        health["drift"] = item["problems"][:5]
        _issue_broken(hass, name, item["problems"][0])
        repair_info = health.get("repair") or {}
        since = _parse(health.get("broken_since"))
        repaired = _parse(repair_info.get("at"))
        if (
            since is not None
            and repaired is not None
            and repaired >= since
            and repair_info.get("outcome") not in ("fixed", "healthy", "deferred")
            and dt_util.now() - since >= RETIRE_AFTER_BROKEN
        ):
            await async_retire(
                hass,
                entry,
                name,
                f"broken for {(dt_util.now() - since).days} days and the repair could not fix it "
                f"({item['problems'][0]})",
            )
            retired.append(name)
            continue
        if repair and schedule_repair(hass, entry, name, item["problems"][0]):
            queued.append(name)
    for name, health in data.health.items():
        if name in broken or not health.get("broken_since"):
            continue
        if not health.get("consecutive"):
            # Broken by drift alone, and drift no longer sees it: an integration came back.
            health["broken_since"] = None
            health.pop("drift", None)
            _clear_issue(hass, "broken", name)
    purged = await async_purge_retired(hass, entry)
    await async_save(hass, entry)
    async_dispatcher_send(hass, SIGNAL_UPDATED)
    return {
        "broken": sorted(broken),
        "repairs_queued": queued,
        "retired": retired,
        "purged": purged,
        "drift": drift,
    }

