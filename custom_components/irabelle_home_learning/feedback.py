"""Feedback on the answer just given: "your reply should be more complete".

A learned answer is said locally, so the model behind the assistant never sees it; and the
next wake word starts a new conversation, so even a model that could change the answer does
not know which one "your reply" means. Such a sentence used to be dropped by the gate that
keeps sentences *about* the assistant out of the learning (`async_is_about_the_assistant`),
and the answer stayed as it was.

So the house remembers the last learned answer it gave on each device, and a sentence from
the same device shortly after it, which asks for that answer to be given differently, is a
correction of that answer:

1. **Remembered** per device (satellite, device, or signed-in user for the chat): which
   learned intent answered, the words, the slot values and the reply - in memory only, for
   `FEEDBACK_WINDOW`.
2. **Recognised** in two steps: a word list (`FEEDBACK_HINTS`) decides whether the sentence
   is worth a question at all, so an ordinary request after an answer costs nothing; the
   judge then decides whether it asks for *that answer* to change, shown the answer.
3. **Applied** by the repair machinery with the person's words as the instruction
   (`health.async_repair(instruction=...)`): the same evidence, the same checks - it must
   render for every slot value, read only what exists and pass the screen - so a request
   for "more" cannot install something broken. A correction is not a repair: it does not
   count towards retiring the answer, and it is not rate limited like one.
4. **Said**: the new answer, for the same question that was just asked, so the person hears
   the change and can ask again ("shorter") - the remembered answer is the new one.

Only the same device within the window counts: "your reply should be more complete" an hour
later, or from another room, must not rewrite whichever answer happened to be last.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from homeassistant.components import conversation
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers import intent as intent_helper

_LOGGER = logging.getLogger(__name__)

_DATA = "irabelle_home_learning_last_answers"

#: How long after an answer a sentence about "the reply" is taken to be about that answer.
FEEDBACK_WINDOW = 300.0
#: How long the person waits for the correction before hearing that it is still running.
FEEDBACK_WAIT = 30.0
#: How sure the judge must be that the sentence asks to change the answer just given.
FEEDBACK_ABOVE = 0.7

#: Words that make a sentence worth asking the judge about. Like the about-the-assistant
#: hints, this list can only cost a judge call when it is too wide; it cannot lose a request,
#: because a sentence the judge does not confirm goes to the agent as before.
FEEDBACK_HINTS = (
    "complete",
    "more detail",
    "detailed",
    "more information",
    "more info",
    "too long",
    "too short",
    "shorter",
    "longer",
    "simpler",
    "briefer",
    "you didn't",
    "you did not",
    "you forgot",
    "you missed",
    "also say",
    "also tell",
    "also include",
    "include",
    "should say",
    "should tell",
    "should be",
    "should have",
    "should include",
    "next time",
    "from now on",
    "reply",
    "response",
    "answer",
    "say it",
    "tell me also",
    "and the",
    "wrong",
    "not what i asked",
    "instead of",
)

APPLIED = "Done. From now on I'll say: {says}"
NOTHING_TO_CHANGE = "I couldn't change that answer: {reason}"
REFUSED = (
    "I tried, but the new version did not pass my checks, so I kept the answer as it was."
)
STILL_WORKING = (
    "I'm working on that answer. The new version will be used once it's ready."
)


def _key(
    device_id: str | None, satellite_id: str | None, context: Any
) -> str | None:
    """Who the answer was given to: the satellite, the device, or the signed-in user."""
    if satellite_id:
        return f"satellite:{satellite_id}"
    if device_id:
        return f"device:{device_id}"
    user_id = getattr(context, "user_id", None)
    if user_id:
        return f"user:{user_id}"
    return None


def remember_answer(
    hass: HomeAssistant,
    intent_obj: intent_helper.Intent,
    name: str,
    said: str,
    slots: dict[str, Any],
) -> None:
    """Note the learned answer just given on this device."""
    key = _key(intent_obj.device_id, intent_obj.satellite_id, intent_obj.context)
    if key is None:
        return
    hass.data.setdefault(_DATA, {})[key] = {
        "intent": name,
        "asked": intent_obj.text_input or "",
        "said": said,
        "slots": {name: value for name, value in slots.items() if value not in (None, "")},
        "at": time.monotonic(),
    }


def recent_answer(
    hass: HomeAssistant, user_input: conversation.ConversationInput
) -> dict[str, Any] | None:
    """The learned answer given on this device within the window, if any."""
    key = _key(user_input.device_id, user_input.satellite_id, user_input.context)
    if key is None:
        return None
    last = (hass.data.get(_DATA) or {}).get(key)
    if last is None or time.monotonic() - last["at"] > FEEDBACK_WINDOW:
        return None
    return last


def _forget(hass: HomeAssistant, user_input: conversation.ConversationInput) -> None:
    key = _key(user_input.device_id, user_input.satellite_id, user_input.context)
    if key is not None:
        (hass.data.get(_DATA) or {}).pop(key, None)


def looks_like_feedback(utterance: str) -> bool:
    lowered = f" {utterance.lower()} "
    return any(hint in lowered for hint in FEEDBACK_HINTS)


async def async_is_feedback(
    hass: HomeAssistant, entry: ConfigEntry, utterance: str, last: dict[str, Any]
) -> bool:
    """Whether the sentence asks for the answer just given to be given differently."""
    from .judge import JudgeError, Noul, async_ask, has_judge  # noqa: PLC0415

    if not looks_like_feedback(utterance) or not has_judge(entry):
        return False
    question = Noul(
        "A person asked this house's voice assistant `asked`, and it answered `said`. Then "
        "they said `request`. Are they asking for that answer to be given differently from "
        "now on - more or less detail, something added or left out, other wording, other "
        "units - rather than asking something new or giving a new command?",
        true="They want that answer to change",
        false="It is a new request, a new question, or a command",
    )
    try:
        answers = await async_ask(
            hass,
            entry,
            {"asked": last["asked"], "said": last["said"][:1500], "request": utterance},
            {"wants_change": question},
        )
    except JudgeError as err:
        _LOGGER.debug("Irabelle Home Learning could not ask about %r: %s", utterance, err)
        return False
    return (answers["wants_change"].noul or 0.0) >= FEEDBACK_ABOVE


async def async_handle_feedback(
    hass: HomeAssistant,
    entry: ConfigEntry,
    user_input: conversation.ConversationInput,
) -> str | None:
    """Apply a correction of the answer just given, and return what to say; None otherwise."""
    from .health import async_repair  # noqa: PLC0415 - health imports a lot

    last = recent_answer(hass, user_input)
    if last is None:
        return None
    if not any(spec.name == last["intent"] for spec in entry.runtime_data.intents):
        return None
    if not await async_is_feedback(hass, entry, user_input.text, last):
        return None
    _LOGGER.warning(
        "Irabelle Home Learning: %r is feedback on %s (which said %r); changing it",
        user_input.text,
        last["intent"],
        last["said"][:200],
    )
    task = hass.async_create_background_task(
        async_repair(
            hass,
            entry,
            last["intent"],
            instruction=user_input.text,
            heard=last,
            force=True,
        ),
        name=f"irabelle_home_learning_feedback_{last['intent']}",
    )
    try:
        async with asyncio.timeout(FEEDBACK_WAIT):
            outcome = await asyncio.shield(task)
    except TimeoutError:
        return STILL_WORKING
    except Exception:  # noqa: BLE001 - the correction must never break the turn
        _LOGGER.exception("Irabelle Home Learning could not apply feedback on %s", last["intent"])
        return REFUSED
    if outcome.get("outcome") == "fixed":
        says = outcome.get("says") or ""
        # The next "shorter" is about this version, not the one before.
        last.update(said=says, at=time.monotonic())
        return APPLIED.format(says=says)
    _forget(hass, user_input)
    if outcome.get("outcome") == "cannot":
        return NOTHING_TO_CHANGE.format(reason=outcome.get("reason") or "nothing in the house has that")
    return REFUSED
