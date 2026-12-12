"""Read-only actions a learned answer may call before it is rendered: the `fetch` step.

A template can only read entity *state*. More and more of what a house knows lives behind an
action instead: a weather integration stopped putting `forecast_daily` on its entity and now
answers `weather.get_forecasts` only, a calendar was always `calendar.get_events`, a to-do
list `todo.get_items`. Measured on this house: the MetService update of 2026-12-03 took the
forecast attributes away, and every learned weather answer broke at once - one of them
crashed out loud ("An unexpected error occurred") because its fallback branch did arithmetic
on the attribute that was gone.

So a learned intent may carry a `fetch` list. Each item is one action, run before the reply
is rendered, whose response becomes a template variable:

    fetch:
      - action: weather.get_forecasts
        target: {entity_id: weather.home}
        data: {type: daily}
        as: daily

    {{ daily['weather.home'].forecast[1].temperature }}

**Only actions that exist to answer are allowed.** Home Assistant marks those itself: a
service registered with `SupportsResponse.ONLY` returns data and has no other purpose, while
`OPTIONAL` ones (`script.*`, `conversation.process`) and `NONE` ones act. The rule is the
registry's, not a list kept here, so it holds for an integration this component has never
heard of - and a learned *answer* can never switch anything on, however it was written.
Acting is what a routine is for (`routines.py`), and those are learned only from what a turn
demonstrably did.

The data is fixed when the intent is learned: no templates inside `data`. The slot picks the
part of the response to read (`forecast[1]` for tomorrow), which keeps every fetch a pure
function of the house - and lets the render checks cache one response for every sample they
render instead of calling the action once per person.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from typing import Any

from homeassistant.core import HomeAssistant, SupportsResponse
from homeassistant.exceptions import ServiceValidationError
from homeassistant.helpers import entity_registry as er

from .const import SPEAKER_VARIABLES

_LOGGER = logging.getLogger(__name__)

#: How many actions one answer may call. An answer that needs more than this is a script,
#: and a voice reply waits for every one of them.
MAX_FETCH = 4

#: How long one fetch may take on the answer path. A response-only action is a lookup; one
#: that takes longer than this is better answered by the agent than by a silent satellite.
FETCH_TIMEOUT = 8.0

#: How long a fetched response is reused by the render *checks* (never by the handler,
#: which always fetches live). The screen renders a template once per person and once per
#: slot value; one call serves all of them.
CHECK_CACHE_SECONDS = 60.0

#: A variable name the template reads the response under.
_VARIABLE = re.compile(r"^[a-z][a-z0-9_]{0,30}$")

#: Names a fetch must not shadow: the speaker variables, `slots`, and the names Home
#: Assistant's template environment already defines (checked at runtime as well).
_RESERVED = frozenset({"slots", "states", "now", "this", "trigger"}) | SPEAKER_VARIABLES

#: How much of a response a model is shown. Forecasts are long; the shape is what matters.
SHAPE_CHARS = 1800


class FetchError(ServiceValidationError):
    """A fetch that may not be installed, or one that failed when it ran."""


# --------------------------------------------------------------------------
# What may be fetched
# --------------------------------------------------------------------------


def answers_only(hass: HomeAssistant, action: str) -> bool:
    """Whether an action exists only to answer: registered with `SupportsResponse.ONLY`."""
    domain, _, service = action.partition(".")
    if not domain or not service or not hass.services.has_service(domain, service):
        return False
    try:
        return hass.services.supports_response(domain, service) is SupportsResponse.ONLY
    except Exception:  # noqa: BLE001 - an unknown service is simply not allowed
        return False


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _has_template(value: Any) -> bool:
    if isinstance(value, str):
        return "{{" in value or "{%" in value
    if isinstance(value, dict):
        return any(_has_template(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_has_template(item) for item in value)
    return False


def parse_fetch(raw: Any) -> list[dict[str, Any]]:
    """Accept what a model or a person wrote for `fetch`, before it is checked.

    A list of objects, one object, or the same as JSON text: models write all three, and the
    ai_task schema hands a model one flat object, so the generaliser and the repair send it
    as a string.
    """
    if raw in (None, "", [], {}):
        return []
    if isinstance(raw, str):
        text = raw.strip()
        if not text or text.lower() in ("none", "null", "[]"):
            return []
        try:
            raw = json.loads(text)
        except ValueError as err:
            raise FetchError(
                f"fetch must be JSON, for example "
                '[{"action": "weather.get_forecasts", "target": {"entity_id": "weather.home"}, '
                f'"data": {{"type": "daily"}}, "as": "daily"}}] ({err})'
            ) from err
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list) or not all(isinstance(item, dict) for item in raw):
        raise FetchError("fetch must be a list of actions, each one an object")
    return [dict(item) for item in raw]


def normalise_fetch(
    hass: HomeAssistant, raw: Any, reserved: set[str] | None = None
) -> list[dict[str, Any]]:
    """Check a `fetch` list and return it in the one shape that is stored.

    Refused, each with the reason a model can act on:

    * an action that is not registered, or that can act (anything but `SupportsResponse.ONLY`);
    * a target entity that does not exist;
    * a template anywhere in `data` or `target` (the fetch is fixed; the slot picks the part);
    * a variable name that is not a plain lowercase name, is used twice, or shadows a slot, a
      speaker variable or `slots`.
    """
    items = parse_fetch(raw)
    if len(items) > MAX_FETCH:
        raise FetchError(f"an answer may fetch at most {MAX_FETCH} actions, not {len(items)}")
    taken = set(reserved or ()) | _RESERVED
    cleaned: list[dict[str, Any]] = []
    for item in items:
        action = str(item.get("action") or item.get("service") or "").strip()
        if not answers_only(hass, action):
            if "." in action and hass.services.has_service(*action.split(".", 1)):
                raise FetchError(
                    f"{action} can change the house, so an answer may not call it. Only "
                    "actions that exist to return data (registered as response-only, such as "
                    "weather.get_forecasts, calendar.get_events, todo.get_items) can be fetched"
                )
            raise FetchError(f"there is no action called {action!r}")
        name = str(item.get("as") or item.get("response_variable") or "").strip().lower()
        if not _VARIABLE.match(name):
            raise FetchError(
                f"the response of {action} needs a variable name in `as` (lowercase letters, "
                "digits and underscores, e.g. forecast)"
            )
        if name in taken:
            raise FetchError(
                f"{name!r} is already a variable here (a slot, a speaker variable or another "
                "fetch); pick another name for the response of " + action
            )
        taken.add(name)
        data = item.get("data") or {}
        target = item.get("target") or {}
        if not isinstance(data, dict) or not isinstance(target, dict):
            raise FetchError(f"`data` and `target` of {action} must be objects")
        # `entity_id` written straight into data is the older spelling of a target.
        if "entity_id" in data and "entity_id" not in target:
            target = {**target, "entity_id": data["entity_id"]}
            data = {key: value for key, value in data.items() if key != "entity_id"}
        if _has_template(data) or _has_template(target):
            raise FetchError(
                f"the fetch of {action} contains a template; a fetch is fixed when it is "
                "learned - read the part you need from the response in the template instead "
                "(e.g. the slot picks forecast[1] for tomorrow)"
            )
        entity_ids = [str(value) for value in _as_list(target.get("entity_id"))]
        missing = [eid for eid in entity_ids if hass.states.get(eid) is None]
        if missing:
            raise FetchError(
                f"the fetch of {action} targets {', '.join(missing)}, which does not exist"
            )
        stored: dict[str, Any] = {"action": action, "as": name}
        if target:
            stored["target"] = {
                key: (value if key != "entity_id" else (entity_ids if len(entity_ids) > 1 else entity_ids[0]))
                for key, value in target.items()
            }
        if data:
            stored["data"] = data
        cleaned.append(stored)
    return cleaned


def fetch_names(fetch: list[dict[str, Any]] | None) -> set[str]:
    """The template variables a fetch list defines."""
    return {str(item.get("as")) for item in fetch or [] if item.get("as")}


def fetch_entities(fetch: list[dict[str, Any]] | None) -> set[str]:
    """Every entity a fetch list targets - read by it as surely as `states()` reads one."""
    found: set[str] = set()
    for item in fetch or []:
        found.update(str(value) for value in _as_list((item.get("target") or {}).get("entity_id")))
    return found


# --------------------------------------------------------------------------
# Running it
# --------------------------------------------------------------------------


async def async_run_fetch(
    hass: HomeAssistant, fetch: list[dict[str, Any]] | None
) -> dict[str, Any]:
    """Call every action in order and return its response under its variable name.

    Raises `FetchError` naming the action that failed: the caller decides what a failure
    means (the handler answers through the agent instead; a check refuses the template).
    """
    results: dict[str, Any] = {}
    for item in fetch or []:
        action = str(item.get("action") or "")
        if not answers_only(hass, action):
            # Re-checked at run time: an integration may have been replaced since the
            # intent was learned, and what is allowed is what the registry says now.
            raise FetchError(f"{action} is no longer a response-only action")
        domain, _, service = action.partition(".")
        try:
            async with asyncio.timeout(FETCH_TIMEOUT):
                response = await hass.services.async_call(
                    domain,
                    service,
                    dict(item.get("data") or {}),
                    blocking=True,
                    target=dict(item.get("target") or {}) or None,
                    return_response=True,
                )
        except TimeoutError as err:
            raise FetchError(f"{action} did not answer within {FETCH_TIMEOUT:.0f} s") from err
        except Exception as err:  # noqa: BLE001 - every failure has the same meaning here
            raise FetchError(f"{action} failed: {type(err).__name__}: {err}") from err
        results[str(item.get("as"))] = response
    return results


#: Responses the checks have fetched recently: signature -> (monotonic time, variables).
_CHECK_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}


def _signature(fetch: list[dict[str, Any]] | None) -> str:
    return json.dumps(fetch or [], sort_keys=True, default=str)


async def async_prefetch(
    hass: HomeAssistant, fetch: list[dict[str, Any]] | None
) -> dict[str, Any]:
    """Fetch for the render *checks*, reusing a response younger than a minute.

    Raises `FetchError` like `async_run_fetch`, so a check of a template whose fetch fails is
    a check that fails.
    """
    if not fetch:
        return {}
    key = _signature(fetch)
    cached = _CHECK_CACHE.get(key)
    if cached is not None and time.monotonic() - cached[0] < CHECK_CACHE_SECONDS:
        return cached[1]
    variables = await async_run_fetch(hass, fetch)
    _CHECK_CACHE[key] = (time.monotonic(), variables)
    return variables


def cached_variables(fetch: list[dict[str, Any]] | None) -> dict[str, Any]:
    """What the last check fetched for this list, for the synchronous renderers.

    Empty when nothing was fetched yet: the template then renders with the names undefined,
    which is what an unprefetched render always showed. Every async entry point that renders
    a spec calls `async_prefetch` first.
    """
    if not fetch:
        return {}
    cached = _CHECK_CACHE.get(_signature(fetch))
    return dict(cached[1]) if cached is not None else {}


async def async_prefetch_spec(hass: HomeAssistant, spec: Any) -> str | None:
    """Prefetch for one learned intent, returning why it failed (or None when it worked)."""
    fetch = getattr(spec, "fetch", None)
    if not fetch:
        return None
    try:
        await async_prefetch(hass, fetch)
    except FetchError as err:
        return str(err)
    return None


def shape_of(value: Any, limit: int = SHAPE_CHARS) -> str:
    """A response as a model should see it: real JSON, cut short with a note when long."""
    text = json.dumps(value, default=str, ensure_ascii=False)
    if len(text) <= limit:
        return text
    return text[:limit] + f"... (cut: {len(text)} characters in all)"


# --------------------------------------------------------------------------
# What a model is shown
# --------------------------------------------------------------------------


def _fields_of(description: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    for name, spec in (description.get("fields") or {}).items():
        if not isinstance(spec, dict):
            continue
        selector = spec.get("selector") or {}
        options = (selector.get("select") or {}).get("options") if isinstance(selector, dict) else None
        shown = ""
        if options:
            values = [
                str(option.get("value") if isinstance(option, dict) else option) for option in options
            ]
            shown = " one of: " + ", ".join(values)
        required = " (required)" if spec.get("required") else ""
        lines.append(f"{name}{required}{shown}")
    return lines


async def async_answering_actions(
    hass: HomeAssistant, entity_ids: set[str] | None = None, limit: int = 30
) -> list[dict[str, Any]]:
    """The response-only actions there are, optionally only those for these entities' domains.

    What a model needs to write a fetch: the action, what it is for, its fields (with the
    allowed values of a select, which is where `type: daily` comes from) and the entities it
    could target among the ones the request is about.
    """
    from homeassistant.helpers.service import async_get_all_descriptions  # noqa: PLC0415

    try:
        descriptions = await async_get_all_descriptions(hass)
    except Exception:  # noqa: BLE001 - descriptions are a courtesy, not a requirement
        descriptions = {}
    wanted = {entity_id.partition(".")[0] for entity_id in entity_ids or set()}
    found: list[dict[str, Any]] = []
    for domain, services in sorted(hass.services.async_services().items()):
        if wanted and domain not in wanted:
            continue
        for service in sorted(services):
            action = f"{domain}.{service}"
            if not answers_only(hass, action):
                continue
            description = (descriptions.get(domain) or {}).get(service) or {}
            found.append(
                {
                    "action": action,
                    "description": str(description.get("description") or "")[:200],
                    "fields": _fields_of(description),
                    "targets": sorted(
                        entity_id
                        for entity_id in entity_ids or set()
                        if entity_id.partition(".")[0] == domain
                    ),
                }
            )
            if len(found) >= limit:
                return found
    return found


def describe_actions(actions: list[dict[str, Any]]) -> str:
    """The answering actions as prompt lines."""
    if not actions:
        return "(none for these entities)"
    lines: list[str] = []
    for item in actions:
        fields = "; ".join(item.get("fields") or []) or "no fields"
        targets = ", ".join(item.get("targets") or []) or "any entity of its domain"
        lines.append(
            f"- {item['action']}: {item.get('description') or ''} Fields: {fields}. "
            f"Targets: {targets}."
        )
    return "\n".join(lines)


def domain_entities(hass: HomeAssistant, entity_ids: set[str]) -> set[str]:
    """The entities worth offering a fetch for: those read, and their registry siblings.

    A template that read `weather.home`'s attributes is the one that needs `weather.get_forecasts`
    on `weather.home` - so the entities a template already reads come first; an entity that is
    gone is replaced by the entities its integration still provides.
    """
    registry = er.async_get(hass)
    found = {entity_id for entity_id in entity_ids if hass.states.get(entity_id) is not None}
    for entity_id in entity_ids:
        row = registry.async_get(entity_id)
        if row is None or not row.config_entry_id:
            continue
        for sibling in er.async_entries_for_config_entry(registry, row.config_entry_id):
            if sibling.domain in ("weather", "calendar", "todo") and not sibling.disabled_by:
                found.add(sibling.entity_id)
    return found
