"""1.1.0: answers that fetch data, answers that fail without a word of it reaching anyone, and
the routines a sentence of several actions becomes.

The weather answers this house learned broke when the weather integration moved its forecast
out of the entity's attributes into `weather.get_forecasts`: the template read None, and
every request for the forecast was answered "An unexpected error occurred" for nine days.
These tests hold the pieces that make that impossible: a fetch to read that data the new way,
a failure that is noticed, recorded and answered by the agent instead, and the evidence the
repair and retirement work from.
"""

from __future__ import annotations

import fixtures

from homeassistant.core import SupportsResponse
from homeassistant.helpers import intent as intent_helper
from homeassistant.helpers import issue_registry as ir

from custom_components.irabelle_home_learning import health
from custom_components.irabelle_home_learning.actions import (
    FetchError,
    async_prefetch,
    normalise_fetch,
)
from custom_components.irabelle_home_learning.const import DOMAIN
from custom_components.irabelle_home_learning.intents import (
    answer_problem,
    register_intent,
    write_response,
)
from custom_components.irabelle_home_learning.learner import LearnedIntent, file_extras
from custom_components.irabelle_home_learning.observer import _read_result
from custom_components.irabelle_home_learning.registration import stub_config
from custom_components.irabelle_home_learning.routines import (
    describe,
    routine_from_turn,
    signature,
    stub_actions,
)

FORECAST = [
    {"datetime": "2026-12-12", "condition": "sunny", "temperature": 24},
    {"datetime": "2026-12-13", "condition": "rainy", "temperature": 19},
]
WEATHER_FETCH = [
    {
        "action": "weather.get_forecasts",
        "target": {"entity_id": "weather.home"},
        "data": {"type": "daily"},
        "as": "daily",
    }
]


def forecast_world(case: fixtures.WorldCase) -> list[dict]:
    """A weather entity whose forecast is only available through the action, as it is now."""
    calls: list[dict] = []
    fixtures.add_entity(case.hass, "weather.home", "sunny", name="Home")

    async def get_forecasts(call):
        calls.append(dict(call.data))
        return {"weather.home": {"forecast": FORECAST}}

    case.hass.services.async_register(
        "weather", "get_forecasts", get_forecasts, supports_response=SupportsResponse.ONLY
    )

    async def turn_on(call):
        return None

    case.hass.services.async_register("light", "turn_on", turn_on)
    return calls


class Fetch(fixtures.WorldCase):
    async def test_an_action_that_can_act_is_never_fetched(self):
        forecast_world(self)
        with self.assertRaises(FetchError) as caught:
            normalise_fetch(self.hass, [{"action": "light.turn_on", "as": "x"}])
        self.assertIn("can change the house", str(caught.exception))

    async def test_a_template_in_the_fetch_is_refused(self):
        forecast_world(self)
        with self.assertRaises(FetchError):
            normalise_fetch(
                self.hass,
                [{**WEATHER_FETCH[0], "data": {"type": "{{ 'daily' }}"}}],
            )

    async def test_a_target_that_does_not_exist_is_refused(self):
        forecast_world(self)
        with self.assertRaises(FetchError):
            normalise_fetch(
                self.hass, [{**WEATHER_FETCH[0], "target": {"entity_id": "weather.gone"}}]
            )

    async def test_a_name_that_shadows_a_slot_is_refused(self):
        forecast_world(self)
        with self.assertRaises(FetchError):
            normalise_fetch(self.hass, [{**WEATHER_FETCH[0], "as": "day"}], reserved={"day"})

    async def test_entity_id_in_data_becomes_the_target(self):
        forecast_world(self)
        cleaned = normalise_fetch(
            self.hass,
            '[{"action": "weather.get_forecasts", "data": {"entity_id": "weather.home", '
            '"type": "daily"}, "as": "daily"}]',
        )
        self.assertEqual(cleaned, WEATHER_FETCH)

    async def test_a_learned_answer_reads_what_it_fetched(self):
        calls = forecast_world(self)
        spec = LearnedIntent(
            name="ProbeIntent",
            template="Tomorrow: {{ daily['weather.home'].forecast[1].condition }}.",
            fetch=WEATHER_FETCH,
        )
        self.entry.runtime_data.intents = [spec]
        register_intent(self.hass, spec)
        response = await intent_helper.async_handle(
            self.hass, "conversation", "ProbeIntent", {}, text_input="weather tomorrow"
        )
        self.assertEqual(response.speech["plain"]["speech"], "Tomorrow: rainy.")
        self.assertEqual(calls, [{"type": "daily", "entity_id": "weather.home"}])

    async def test_a_fetch_is_cached_briefly(self):
        calls = forecast_world(self)
        await async_prefetch(self.hass, WEATHER_FETCH)
        await async_prefetch(self.hass, WEATHER_FETCH)
        self.assertEqual(len(calls), 1)

    async def test_the_fetch_lives_in_the_sentence_file(self):
        # The file is authoritative: a fetch edited there is what the house runs.
        path = self.write_file(
            "learned-probeintent.yaml",
            "language: en\nintents:\n  ProbeIntent:\n    data:\n    - sentences:\n"
            "      - probe\n",
        )
        write_response(path, "ProbeIntent", "It is {{ daily }}.", fetch=WEATHER_FETCH)
        extras = file_extras(self.hass, "en")
        self.assertEqual(extras["ProbeIntent"]["fetch"], WEATHER_FETCH)
        # A later wording change keeps it.
        write_response(path, "ProbeIntent", "Now {{ daily }}.")
        self.assertEqual(file_extras(self.hass, "en")["ProbeIntent"]["fetch"], WEATHER_FETCH)

    async def test_the_exported_stub_fetches_too(self):
        spec = LearnedIntent(name="ProbeIntent", template="It is {{ daily }}.", fetch=WEATHER_FETCH)
        config = stub_config(spec)
        self.assertEqual(config["action"][0]["response_variable"], "daily")
        self.assertEqual(config["action"][-1]["stop"], "fetched")
        self.assertTrue(
            config["speech"]["text"].startswith("{% set daily = action_response.daily %}")
        )
        self.assertEqual(stub_config(LearnedIntent(name="Plain", template="x")), {"action": []})


class FailingAnswers(fixtures.WorldCase):
    def broken(self) -> LearnedIntent:
        # What the forecast intent looked like on the day it broke.
        fixtures.add_entity(self.hass, "weather.home", "sunny", name="Home")
        spec = LearnedIntent(
            name="ProbeIntent",
            template="{% set dl = state_attr('weather.home', 'forecast_daily') %}"
            "There are {{ dl | length }} days.",
        )
        self.entry.runtime_data.intents = [spec]
        register_intent(self.hass, spec)
        return spec

    async def test_a_missing_attribute_is_a_problem_before_it_is_said(self):
        spec = self.broken()
        self.assertIsNotNone(answer_problem(self.hass, spec, "There are 0 days."))

    async def test_a_reply_that_reads_a_deleted_entity_is_a_problem(self):
        spec = LearnedIntent(name="P", template="UV {{ states('sensor.home_uv_index') }}")
        self.assertIn("no longer exists", answer_problem(self.hass, spec, "UV unknown"))

    async def test_an_unavailable_entity_is_a_true_answer(self):
        fixtures.add_entity(self.hass, "media_player.tv", "unavailable")
        spec = LearnedIntent(name="P", template="The TV is {{ states('media_player.tv') }}.")
        self.assertIsNone(answer_problem(self.hass, spec, "The TV is unavailable."))

    async def test_a_failure_is_recorded_and_never_spoken_as_an_error(self):
        self.broken()
        health.REPAIR_EVERY  # noqa: B018 - the module is imported for its state below
        response = await intent_helper.async_handle(
            self.hass, "conversation", "ProbeIntent", {}, text_input="weather this week"
        )
        # No agent to fall back on in this world: the apology, not a traceback.
        self.assertEqual(response.speech["plain"]["speech"], health.SORRY)
        record = self.entry.runtime_data.health["ProbeIntent"]
        self.assertEqual(record["failures"], 1)
        self.assertTrue(record["broken_since"])
        self.assertIn("NoneType", record["last_error"])
        issue = ir.async_get(self.hass).async_get_issue(DOMAIN, "broken_ProbeIntent")
        self.assertIsNotNone(issue)

    async def test_a_tool_call_from_a_model_gets_the_error_to_answer_itself(self):
        # A model calling the learned intent as a tool must not be answered by another
        # model: it hears the error and answers the request itself.
        self.broken()
        with self.assertRaises(intent_helper.IntentHandleError):
            await intent_helper.async_handle(self.hass, "ollama", "ProbeIntent", {})

    async def test_an_answer_that_works_again_clears_the_issue(self):
        self.broken()
        await intent_helper.async_handle(
            self.hass, "conversation", "ProbeIntent", {}, text_input="weather"
        )
        self.hass.states.async_set("weather.home", "sunny", {"forecast_daily": [1, 2]})
        response = await intent_helper.async_handle(
            self.hass, "conversation", "ProbeIntent", {}, text_input="weather"
        )
        self.assertEqual(response.speech["plain"]["speech"], "There are 2 days.")
        record = self.entry.runtime_data.health["ProbeIntent"]
        self.assertFalse(record.get("broken_since"))
        self.assertEqual(record["consecutive"], 0)
        self.assertIsNone(ir.async_get(self.hass).async_get_issue(DOMAIN, "broken_ProbeIntent"))

    async def test_retirement_needs_a_failed_repair_and_failures_after_it(self):
        record = {"broken_since": "2026-12-01T00:00:00+00:00", "failures_since_repair": 5}
        self.assertFalse(health.should_retire(record))  # never repaired
        record["repair"] = {"at": "2026-12-02T00:00:00+00:00", "outcome": "fixed"}
        self.assertFalse(health.should_retire(record))  # the repair says it worked
        record["repair"]["outcome"] = "cannot"
        record["failures_since_repair"] = 2
        self.assertFalse(health.should_retire(record))
        record["failures_since_repair"] = 3
        self.assertTrue(health.should_retire(record))


def call(name: str, args: dict, ok: bool | None = True, success: list[str] | None = None) -> dict:
    return {"name": name, "args": args, "ok": ok, "success": success or [], "failed": []}


class Routines(fixtures.WorldCase):
    SAID = "turn on the aircon, the office light and the living room tv"

    def sighting(self) -> list[dict]:
        return [
            call("GetLiveContext", {}),
            call("assist__intent__HassTurnOn", {"name": "aircon"}, success=["climate.aircon"]),
            call(
                "HassTurnOn",
                {"name": "office light", "domain": ["light"]},
                success=["light.office"],
            ),
            call("intent__HassTurnOn", {"name": "living room tv"}, success=["media_player.tv"]),
        ]

    async def test_a_turn_of_proven_named_actions_is_a_routine(self):
        steps, refusal = routine_from_turn(self.hass, self.SAID, self.sighting())
        self.assertIsNone(refusal)
        self.assertEqual([step["intent"] for step in steps], ["HassTurnOn"] * 3)
        # The domain the model narrowed to is kept: replayed later, it is what keeps
        # "office light" from also matching the office fan.
        self.assertEqual(steps[1]["slots"], {"name": "office light", "domain": ["light"]})
        self.assertEqual(
            describe(steps), "turned on the aircon, the office light and the living room tv"
        )

    async def test_the_same_steps_in_another_order_are_the_same_routine(self):
        steps, _ = routine_from_turn(self.hass, self.SAID, self.sighting())
        self.assertEqual(signature(steps), signature(list(reversed(steps))))

    async def test_one_action_is_not_a_routine(self):
        self.assertEqual(
            routine_from_turn(self.hass, self.SAID, self.sighting()[:2]), (None, None)
        )

    async def test_a_question_in_the_turn_is_not_a_routine(self):
        turn = [*self.sighting(), call("GetDateTime", {})]
        self.assertEqual(routine_from_turn(self.hass, self.SAID, turn), (None, None))

    async def test_an_unproven_step_refuses_it(self):
        turn = self.sighting()
        turn[2]["ok"] = None
        steps, refusal = routine_from_turn(self.hass, self.SAID, turn)
        self.assertIsNone(steps)
        self.assertIn("not confirmed", refusal)

    async def test_a_lock_is_never_in_a_routine(self):
        turn = [
            call("HassTurnOn", {"name": "office light"}, success=["light.office"]),
            call("HassTurnOff", {"name": "front door"}, success=["lock.front_door"]),
        ]
        steps, refusal = routine_from_turn(
            self.hass, "turn on the office light and lock the front door", turn
        )
        self.assertIsNone(steps)
        self.assertIn("lock", refusal)

    async def test_a_garage_door_is_never_in_a_routine(self):
        fixtures.add_entity(
            self.hass, "cover.garage", "closed", attributes={"device_class": "garage"}
        )
        turn = [
            call("HassTurnOn", {"name": "office light"}, success=["light.office"]),
            call("HassTurnOn", {"name": "garage"}, success=["cover.garage"]),
        ]
        steps, refusal = routine_from_turn(
            self.hass, "turn on the office light and open the garage", turn
        )
        self.assertIsNone(steps)
        self.assertIn("garage", refusal)

    async def test_a_target_the_words_do_not_name_refuses_it(self):
        turn = [
            call("HassTurnOn", {"name": "office light"}, success=["light.office"]),
            call("HassTurnOn", {"name": "kitchen light"}, success=["light.kitchen"]),
        ]
        steps, refusal = routine_from_turn(self.hass, "turn on the office light and that", turn)
        self.assertIsNone(steps)
        self.assertIn("do not name", refusal)

    async def test_a_failed_step_is_said_and_the_others_still_run(self):
        ran: list[str] = []

        class TurnOn(intent_helper.IntentHandler):
            intent_type = "HassTurnOn"

            async def async_handle(self, intent_obj):
                name = intent_obj.slots["name"]["value"]
                if name == "living room tv":
                    raise intent_helper.IntentHandleError("the TV is offline")
                ran.append(name)
                return intent_obj.create_response()

        intent_helper.async_register(self.hass, TurnOn())
        steps, _ = routine_from_turn(self.hass, self.SAID, self.sighting())
        spec = LearnedIntent(name="RoutineProbe", template="", response="", steps=steps)
        self.entry.runtime_data.intents = [spec]
        register_intent(self.hass, spec)
        response = await intent_helper.async_handle(
            self.hass, "conversation", "RoutineProbe", {}, text_input=self.SAID
        )
        self.assertEqual(ran, ["aircon", "office light"])
        self.assertEqual(
            response.speech["plain"]["speech"],
            "Turned on the aircon and the office light, but I couldn't turn on the living "
            "room tv.",
        )
        # An offline TV tonight is not the routine's fault.
        self.assertNotIn("RoutineProbe", self.entry.runtime_data.health)

    async def test_the_exported_stub_runs_the_entities_it_learned(self):
        steps, _ = routine_from_turn(self.hass, self.SAID, self.sighting())
        actions = stub_actions(LearnedIntent(name="R", template="", steps=steps))
        self.assertEqual(
            actions[1], {"action": "homeassistant.turn_on", "target": {"entity_id": ["light.office"]}}
        )


class Observed(fixtures.WorldCase):
    async def test_a_result_says_what_worked(self):
        entry = call("HassTurnOn", {}, ok=None)
        _read_result(
            entry,
            {
                "response_type": "action_done",
                "data": {"success": [{"name": "Office", "type": "entity", "id": "light.office"}], "failed": []},
            },
        )
        self.assertEqual((entry["ok"], entry["success"]), (True, ["light.office"]))

    async def test_an_error_result_is_a_failure(self):
        entry = call("HassTurnOn", {}, ok=None)
        _read_result(entry, {"error": "MatchFailedError", "error_text": "no such device"})
        self.assertFalse(entry["ok"])

    async def test_an_unreadable_result_proves_nothing(self):
        entry = call("HassTurnOn", {}, ok=None)
        _read_result(entry, "done")
        self.assertIsNone(entry["ok"])


class Feedback(fixtures.WorldCase):
    """ "Your reply should be more complete", said right after a learned answer."""

    async def asyncSetUp(self) -> None:  # noqa: N802
        await super().asyncSetUp()
        from homeassistant.core import Context

        self.Context = Context
        self.model_calls: list[str] = []
        self.proposal = {
            "verdict": "fix",
            "template": "On {{ day }} it will be {{ states('weather.home') }}, high of 24.",
            "fetch": "",
            "reason": "added the high",
        }

        async def generate(call):
            self.model_calls.append(call.data["task_name"])
            if call.data["task_name"] == "classify":
                return {
                    "data": {
                        name.split("__")[0] + "__true": 0.95 for name in call.data["structure"]
                    }
                }
            return {"data": dict(self.proposal)}

        self.hass.services.async_register(
            "ai_task", "generate_data", generate, supports_response=SupportsResponse.ONLY
        )
        self.hass.states.async_set("ai_task.model", "unknown")
        self.entry.options.update(judge="ai_task.model", ai_task_entity="ai_task.model")
        fixtures.add_entity(self.hass, "weather.home", "sunny", name="Home")
        path = self.write_file(
            "learned-probeintent.yaml",
            "language: en\nintents:\n  ProbeIntent:\n    data:\n    - sentences:\n"
            "      - weather {day}\nlists:\n  day:\n    values:\n    - today\n    - tomorrow\n",
        )
        self.spec = LearnedIntent(
            name="ProbeIntent",
            template="On {{ day }} it will be {{ states('weather.home') }}.",
            slots={"day": {"values": ["today", "tomorrow"]}},
            file="custom_sentences/en/learned-probeintent.yaml",
        )
        write_response(path, "ProbeIntent", self.spec.template)
        self.entry.runtime_data.intents = [self.spec]
        register_intent(self.hass, self.spec)

    async def answer(self, satellite: str = "assist_satellite.kitchen") -> str:
        response = await intent_helper.async_handle(
            self.hass,
            "conversation",
            "ProbeIntent",
            {"day": {"value": "tomorrow"}},
            text_input="weather tomorrow",
            satellite_id=satellite,
        )
        return response.speech["plain"]["speech"]

    def said(self, text: str, satellite: str = "assist_satellite.kitchen"):
        from types import SimpleNamespace

        return SimpleNamespace(
            text=text,
            device_id=None,
            satellite_id=satellite,
            context=self.Context(),
            language="en",
            conversation_id=None,
        )

    async def test_a_plain_request_is_not_feedback(self):
        from custom_components.irabelle_home_learning.feedback import looks_like_feedback

        self.assertFalse(looks_like_feedback("turn on the kitchen light"))
        self.assertTrue(looks_like_feedback("your reply should be more complete"))

    async def test_feedback_changes_the_answer_just_given_and_says_the_new_one(self):
        from custom_components.irabelle_home_learning.feedback import async_handle_feedback

        self.assertEqual(await self.answer(), "On tomorrow it will be sunny.")
        said = await async_handle_feedback(
            self.hass, self.entry, self.said("your reply should be more complete")
        )
        # The new answer, for the question just asked ("tomorrow"), not the first slot value.
        self.assertEqual(said, "Done. From now on I'll say: On tomorrow it will be sunny, high of 24.")
        self.assertEqual(await self.answer(), "On tomorrow it will be sunny, high of 24.")
        record = self.entry.runtime_data.health["ProbeIntent"]
        self.assertEqual(record["feedback"][-1]["outcome"], "fixed")
        # A correction is not a repair: it neither blocks the next one nor counts to retire.
        self.assertNotIn("repair", record)

    async def test_feedback_from_another_device_is_not_about_this_answer(self):
        from custom_components.irabelle_home_learning.feedback import async_handle_feedback

        await self.answer("assist_satellite.kitchen")
        said = await async_handle_feedback(
            self.hass,
            self.entry,
            self.said("your reply should be more complete", "assist_satellite.bedroom"),
        )
        self.assertIsNone(said)
        self.assertEqual(self.model_calls, [])

    async def test_feedback_long_after_the_answer_is_not_about_it(self):
        from custom_components.irabelle_home_learning import feedback

        await self.answer()
        for last in self.hass.data[feedback._DATA].values():
            last["at"] -= feedback.FEEDBACK_WINDOW + 1
        said = await feedback.async_handle_feedback(
            self.hass, self.entry, self.said("your reply should be more complete")
        )
        self.assertIsNone(said)

    async def test_what_the_house_cannot_provide_is_said_and_nothing_changes(self):
        from custom_components.irabelle_home_learning.feedback import async_handle_feedback

        await self.answer()
        self.proposal = {"verdict": "cannot", "reason": "nothing in the house measures pollen"}
        said = await async_handle_feedback(
            self.hass, self.entry, self.said("you should include the pollen count")
        )
        self.assertEqual(said, "I couldn't change that answer: nothing in the house measures pollen")
        self.assertEqual(await self.answer(), "On tomorrow it will be sunny.")

    async def test_a_broken_proposal_is_refused_and_the_old_answer_kept(self):
        from custom_components.irabelle_home_learning.feedback import REFUSED, async_handle_feedback

        await self.answer()
        self.proposal = {**self.proposal, "template": "UV {{ states('sensor.nowhere') }}"}
        said = await async_handle_feedback(
            self.hass, self.entry, self.said("your reply should be more complete")
        )
        self.assertEqual(said, REFUSED)
        self.assertEqual(await self.answer(), "On tomorrow it will be sunny.")
