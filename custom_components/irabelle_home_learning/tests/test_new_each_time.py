"""Requests for something made up afresh are never given a stored answer.

On the live house one story was learned for "tell me a story"; "tell me another story" and
"a story on a thousand words" were then bound to it, so every one of them told the same story.
"""

from __future__ import annotations

import unittest

import fixtures

from homeassistant.core import Context
from homeassistant.helpers.llm import LLMContext, ToolInput

from custom_components.irabelle_home_learning import autolearn
from custom_components.irabelle_home_learning.learner import Observation, asks_for_something_new
from custom_components.irabelle_home_learning.observer import Turn

NEW = """
tell me a story
tell me another story
tell me a bedtime story
Can you tell me a story please?
Can you do some storytelling
Tell me a story on five hundred characters.
tell me a story of a thousand words
Tell me a story in five hundred words.
tell me a five hundred word story
tell us a long funny story about a dragon
read the kids a fairy tale
tell me a joke
do you know any good jokes
tell me another knock-knock joke
write me a poem about the sea
can you write a haiku
make up a story for Sam
sing me a lullaby
give me a riddle
tell me something funny
make me laugh
i want to hear a story
""".strip().splitlines()

NOT_NEW = """
play a song
what song is playing
tell me what song is playing
tell me the time
tell me a bit about the weather
tell me the temperature in the office
turn on story time
turn on the story lamp
add a poem book to the shopping list
create a story time automation
what is the history of the front door
do i have any appointments today
read my messages
give me a summary of the day
how many stories does the house have
set a timer for a joke
tell me if the joke box is on
make the office brighter
write a note to buy milk
say good night
""".strip().splitlines()


class WhatCounts(unittest.TestCase):
    def test_requests_for_something_new(self):
        self.assertEqual([text for text in NEW if not asks_for_something_new(text)], [])

    def test_ordinary_requests_stay_learnable(self):
        self.assertEqual([text for text in NOT_NEW if asks_for_something_new(text)], [])


class NeverLearned(fixtures.WorldCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.reached: list[str] = []

        async def bind(hass, entry, row, intent, slots):
            self.reached.append(row.utterance)
            return None

        async def route(hass, entry, row):
            self.reached.append(row.utterance)
            return None

        async def heard(*args, **kwargs):
            return {}

        self.saved = (autolearn._bind, autolearn.async_route_learning, autolearn.async_heard_target)
        autolearn._bind, autolearn.async_route_learning, autolearn.async_heard_target = bind, route, heard

    async def asyncTearDown(self) -> None:
        autolearn._bind, autolearn.async_route_learning, autolearn.async_heard_target = self.saved
        await super().asyncTearDown()

    async def say(self, text: str, times: int = 5) -> None:
        for _ in range(times):
            await autolearn._consider_turn(
                self.hass, self.entry, Turn(utterance=text, answer="In a quiet town on a hill.")
            )

    async def test_a_story_said_many_times_leaves_no_trace(self):
        await self.say("Tell me a story on a thousand words.")
        self.assertEqual(self.reached, [])
        self.assertEqual(self.entry.runtime_data.observations, [])

    async def test_an_ordinary_request_still_gets_there(self):
        await self.say("how warm is the office")
        self.assertTrue(self.reached)
        self.assertEqual(len(self.entry.runtime_data.observations), 1)

    async def test_an_old_row_is_ignored_when_reconsidered(self):
        row = Observation(utterance="tell me a joke", normalized="tell me a joke", hits=4)
        self.entry.runtime_data.observations.append(row)
        await autolearn.async_reconsider(self.hass, self.entry)
        self.assertEqual(row.state, "ignored")
        self.assertEqual(row.note, autolearn.NEW_EACH_TIME)

    async def test_the_model_cannot_teach_one_either(self):
        from custom_components.irabelle_home_learning import llm

        context = LLMContext(
            platform="x", context=Context(), language="en", assistant="conversation", device_id=None
        )
        saved, llm._entries = llm._entries, lambda hass: [self.entry]
        try:
            for tool, extra in (
                (llm.LearnUtteranceTool(), {"intent": "HassNevermind"}),
                (llm.LearnIntentTool(), {"name": "Joke", "template": "A joke."}),
            ):
                args = {"utterances": ["something else", "tell me a joke"], **extra}
                result = await tool.async_call(
                    self.hass, ToolInput(tool_name=tool.name, tool_args=args), context
                )
                self.assertFalse(result["success"])
                self.assertIn("something new each time", result["error"])
        finally:
            llm._entries = saved
        self.assertEqual(self.entry.runtime_data.intents, [])
