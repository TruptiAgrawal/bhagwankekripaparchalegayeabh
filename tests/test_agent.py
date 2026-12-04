import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path
from unittest.mock import patch

import agent

CHAT = """01/11/26, 9:00 am - Messages and calls are end-to-end encrypted.
01/11/26, 9:15 am - Asha: DSA quiz 2
Thu 12 Nov
02/11/26, 10:00 pm - Ravi: ok
"""

QUESTION = {"id": "t", "since": "2026-11-02 00:00", "asked_on": "2026-11-03 09:00"}


def message(day, text="hi"):
    return {"time": datetime(2026, 11, day, 12, 0), "sender": "Asha", "text": text}


def write_chat(test):
    folder = tempfile.TemporaryDirectory()
    test.addCleanup(folder.cleanup)
    path = Path(folder.name, "chat.txt")
    path.write_text(CHAT, encoding="utf-8")
    return str(path)


class ParseChatTest(unittest.TestCase):
    def test_keeps_all_lines_of_a_message(self):
        messages = agent.parse_chat(write_chat(self))
        self.assertEqual(messages[0]["text"], "DSA quiz 2\nThu 12 Nov")

    def test_skips_system_notices(self):
        senders = [m["sender"] for m in agent.parse_chat(write_chat(self))]
        self.assertEqual(senders, ["Asha", "Ravi"])

    def test_reads_time_with_narrow_space(self):
        messages = agent.parse_chat(write_chat(self))
        self.assertEqual(messages[1]["time"], datetime(2026, 11, 2, 22, 0))


class MessageSelectionTest(unittest.TestCase):
    def test_splits_earlier_and_missed(self):
        messages = [message(1), message(3), message(9)]
        earlier, missed = agent.split_messages(messages, datetime(2026, 11, 2), datetime(2026, 11, 4))
        self.assertEqual((earlier, missed), ([messages[0]], [messages[1]]))

    def test_limits_earlier_context(self):
        messages = [message(1, str(n)) for n in range(agent.CONTEXT_SIZE + 5)]
        earlier, _ = agent.split_messages(messages, datetime(2026, 11, 2), datetime(2026, 11, 4))
        self.assertEqual(earlier, messages[-agent.CONTEXT_SIZE:])

    def test_formats_messages(self):
        self.assertEqual(agent.format_messages([message(1)]), "[Sun 2026-11-01 12:00 PM] Asha: hi\n")

    def test_calendar_runs_past_asked_on(self):
        days = agent.build_calendar(datetime(2026, 11, 1), datetime(2026, 11, 2)).split(", ")
        self.assertEqual((days[0], days[-1]), ("Sun 2026-11-01", "Mon 2026-11-23"))

    def test_prompt_marks_missing_context(self):
        prompt = agent.build_prompt([], [message(3)], datetime(2026, 11, 2), datetime(2026, 11, 4))
        self.assertIn("(none)", prompt)
        self.assertIn("Asha: hi", prompt)


class ReplyTest(unittest.TestCase):
    def test_parses_list_inside_other_text(self):
        self.assertEqual(agent.parse_reply('```json\n[{"a": 1}]\n```'), [{"a": 1}])

    def test_rejects_malformed_reply(self):
        self.assertIsNone(agent.parse_reply("no list here"))
        self.assertIsNone(agent.parse_reply("[broken"))

    def test_retries_then_succeeds(self):
        with patch("agent.chat", side_effect=["oops", "[]"]) as fake:
            self.assertEqual(agent.request_events("p"), [])
        self.assertEqual(fake.call_count, 2)

    def test_gives_up_with_a_warning(self):
        with patch("agent.chat", return_value="oops") as fake, self.assertLogs("agent", "WARNING"):
            self.assertEqual(agent.request_events("p"), [])
        self.assertEqual(fake.call_count, agent.MAX_ATTEMPTS)

    def test_limits_output_tokens(self):
        with patch("agent.chat", return_value="[]") as fake:
            agent.request_events("p")
        self.assertEqual(fake.call_args.kwargs["max_tokens"], agent.MAX_TOKENS)


class CleanEventsTest(unittest.TestCase):
    def test_normalises_an_event(self):
        item = {"course": " dsa ", "kind": "Quiz", "date": "2026-11-12", "extra": 1}
        self.assertEqual(agent.clean_event(item, date(2026, 11, 3)),
                         {"course": "DSA", "kind": "quiz", "date": "2026-11-12"})

    def test_rejects_invalid_or_past_events(self):
        good = {"course": "DSA", "kind": "quiz", "date": "2026-11-12"}
        bad = ["text", {**good, "course": "ML"}, {**good, "kind": "party"},
               {**good, "date": "soon"}, {**good, "date": "2026-11-02"}]
        self.assertEqual(agent.clean_events(bad, date(2026, 11, 3)), [])

    def test_removes_duplicates(self):
        good = {"course": "OS", "kind": "lab", "date": "2026-11-03"}
        self.assertEqual(agent.clean_events([good, dict(good)], date(2026, 11, 3)), [good])


class AnswerTest(unittest.TestCase):
    def test_returns_cleaned_events_from_one_call(self):
        reply = '[{"course": "DSA", "kind": "quiz", "date": "2026-11-12"}]'
        with patch("agent.chat", return_value=reply) as fake:
            events = agent.answer(QUESTION, write_chat(self))
        self.assertEqual(events, [{"course": "DSA", "kind": "quiz", "date": "2026-11-12"}])
        self.assertEqual(fake.call_count, 1)

    def test_makes_no_call_when_nothing_was_missed(self):
        quiet = {**QUESTION, "since": "2026-12-01 00:00", "asked_on": "2026-12-02 00:00"}
        with patch("agent.chat") as fake:
            self.assertEqual(agent.answer(quiet, write_chat(self)), [])
        fake.assert_not_called()


if __name__ == "__main__":
    unittest.main()
