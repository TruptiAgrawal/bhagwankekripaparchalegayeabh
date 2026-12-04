"""'What did I miss?' agent for a class WhatsApp group.

Given an exported WhatsApp chat and a question of the form "I was offline from X to Y, what did I
miss?", it returns the quizzes, exams, labs, vivas and assignment deadlines that were announced or
changed while the student was away and are still coming up.
"""

import json
import logging
import re
from datetime import datetime, timedelta

from harness.llm import chat

MODEL = "qwen3.5-4b"
MAX_TOKENS = 1024
MAX_ATTEMPTS = 3
FIRST_TEMPERATURE = 0.0
RETRY_TEMPERATURE = 0.2
CONTEXT_SIZE = 25
CALENDAR_DAYS_AHEAD = 21

VALID_COURSES = {"DSA", "OS", "CN", "DBMS", "PROB"}
VALID_KINDS = {"quiz", "exam", "assignment", "lab", "viva"}

MESSAGE_PATTERN = re.compile(
    r"^(?P<date>\d\d/\d\d/\d\d), (?P<time>\d{1,2}:\d\d[\s ][ap]m) - (?P<sender>[^:]+): (?P<text>.*)$",
    re.IGNORECASE,
)
SYSTEM_PATTERN = re.compile(r"^\d\d/\d\d/\d\d, \d{1,2}:\d\d[\s ][ap]m - ", re.IGNORECASE)
SPACE_PATTERN = re.compile(r"[\s ]+")

CHAT_TIME_FORMAT = "%d/%m/%y %I:%M %p"
QUESTION_TIME_FORMAT = "%Y-%m-%d %H:%M"
PROMPT_TIME_FORMAT = "%a %Y-%m-%d %I:%M %p"
CALENDAR_FORMAT = "%a %Y-%m-%d"
DATE_FORMAT = "%Y-%m-%d"
DATE_LENGTH = len("YYYY-MM-DD")

NO_CONTEXT = "(none)\n"
PROMPT_TEMPLATE = (
    "You extract upcoming academic events from a college class WhatsApp group.\n"
    "Valid courses: DSA, OS, CN, DBMS, PROB.\n"
    "Valid kinds: quiz, exam, assignment, lab, viva.\n\n"
    "Calendar reference:\n{calendar}\n\n"
    "EARLIER CONTEXT (sent BEFORE the student went offline — use ONLY to understand replies "
    "in NEW MESSAGES; do NOT include events from here unless NEW MESSAGES updates/changes them):\n"
    "{context}"
    "\nNEW MESSAGES (sent while the student was offline, from {since} to {asked_on}):\n"
    "{window}"
    "\nRules:\n"
    "- Include an event ONLY if a message in NEW MESSAGES announced or changed it.\n"
    "- If NEW MESSAGES changes/reschedules an event (including one from EARLIER CONTEXT), "
    "include only the latest date.\n"
    "- Exclude any event that was cancelled in NEW MESSAGES.\n"
    "- Resolve relative dates (e.g. 'tomorrow', 'next Friday', '13th') using the [Day YYYY-MM-DD] "
    "timestamp of the message and the Calendar reference.\n"
    "- Merge duplicates of the same event.\n"
    "- Reply with ONLY a JSON list of objects with keys \"course\", \"kind\", \"date\" (YYYY-MM-DD). "
    "No explanation, no prose. If none, reply [].\n"
)
GAVE_UP_WARNING = "No JSON list from the model after %d attempts; returning no events."

logger = logging.getLogger(__name__)


def answer(question, chat_path):
    """Return the upcoming events announced or changed while the student was offline."""
    since = parse_time(question["since"])
    asked_on = parse_time(question["asked_on"])
    earlier, missed = split_messages(parse_chat(chat_path), since, asked_on)
    if not missed:
        return []
    prompt = build_prompt(earlier, missed, since, asked_on)
    return clean_events(request_events(prompt), asked_on.date())


def parse_time(text):
    """Parse a time as written in a question."""
    return datetime.strptime(text, QUESTION_TIME_FORMAT)


def parse_chat(chat_path):
    """Read an exported chat into messages, keeping every line of multi-line messages."""
    with open(chat_path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    messages = []
    for line in lines:
        match = MESSAGE_PATTERN.match(line)
        if match:
            clean_time = SPACE_PATTERN.sub(" ", match["time"].strip())
            try:
                sent = datetime.strptime(match["date"] + " " + clean_time, CHAT_TIME_FORMAT)
            except ValueError:
                continue  # looks like a header but is not a real date
            messages.append({"time": sent, "sender": match["sender"], "text": match["text"]})
        elif messages and not SYSTEM_PATTERN.match(line):
            messages[-1]["text"] += "\n" + line
    return messages


def split_messages(messages, since, asked_on):
    """Return (recent messages before the student left, messages the student missed)."""
    earlier = [m for m in messages if m["time"] < since][-CONTEXT_SIZE:]
    missed = [m for m in messages if since <= m["time"] <= asked_on]
    return earlier, missed


def format_messages(messages):
    """Render messages as one timestamped entry each."""
    return "".join(
        f"[{m['time'].strftime(PROMPT_TIME_FORMAT)}] {m['sender']}: {m['text']}\n" for m in messages
    )


def build_calendar(since, asked_on):
    """List dates with weekdays so that the small model does not have to count them."""
    first = since.date()
    last = asked_on.date() + timedelta(days=CALENDAR_DAYS_AHEAD)
    days = (first + timedelta(days=offset) for offset in range((last - first).days + 1))
    return ", ".join(day.strftime(CALENDAR_FORMAT) for day in days)


def build_prompt(earlier, missed, since, asked_on):
    """Fill the extraction prompt."""
    return PROMPT_TEMPLATE.format(
        calendar=build_calendar(since, asked_on),
        context=format_messages(earlier) or NO_CONTEXT,
        since=since.strftime(PROMPT_TIME_FORMAT),
        asked_on=asked_on.strftime(PROMPT_TIME_FORMAT),
        window=format_messages(missed),
    )


def parse_reply(reply):
    """Return the JSON list inside a model reply, or None if there is no valid one."""
    try:
        return json.loads(reply[reply.index("["): reply.rindex("]") + 1])
    except ValueError:
        return None


def request_events(prompt):
    """Ask the model for events, retrying a limited number of times on a malformed reply."""
    for attempt in range(MAX_ATTEMPTS):
        reply = chat(
            [{"role": "user", "content": prompt}],
            model=MODEL,
            max_tokens=MAX_TOKENS,
            temperature=RETRY_TEMPERATURE if attempt else FIRST_TEMPERATURE,
        )
        items = parse_reply(reply)
        if items is not None:
            return items
    logger.warning(GAVE_UP_WARNING, MAX_ATTEMPTS)
    return []


def clean_event(item, cutoff):
    """Return a normalised event, or None if it is invalid or dated before the cutoff."""
    if not isinstance(item, dict):
        return None
    course = str(item.get("course", "")).strip().upper()
    kind = str(item.get("kind", "")).strip().lower()
    date_text = str(item.get("date", "")).strip()[:DATE_LENGTH]
    if course not in VALID_COURSES or kind not in VALID_KINDS:
        return None
    try:
        event_date = datetime.strptime(date_text, DATE_FORMAT).date()
    except ValueError:
        return None
    if event_date < cutoff:
        return None
    return {"course": course, "kind": kind, "date": date_text}


def clean_events(items, cutoff):
    """Validate every event and drop duplicates, keeping the original order."""
    unique = {}
    for item in items:
        event = clean_event(item, cutoff)
        if event:
            unique.setdefault(tuple(event.values()), event)
    return list(unique.values())
