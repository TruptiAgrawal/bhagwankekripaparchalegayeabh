"""'What did I miss?' agent for a class WhatsApp group.

Given an exported WhatsApp chat and a question of the form "I was offline from X to Y, what did I
miss?", returns the quizzes, exams, labs, vivas and assignment deadlines that were announced or
changed while the student was away and are still coming up.
"""

from __future__ import annotations

import json
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from harness.llm import chat

MODEL_NAME = "qwen3.5-4b"
CONTEXT_MESSAGE_LIMIT = 25
CALENDAR_LOOKAHEAD_DAYS = 28
MAX_RETRIES = 3
INITIAL_TEMPERATURE = 0.0
RETRY_TEMPERATURE = 0.2
DATE_STRIP = 10
MAX_OUTPUT_TOKENS = 256

DATE_FORMAT = "%Y-%m-%d"
QUESTION_TIME_FORMAT = "%Y-%m-%d %H:%M"
CHAT_TIME_FORMAT = "%d/%m/%y %I:%M %p"
CHAT_TIME_FORMAT_IOS = "%d/%m/%y %I:%M:%S %p"
DISPLAY_TIME_FORMAT = "%a %Y-%m-%d %I:%M %p"

VALID_COURSES = frozenset({"DSA", "OS", "CN", "DBMS", "PROB"})
COURSE_ALIASES = {
    "PROBABILITY": "PROB",
    "PROBABILITY AND STATISTICS": "PROB",
    "STATS": "PROB",
    "STATISTICS": "PROB",
    "OPERATING SYSTEMS": "OS",
    "COMPUTER NETWORKS": "CN",
    "DATA STRUCTURES": "DSA",
}

VALID_KINDS = frozenset({"quiz", "exam", "assignment", "lab", "viva"})
KIND_ALIASES = {
    "quizzes": "quiz",
    "exams": "exam",
    "assignments": "assignment",
    "labs": "lab",
    "vivas": "viva",
}

MESSAGE_PATTERN = re.compile(
    r"^\u200e?\[?(?P<date>\d\d/\d\d/\d\d), (?P<time>\d{1,2}:\d\d(?P<sec>:\d\d)?[\s\u202f][ap]m)(?:\]| -) "
    r"(?P<sender>[^:]+): (?P<text>.*)$",
    re.IGNORECASE,
)
SYSTEM_PATTERN = re.compile(
    r"^\u200e?\[?\d\d/\d\d/\d\d, \d{1,2}:\d\d(?::\d\d)?[\s\u202f][ap]m(?:\]| -) ",
    re.IGNORECASE,
)
WHITESPACE_PATTERN = re.compile(r"[\s\u202f]+")
NOISE_EXACT_PATTERN = re.compile(
    r"^(?:"
    r"<media omitted>|(?:image|video|audio|sticker|document|gif) omitted|"
    r"this message was deleted|you deleted this message|null|"
    r"\+1|ok(?:ay|ie)?|k+|lol|l+m+a+o+|rofl|(?:ha)+|(?:he)+|"
    r"nice|cool|same|true|facts|rip|f|"
    r"thanks|thank you|thx|ty|np|welcome|gm|gn|good morning|good night|bro|bhai"
    r")[!.\s?]*$",
    re.IGNORECASE,
)

PROMPT_TEMPLATE = """You extract upcoming academic events from a college class WhatsApp group.
Valid courses: {courses}.
Valid kinds: {kinds}.

Calendar reference:
{calendar_ref}

EARLIER CONTEXT (sent BEFORE the student went offline — use ONLY to understand replies in NEW MESSAGES; do NOT include events from here unless NEW MESSAGES updates/changes them):
{context_text}

NEW MESSAGES (sent while the student was offline, from {since_str} to {asked_on_str}):
{window_text}

Rules:
- Include an event ONLY if a message in NEW MESSAGES announced or changed it.
- If NEW MESSAGES changes/reschedules an event (including one from EARLIER CONTEXT), include only the latest date and venue.
- Exclude any event that was cancelled in NEW MESSAGES.
- Resolve relative dates (e.g. 'tomorrow', 'next Friday', '13th') using the [Day YYYY-MM-DD] timestamp of the message and the Calendar reference.
- For "venue", use the room/lab/hall as named in the chat (e.g. "H105", "SH1", "Lab 2"), or null if none is given (ignore "moodle" or "in class").
- Merge duplicates of the same event.
- Reply with ONLY a JSON list of objects with keys "course", "kind", "date" (YYYY-MM-DD), "venue" (string or null). No explanation, no prose. If none, reply [].
"""


def parse_chat(chat_path: str) -> list[dict[str, Any]]:
    """Parse an exported WhatsApp chat file, preserving multi-line messages."""
    lines = Path(chat_path).read_text(encoding="utf-8").splitlines()
    messages: list[dict[str, Any]] = []

    for line in lines:
        match = MESSAGE_PATTERN.match(line)
        if match:
            clean_time = WHITESPACE_PATTERN.sub(" ", match.group("time").strip())
            time_fmt = CHAT_TIME_FORMAT_IOS if match.group("sec") else CHAT_TIME_FORMAT
            try:
                timestamp = datetime.strptime(
                    f"{match.group('date')} {clean_time}",
                    time_fmt,
                )
            except ValueError:
                continue
            messages.append(
                {
                    "time": timestamp,
                    "sender": match.group("sender"),
                    "text": match.group("text"),
                }
            )
        elif messages and not SYSTEM_PATTERN.match(line):
            messages[-1]["text"] = f"{messages[-1]['text']}\n{line}"

    return messages


def is_noise_message(text: str) -> bool:
    """Return True only for zero-signal chatter that cannot carry event info."""
    stripped = text.strip()
    if not stripped or stripped.startswith("\u200e"):
        return True
    if NOISE_EXACT_PATTERN.match(stripped):
        return True
    return not any(char.isalnum() for char in stripped)


def slice_messages(
    messages: list[dict[str, Any]],
    since: datetime,
    asked_on: datetime,
    context_limit: int = CONTEXT_MESSAGE_LIMIT,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return filtered (pre_window_context, missed_window) message lists."""
    pre_window = [
        msg
        for msg in messages
        if msg["time"] < since and not is_noise_message(msg["text"])
    ][-context_limit:]
    window_msgs = [
        msg
        for msg in messages
        if since <= msg["time"] <= asked_on and not is_noise_message(msg["text"])
    ]
    return pre_window, window_msgs


def format_messages(messages: list[dict[str, Any]]) -> str:
    """Format messages with explicit weekday and ISO date timestamps."""
    if not messages:
        return "(none)"
    return "\n".join(
        f"[{msg['time'].strftime(DISPLAY_TIME_FORMAT)}] {msg['sender']}: {msg['text']}"
        for msg in messages
    )


def build_calendar_reference(start_date: date, end_date: date) -> str:
    """Build a compact weekday-to-date lookup strip for calendar math."""
    total_days = (end_date - start_date).days + 1
    return ", ".join(
        (start_date + timedelta(days=offset)).strftime("%a %Y-%m-%d")
        for offset in range(max(0, total_days))
    )


def build_prompt(
    context_msgs: list[dict[str, Any]],
    window_msgs: list[dict[str, Any]],
    since: datetime,
    asked_on: datetime,
) -> str:
    """Build the single-call extraction prompt."""
    calendar_ref = build_calendar_reference(
        since.date(),
        asked_on.date() + timedelta(days=CALENDAR_LOOKAHEAD_DAYS),
    )
    return PROMPT_TEMPLATE.format(
        courses=", ".join(sorted(VALID_COURSES)),
        kinds=", ".join(sorted(VALID_KINDS)),
        calendar_ref=calendar_ref,
        context_text=format_messages(context_msgs),
        since_str=since.strftime(DISPLAY_TIME_FORMAT),
        asked_on_str=asked_on.strftime(DISPLAY_TIME_FORMAT),
        window_text=format_messages(window_msgs),
    )


def extract_json_list(reply: str) -> list[Any] | None:
    """Extract and parse a JSON list from an LLM reply, or return None."""
    start = reply.find("[")
    end = reply.rfind("]")
    if start == -1 or end == -1 or end < start:
        return None
    try:
        parsed = json.loads(reply[start : end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, list) else None


def query_llm(prompt: str) -> list[Any]:
    """Call the model with bounded retries until a valid JSON list is returned."""
    for attempt in range(MAX_RETRIES):
        temperature = INITIAL_TEMPERATURE if attempt == 0 else RETRY_TEMPERATURE
        reply = chat(
            [{"role": "user", "content": prompt}],
            model=MODEL_NAME,
            temperature=temperature,
            max_tokens=MAX_OUTPUT_TOKENS,
        )
        parsed = extract_json_list(reply)
        if parsed is not None:
            return parsed
    return []


def postprocess_events(raw_items: list[Any], cutoff_date: date) -> list[dict[str, str | None]]:
    """Validate, normalize, filter past dates, deduplicate, and sort events."""
    events: list[dict[str, str | None]] = []
    seen: set[tuple[str, str, str]] = set()

    for item in raw_items:
        if not isinstance(item, dict):
            continue

        raw_course = str(item.get("course", "")).strip().upper()
        course = COURSE_ALIASES.get(raw_course, raw_course)

        raw_kind = str(item.get("kind", "")).strip().lower()
        kind = KIND_ALIASES.get(raw_kind, raw_kind)

        date_str = str(item.get("date", "")).strip()[:DATE_STRIP]
        if course not in VALID_COURSES or kind not in VALID_KINDS:
            continue

        try:
            event_date = datetime.strptime(date_str, DATE_FORMAT).date()
        except ValueError:
            continue

        if event_date < cutoff_date:
            continue

        raw_venue = item.get("venue")
        venue = str(raw_venue).strip() if raw_venue is not None else None
        if not venue or venue.lower() in {"null", "none", "n/a", "unknown"}:
            venue = None

        key = (course, kind, date_str)
        if key not in seen:
            seen.add(key)
            events.append({"course": course, "kind": kind, "date": date_str, "venue": venue})

    events.sort(key=lambda ev: (ev["date"], ev["course"], ev["kind"]))
    return events


def answer(question: dict[str, Any], chat_path: str) -> list[dict[str, str | None]]:
    """Return upcoming academic events announced or changed during the offline window."""
    messages = parse_chat(chat_path)
    since = datetime.strptime(question["since"], QUESTION_TIME_FORMAT)
    asked_on = datetime.strptime(question["asked_on"], QUESTION_TIME_FORMAT)

    context_msgs, window_msgs = slice_messages(messages, since, asked_on)
    if not window_msgs:
        return []

    prompt = build_prompt(context_msgs, window_msgs, since, asked_on)
    raw_items = query_llm(prompt)
    return postprocess_events(raw_items, asked_on.date())
