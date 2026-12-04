"""'What did I miss?' agent for a class WhatsApp group.

Given an exported WhatsApp chat and a question of the form "I was offline from X to Y, what did I
miss?", it returns the quizzes, exams, labs, vivas and assignment deadlines that were announced or
changed while the student was away and are still coming up.
"""

import json
import re
from datetime import datetime, timedelta

from harness.llm import chat


def answer(question, chat_path):
    # read the chat file (preserving multi-line messages)
    with open(chat_path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    msgs = []
    msg_re = re.compile(
        r"^(?P<date>\d\d/\d\d/\d\d), (?P<time>\d{1,2}:\d\d[\s\u202f][ap]m) - (?P<sender>[^:]+): (?P<text>.*)$",
        re.IGNORECASE,
    )
    sys_re = re.compile(r"^\d\d/\d\d/\d\d, \d{1,2}:\d\d[\s\u202f][ap]m - ", re.IGNORECASE)
    for line in lines:
        m = msg_re.match(line)
        if m:
            try:
                clean_time = re.sub(r"[\s\u202f]+", " ", m["time"].strip())
                t = datetime.strptime(m["date"] + " " + clean_time, "%d/%m/%y %I:%M %p")
                msgs.append({"time": t, "sender": m["sender"], "text": m["text"]})
            except Exception:
                pass
        elif msgs and not sys_re.match(line):
            msgs[-1]["text"] = msgs[-1]["text"] + "\n" + line

    since = datetime.strptime(question["since"], "%Y-%m-%d %H:%M")
    asked_on = datetime.strptime(question["asked_on"], "%Y-%m-%d %H:%M")

    # split pre-window context and missed window (no emoji/noise prefiltering)
    pre_window = [msg for msg in msgs if msg["time"] < since][-25:]
    window_msgs = [msg for msg in msgs if since <= msg["time"] <= asked_on]

    if not window_msgs:
        return []

    context_text = ""
    for msg in pre_window:
        context_text = (
            context_text
            + "["
            + msg["time"].strftime("%a %Y-%m-%d %I:%M %p")
            + "] "
            + msg["sender"]
            + ": "
            + msg["text"]
            + "\n"
        )

    window_text = ""
    for msg in window_msgs:
        window_text = (
            window_text
            + "["
            + msg["time"].strftime("%a %Y-%m-%d %I:%M %p")
            + "] "
            + msg["sender"]
            + ": "
            + msg["text"]
            + "\n"
        )

    # build a compact calendar strip so the 4B model does not have to count weekdays
    cal_days = []
    d = since.date()
    end_d = asked_on.date() + timedelta(days=21)
    while d <= end_d:
        cal_days.append(d.strftime("%a %Y-%m-%d"))
        d = d + timedelta(days=1)
    calendar_ref = ", ".join(cal_days)

    # single batched LLM call (replaces steps 1, 2, 3, and deleted step 4)
    prompt = (
        "You extract upcoming academic events from a college class WhatsApp group.\n"
        "Valid courses: DSA, OS, CN, DBMS, PROB.\n"
        "Valid kinds: quiz, exam, assignment, lab, viva.\n\n"
        "Calendar reference:\n" + calendar_ref + "\n\n"
        "EARLIER CONTEXT (sent BEFORE the student went offline — use ONLY to understand replies "
        "in NEW MESSAGES; do NOT include events from here unless NEW MESSAGES updates/changes them):\n"
        + (context_text if context_text else "(none)\n")
        + "\nNEW MESSAGES (sent while the student was offline, from "
        + since.strftime("%a %Y-%m-%d %I:%M %p")
        + " to "
        + asked_on.strftime("%a %Y-%m-%d %I:%M %p")
        + "):\n"
        + window_text
        + "\nRules:\n"
        "- Include an event ONLY if a message in NEW MESSAGES announced or changed it.\n"
        "- If NEW MESSAGES changes/reschedules an event (including one from EARLIER CONTEXT), include only the latest date.\n"
        "- Exclude any event that was cancelled in NEW MESSAGES.\n"
        "- Resolve relative dates (e.g. 'tomorrow', 'next Friday', '13th') using the [Day YYYY-MM-DD] timestamp of the message and the Calendar reference.\n"
        "- Merge duplicates of the same event.\n"
        "- Reply with ONLY a JSON list of objects with keys \"course\", \"kind\", \"date\" (YYYY-MM-DD). No explanation, no prose. If none, reply [].\n"
    )

    raw_items = []
    tries = 0
    while tries < 3:
        reply = chat(
            [{"role": "user", "content": prompt}],
            model="qwen3.5-4b",
            temperature=0.0 if tries == 0 else 0.2,
        )
        try:
            text = reply[reply.index("["): reply.rindex("]") + 1]
            parsed = json.loads(text)
            if isinstance(parsed, list):
                raw_items = parsed
                break
        except Exception:
            tries = tries + 1

    # deterministic post-processing in Python
    valid_courses = {"DSA", "OS", "CN", "DBMS", "PROB"}
    valid_kinds = {"quiz", "exam", "assignment", "lab", "viva"}
    cutoff_date = asked_on.date()

    final = []
    seen = set()
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        course = str(item.get("course", "")).strip().upper()
        kind = str(item.get("kind", "")).strip().lower()
        date_str = str(item.get("date", "")).strip()[:10]
        if course not in valid_courses or kind not in valid_kinds:
            continue
        try:
            event_date = datetime.strptime(date_str, "%Y-%m-%d").date()
        except ValueError:
            continue
        if event_date < cutoff_date:
            continue
        key = (course, kind, date_str)
        if key not in seen:
            seen.add(key)
            final.append({"course": course, "kind": kind, "date": date_str})

    return final
