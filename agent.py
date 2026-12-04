"""'What did I miss?' agent for a class WhatsApp group.

Given an exported WhatsApp chat and a question of the form "I was offline from X to Y, what did I
miss?", it returns the quizzes, exams, labs, vivas and assignment deadlines that were announced or
changed while the student was away and are still coming up.

This is the version your team starts from. It works, but it was written in a hurry.
"""

import json
import re
from datetime import datetime

from harness.llm import chat


def answer(question, chat_path):
    # read the chat file
    with open(chat_path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    msgs = []
    for line in lines:
        try:
            m = re.match(r"(?P<date>\d\d/\d\d/\d\d), (?P<time>\d{1,2}:\d\d [ap]m) - (?P<sender>[^:]+): (?P<text>.*)", line)
            t = datetime.strptime(m["date"] + " " + m["time"], "%d/%m/%y %I:%M %p")
            msgs.append({"time": t, "sender": m["sender"], "text": m["text"]})
        except:
            pass

    since = datetime.strptime(question["since"], "%Y-%m-%d %H:%M")
    asked_on = datetime.strptime(question["asked_on"], "%Y-%m-%d %H:%M")

    # step 1 (filter): ask the model about every message in the window
    relevant = []
    for i, msg in enumerate(msgs):
        if not since <= msg["time"] <= asked_on:
            continue
        prompt = ("You are a helpful assistant for college students. You read messages from a class WhatsApp "
                  "group and help students keep track of quizzes, exams, labs, vivas and assignment deadlines.\n\n"
                  "Here is a message from the group, sent by " + msg["sender"] + " on "
                  + msg["time"].strftime("%A %d %B %Y at %I:%M %p") + ":\n\n" + msg["text"] + "\n\n"
                  "Is this message about an academic event (a quiz, exam, lab, viva or assignment deadline), "
                  "or does it change or cancel one, or answer a question about one? Answer YES or NO first, "
                  "then explain your reasoning in one sentence.")
        reply = chat([{"role": "user", "content": prompt}], model="qwen3.5-4b")
        if reply.strip().upper().startswith("YES"):
            relevant.append(i)

    # step 2 (extract): pull the event details out of each relevant message
    events = []
    for i in relevant:
        msg = msgs[i]
        context = ""
        for j in range(max(0, i - 40), i):
            context = context + "[" + msgs[j]["time"].strftime("%d %b %I:%M %p") + "] " + msgs[j]["sender"] + ": " + msgs[j]["text"] + "\n"
        prompt = ("You are a helpful assistant for college students. You read messages from a class WhatsApp "
                  "group and help students keep track of quizzes, exams, labs, vivas and assignment deadlines.\n\n"
                  "Earlier messages in the group, for context:\n" + context + "\n"
                  "The message to look at, sent by " + msg["sender"] + " on "
                  + msg["time"].strftime("%A %d %B %Y at %I:%M %p") + ":\n" + msg["text"] + "\n\n"
                  "List every academic event this message announces, changes or cancels. Courses are DSA, OS, CN, "
                  "DBMS and PROB (probability and statistics). Kinds are quiz, exam, assignment, lab and viva. "
                  "Work out the exact date of each event (the year is 2026). Explain your reasoning in a few "
                  "sentences first. Then give a JSON list at the end inside ```json ``` where each item has "
                  "\"course\", \"kind\", \"date\" (YYYY-MM-DD) and \"status\" (\"new\", \"changed\" or \"cancelled\").")
        tries = 0
        while True:
            # retry a little more randomly each time, in case the reply had no valid JSON
            reply = chat([{"role": "user", "content": prompt}], model="qwen3.5-4b", temperature=0.3 * tries)
            try:
                found = re.findall(r"```json(.*?)```", reply, re.S)
                items = json.loads(found[-1])
                new = []
                for item in items:
                    item["sent"] = msg["time"].strftime("%Y-%m-%d %H:%M")
                    item["message"] = msg["text"]
                    new.append(item)
                events.extend(new)
                break
            except Exception:
                tries = tries + 1
                if tries > 8:
                    break

    # step 3 (resolve): merge everything into the final list
    window_text = ""
    for msg in msgs:
        if since <= msg["time"] <= asked_on:
            window_text = window_text + "[" + msg["time"].strftime("%d %b %I:%M %p") + "] " + msg["sender"] + ": " + msg["text"] + "\n"
    prompt = ("You are a helpful assistant for college students. You read messages from a class WhatsApp "
              "group and help students keep track of quizzes, exams, labs, vivas and assignment deadlines.\n\n"
              "A student was offline from " + since.strftime("%A %d %B %Y %I:%M %p") + " to "
              + asked_on.strftime("%A %d %B %Y %I:%M %p") + ". These are all the messages they missed:\n\n"
              + window_text + "\nThese events were extracted from those messages, in order:\n"
              + json.dumps(events, indent=2) + "\n\n"
              "Build the final list of events the student needs to know about. Merge duplicates of the same "
              "event. When an event was changed later, keep only the latest version. Remove cancelled events. "
              "Remove events whose date is before " + asked_on.strftime("%Y-%m-%d") + ". "
              "Reply with only a JSON list where each item has \"course\", \"kind\" and \"date\" (YYYY-MM-DD).")
    final = []
    tries = 0
    while True:
        reply = chat([{"role": "user", "content": prompt}], model="qwen3.5-4b")
        try:
            text = reply[reply.index("["): reply.rindex("]") + 1]
            final = json.loads(text)
            break
        except Exception:
            tries = tries + 1
            if tries > 8:
                break

    # step 4 (summarise): write a friendly note for the student
    prompt = ("You are a helpful assistant for college students. You read messages from a class WhatsApp "
              "group and help students keep track of quizzes, exams, labs, vivas and assignment deadlines.\n\n"
              "Messages the student missed:\n" + window_text + "\n"
              "Upcoming events:\n" + json.dumps(final, indent=2) + "\n\n"
              "Write a friendly message to the student that sums up what they missed in the group, "
              "including the upcoming events, any gossip and anything else they might find useful.")
    summary = chat([{"role": "user", "content": prompt}], model="qwen3.5-4b")

    return final
