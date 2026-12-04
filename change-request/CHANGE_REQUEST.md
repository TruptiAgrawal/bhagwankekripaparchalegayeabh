# Change request

## Before you change anything

Commit your code now.

```
git add -A
git commit -m "Before change request"
```

If you are not using git, copy your whole folder and name the copy `before-cr`. At the end, `git diff --stat` against this commit shows how many lines the change took. Put that number in your presentation.

## What changed

Two things came in from the students who use the agent.

**1. Half the class uses iPhones.** An iPhone exports the chat in a different format. The agent has to read both formats, and it must work out by itself which one it was given.

```
Android   12/11/26, 9:14 pm - Priya: quiz shifted
iPhone    [12/11/26, 9:14:05 PM] Priya: quiz shifted
```

The new file `data/chat_ios.txt` is the dev chat exported from an iPhone. Open it and look at it before you write any code, because there are more differences than the timestamp.

**2. Students also want to know where.** Each event now needs a `venue` field. Use the room as the chat names it, for example `"H105"`, `"SH1"` or `"Lab 2"`. Use `null` when the chat does not give one. When the venue was changed, report the latest one.

```json
{"course": "CN", "kind": "exam", "date": "2026-11-19", "venue": "H204"}
```

## How to test

Copy the two files into your `data/` folder, then run

```
python run.py --chat data/chat_ios.txt --questions data/dev_questions_cr.json
python run.py --chat data/chat.txt --questions data/dev_questions_cr.json
```

`run.py` now also prints a line called "Other fields", which is the share of venues you got right. The Android chat must keep working.

Code freeze is at 1:30.

`change_request.pdf` has the slides we showed at 1:00.
