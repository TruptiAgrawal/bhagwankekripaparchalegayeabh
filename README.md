# What did I miss?

SustAInd hackathon, 4 December 2026, SERC, IIIT Hyderabad

## The problem

You muted your class WhatsApp group for five days. When you come back there are about 60 new messages. Most of them are memes, "+1" and forwards about lost water bottles. Somewhere in between, the class representative (CR) moved a quiz, a deadline was extended, and someone replied "now 13th, same time" to a question you never saw.

This folder contains an agent that reads an exported WhatsApp chat and answers the question "what did I miss?". It gives back the quizzes, exams, labs, vivas and assignment deadlines that were announced or changed while you were away and that have not happened yet.

The agent works, but it is wasteful and hard to maintain.

Your job is to make it more sustainable in two ways.

1. Energy. Use less energy per answer. In practice this means fewer LLM calls, fewer input tokens and fewer output tokens.
2. Technical sustainability. Make the code easier to read, test and change, so that the next person can work on it without breaking it.

The answers must not get worse while you do this. If a cheaper agent misses a moved deadline, the student still misses the deadline.

## What you get

```
.env                      the address of the model server (already filled in)
agent.py                  the agent; this is the file you change
run.py                    runs the agent on the dev questions and prints the results
data/chat.txt             a class group chat exported from WhatsApp (Android), about 400 messages
data/dev_questions.json   seven dev questions with their correct answers
harness/llm.py            the only way to call the model (do not edit)
harness/evaluate.py       compares answers with the answer key (do not edit)
harness/smells.py         the code smell checker (do not edit)
harness/energy_model.json the joules per call, input token and output token (do not edit)
problem.pdf               the slides from the briefing
```

The chat is made up. All names and messages are fictional.

## Getting started

You need Python 3.10 or newer. Nothing else has to be installed. On macOS and Linux the command may be `python3` instead of `python`.

Unzip the folder, open a terminal in it, and put it under git so that you can commit as you go.

```
cd sustaind-hackathon
git init
git add .
git commit -m "Starting point"
```

The model runs on a server in the lab at `http://10.1.71.5:8090/v1`. The address is already in the file `.env` in this folder, and the harness reads it from there, so you do not have to set anything. File browsers often hide files whose names start with a dot, so you may not see `.env` until you list hidden files.

To check that your laptop can reach it, open http://10.1.71.5:8090/v1/models in a browser. The page should list `qwen3.5-4b`.

The server is only reachable from the campus network, so run the code on your laptop, not on Google Colab.

## The starting agent's numbers

Do not run the starting agent yourself. It makes about 60 LLM calls per question, and with every team running it the shared server would be busy for a long time. We ran it for you, and this is what `python run.py` printed.

```
dev-1: F1 0.67   73 LLM calls   2931 J
    missing  DSA quiz 2026-11-12
    wrong    CN lab 2026-11-03
dev-2: F1 0.44   72 LLM calls   2622 J
    missing  DBMS viva 2026-11-16
    missing  PROB assignment 2026-11-17
    wrong    DBMS assignment 2026-11-14
    wrong    DSA quiz 2026-11-16
    wrong    PROB assignment 2026-11-14
dev-3: F1 0.67   98 LLM calls   3858 J
    missing  CN assignment 2026-11-27
    wrong    CN assignment 2026-11-29
    wrong    OS exam 2026-11-27
dev-4: F1 0.57   61 LLM calls   2092 J
    missing  OS viva 2026-11-04
    wrong    DBMS lab 2026-11-04
    wrong    PROB quiz 2026-10-30
dev-5: F1 1.00   48 LLM calls   1651 J
dev-6: F1 1.00   32 LLM calls   1178 J
dev-7: F1 0.57   54 LLM calls   2686 J
    missing  CN exam 2026-12-07
    missing  DSA exam 2026-12-02
    wrong    CN assignment 2026-11-27

Quality       F1 0.680  (precision 0.654, recall 0.708)
Energy        17019 J
LLM calls     438  (142316 input tokens, 32512 output tokens)
Time          1018 s
Code smells   30  (run: python -m harness.smells)
```

"missing" lists events from the answer key that the agent did not find. "wrong" lists events it gave that are not in the answer key, for example because the date is off by a day.

This is your starting point. Once your agent is cheaper, run it yourself.

```
python run.py --only dev-1      one question, quicker while you experiment
python run.py                   all seven dev questions
python -m harness.smells        list the code smells (this one needs no server)
```

## What the agent must do

`agent.py` must define

```python
def answer(question: dict, chat_path: str) -> list[dict]:
```

`question` has an `id`, the time the student went offline (`since`), the time they came back and asked (`asked_on`), and the question text. `chat_path` is the path of an exported chat.

The function returns a list of events. Each event is a dict like this.

```json
{"course": "DSA", "kind": "quiz", "date": "2026-11-12"}
```

- `course` is one of `DSA`, `OS`, `CN`, `DBMS`, `PROB`.
- `kind` is one of `quiz`, `exam`, `assignment`, `lab`, `viva`.
- `date` is the date of the event, or the deadline, as `YYYY-MM-DD`.

An event belongs in the answer if a message sent between `since` and `asked_on` announced or changed it, it was not cancelled, and its date is on or after the day of `asked_on`. When a date was changed, only the latest date counts.

## Rules

- Every LLM call must go through `harness.llm.chat`. There is one model, Qwen3.5-4B, and everyone uses it.
- Do not edit anything in `harness/` or `run.py`, so that every team measures in the same way.
- Keep the `answer()` signature. You may add files, modules and tests.
- Plain Python code is allowed anywhere. You do not have to use the LLM for every step.
- The model supports tool calling. Pass `tools=[...]` to `chat()`, and it returns the assistant message with its `tool_calls` (see `harness/llm.py`). Tool definitions are sent as input tokens on every call, so they cost energy too.
- You may use any AI assistant you like. Its first suggestion often makes the answers worse, so run the dev questions before you keep a change.
- Commit your work often. We will ask you to make a commit at a fixed time during the hackathon.
- Tests go in a `tests/` folder, in files named `test_*.py`. Run them with `python -m unittest discover tests`. They should not call the model, so that they run in a second.

## How energy is counted

`harness/llm.py` counts the input and output tokens of every call and converts them to joules with a cost model that we measured on the lab's NVIDIA DGX Spark, the machine that runs the model. Output tokens cost much more than input tokens, because the model produces them one at a time. On the Spark, one input token costs 0.006 J and one output token costs 0.50 J, about 83 times as much. A call also costs 0.05 J on its own, which is small next to its tokens. Reasoning tokens from `thinking=True` count as output tokens even though you never see them.

All teams share one GPU, so a power meter on it would mix every team's work together. That is why the energy figure comes from your own token counts and not from the meter. Your number stays the same however busy the server is. Since everyone uses the same model and the same cost model, the numbers from different teams can be compared directly.

The time a run takes does depend on how busy the server is. It will be slower when every team is running at once, so do not read much into the "Time" line.

## What to measure

Teams are not ranked. At the end, each team shows what it changed and what it measured, so keep track of these as you go.

- Quality, as F1 on the dev questions, printed by `run.py`. F1 is a number between 0 and 1. It is high when you list the events that matter (recall) and leave out the ones that do not (precision). The starting agent scores 0.68. Try not to go below it.
- Energy, as the joules printed by `run.py`, compared with the starting agent's.
- Technical sustainability, as the number of code smells, whether you have tests that pass, and how easily your code copes with a change. Something will change during the hackathon, and you will see how hard it is to adapt.

When the server is busy, the model's answers can shift a little, so the same code can give an F1 a few hundredths higher or lower from one run to the next. Run a question twice before you trust a small difference.

A code smell is a pattern in code that tends to make it harder to maintain. `python -m harness.smells` lists the ones the checker knows about.

## Presentation

You get three minutes, and you can use them however you like. Show what you found most interesting, in any form.

If you are not sure where to start, these usually make good material.

- The changes you made and what each one did to energy and to F1.
- Something you tried that did not work, and why.
- How the change during the hackathon went. `git diff --stat` tells you how many lines it took.
- What you would do next with another hour.

## A few things worth knowing

The chat is messy on purpose, as real class groups are. Before you remove a step from the agent, check what that step was catching.
