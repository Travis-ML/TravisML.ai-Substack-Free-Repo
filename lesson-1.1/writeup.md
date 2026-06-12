# Your First Real LLM Program

**Series 1: From API Call to Real System · Lesson 1.1 · 14 min read · 45 min to build**

There is a gap between using a chat interface and shipping code that uses a model, and it is wider than it looks. The chat app hides everything that matters to an engineer: what a request actually contains, what it costs, what happens when it fails. By the end of this lesson you will have a command-line tool, written by you, that calls a frontier model with a proper system prompt, streams the answer to your terminal, retries through transient failures, and tells you exactly what every question cost.

## What you'll build

A CLI called `ask` that takes a question and returns a researched answer. It is the seed of this series' project: over the next four lessons it grows structured outputs, tools, source-grounded citations, and an eval harness, until it is a working research assistant. Today it is about 80 lines of Python, and every line will be one you understand.

```
$ python ask.py "Why do container ships use bunker fuel instead of diesel?"
Bunker fuel (heavy fuel oil) is dramatically cheaper per unit of energy...

[claude-sonnet-4-6] 89 tokens in, 248 out, ~$0.00399, stop_reason=end_turn
```

**Where we are in the project:** nothing exists yet. This lesson builds the skeleton that everything else hangs on.

## Prerequisites

- Python 3.10+ and comfort with the command line
- An Anthropic API key ([console.anthropic.com](https://console.anthropic.com), $5 of credit is more than enough for the whole series)
- Total API cost for this lesson: well under $0.25

A note on provider choice: this series uses the Anthropic API because later series go deep on agentic patterns where it is the reference implementation. Everything conceptual here (messages, tokens, temperature, retries) transfers directly to OpenAI, Google, or any open-weights server; only the SDK names change.

## Concepts: four things the chat window hides from you

### 1. The API is stateless, and that changes how you think

When you use a chat app, it feels like the model remembers the conversation. It doesn't. Every single API call is a blank slate: you send the entire conversation history, the model produces one response, and then it forgets you exist.

A request has three parts you care about today:

```python
message = client.messages.create(
    model="claude-sonnet-4-6",        # which model
    max_tokens=1024,                  # hard cap on response length
    system="You are a terse research assistant.",   # standing instructions
    messages=[                        # the conversation so far
        {"role": "user", "content": "Why is the sky blue?"}
    ],
)
```

The `messages` list is the whole conversation, every time. "Memory" in a chat product is just the client appending to this list and re-sending it. This is the single most important mental-model shift in the lesson: state lives in your code, not in the model. When we build agents in Series 2, the agent loop is essentially a program that decides what goes into this list next.

The `system` parameter is separate from the messages on purpose. It carries standing instructions: who the model is, what rules it follows, what format it answers in. Models are trained to weight it heavily and to keep treating it as instructions even when a user message tries to override it. Behavior that belongs to your application goes in `system`; content that belongs to the user goes in `messages`. Keeping that boundary clean matters more in every subsequent lesson.

### 2. Tokens are the unit of everything

Models don't see words; they see tokens, chunks of roughly 3-4 English characters. "Container ship" is three tokens. Everything in this field is denominated in tokens: context limits, prices, latency, rate limits.

Every response tells you what you spent:

```python
print(message.usage.input_tokens, message.usage.output_tokens)
```

Pricing is per million tokens, with output costing roughly 5x input. As of this writing: claude-sonnet-4-6 is $3 in / $15 out per million, and claude-haiku-4-5 is $1 / $5. So a typical question to Sonnet, say 100 tokens in and 300 out, costs about half a cent. Cheap, but not free, and "not free" compounds fast once programs start calling models in loops. Building the habit of printing usage on every call now is what makes the cost engineering in Series 6 routine instead of terrifying.

`max_tokens` is your output cap, and it is a budget, not a target. The model stops when it finishes or when it hits the cap, whichever comes first. If it hit the cap, the response's `stop_reason` is `"max_tokens"` instead of `"end_turn"`, and the answer is mid-sentence garbage. Real code checks this; ours will print it on every call so truncation is never silent.

### 3. Temperature is a dial, not a magic number

`temperature` (0 to 1 on this API) controls how the model samples its next token. At 0 it almost always picks the most likely one, so output is near-deterministic and conservative. At 1 it samples more freely, so output is varied and occasionally surprising. Neither end is "better": extraction and classification want 0, brainstorming wants something high, and a research assistant that should be factual but not robotic sits low, around 0.2. The notebook for this lesson runs the same prompt across the full range so you can see the drift with your own eyes rather than taking my word for it.

### 4. Failure is normal, and the API tells you how it failed

A network call to a service under heavy global load will fail on you, regularly, in predictable ways. The status codes you will actually meet:

| Code | Meaning | Correct reaction |
|------|---------|------------------|
| 401 | Bad API key | Fix the key. Retrying is pointless |
| 429 | Rate limited | Back off, retry |
| 500 | Server error | Retry |
| 529 | API overloaded | Back off harder, retry |

The pattern: 4xx errors (except 429) are your fault and retrying won't help; 429, 500, and 529 are transient and retrying with exponential backoff usually succeeds. You don't have to implement backoff yourself today: the SDK retries transient failures automatically (twice by default) with jittered exponential delays. What you do have to do is decide what happens when retries run out, because eventually they will, and a stack trace is not an acceptable user experience for a tool you intend to keep.

## The build

Five steps. Each one runs.

### Step 1 - Set up

```bash
mkdir research-assistant && cd research-assistant
python -m venv .venv && source .venv/bin/activate
pip install anthropic
export ANTHROPIC_API_KEY="sk-ant-..."
```

The key goes in an environment variable, not in code. This is not optional, even for toy projects; keys in code end up in git history, and keys in git history end up revoked at 2 a.m.

### Step 2 - Make one call

Create `first_call.py`:

```python
import anthropic

client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment

message = client.messages.create(
    model="claude-sonnet-4-6",
    max_tokens=1024,
    messages=[{"role": "user", "content": "Why is the sky blue? Two sentences."}],
)

print(message.content[0].text)
print(f"\n{message.usage.input_tokens} in / {message.usage.output_tokens} out, "
      f"stop_reason={message.stop_reason}")
```

Run it. You should see a two-sentence answer and something like `21 in / 43 out, stop_reason=end_turn`. Congratulations: that's the entire core mechanic. Everything else in this series is increasingly sophisticated arrangements of this one call.

Note `message.content[0].text` rather than `message.text`: content is a list of blocks, because responses can contain more than text. In lesson 1.3, tool-use blocks show up in that same list, so it's worth noticing the shape now.

### Step 3 - Give it a job with a system prompt

A bare model answers like a helpful generalist. We want a research assistant with consistent behavior. Add a system prompt:

```python
SYSTEM_PROMPT = """You are a research assistant that produces brief, factual answers.

Rules:
- Lead with the direct answer, then supporting detail.
- If you are not confident in a claim, say so explicitly.
- Keep answers under 300 words unless asked for more.
- Plain prose only: no headers, no bullet lists."""

message = client.messages.create(
    model="claude-sonnet-4-6",
    max_tokens=1024,
    temperature=0.2,
    system=SYSTEM_PROMPT,
    messages=[{"role": "user", "content": "Why is the sky blue?"}],
)
```

Run it with and without the system prompt and compare. The difference in shape and tone is your first taste of the most leveraged skill in this field: behavior you can get reliably from instructions is behavior you don't have to write code for.

Try to break it. Ask it something that tempts a bulleted list ("give me 5 reasons..."). Ask it to ignore its rules. Watching where instructions hold and where they bend is exactly the intuition you need later, when system prompts are load-bearing walls in agentic systems.

### Step 4 - Stream the response

Right now the program sits silent for several seconds, then dumps the whole answer. For anything interactive that's a bad experience, and for long outputs it risks HTTP timeouts. Streaming fixes both: the API sends the response as server-sent events while the model generates it, and the SDK wraps that in a clean iterator.

Replace the `create` call:

```python
with client.messages.stream(
    model="claude-sonnet-4-6",
    max_tokens=1024,
    temperature=0.2,
    system=SYSTEM_PROMPT,
    messages=[{"role": "user", "content": "Why is the sky blue?"}],
) as stream:
    for text in stream.text_stream:
        print(text, end="", flush=True)
    print()
    message = stream.get_final_message()
```

Two things to notice. `text_stream` yields text deltas as they arrive, which is what makes the terminal feel alive. And `get_final_message()` at the end hands you the same complete `Message` object that `create()` would have returned, with `usage` and `stop_reason` intact, so streaming costs you nothing in observability. Under the hood this is an event protocol (content block starts, deltas, stops) that we'll meet properly when we stream tool calls; today the iterator is all we need.

### Step 5 - Handle failure, then assemble the CLI

Here is the complete checkpoint program, `ask.py`:

```python
#!/usr/bin/env python3
"""ask.py - Lesson 1.1 checkpoint: a real CLI that talks to an LLM."""

import argparse
import os
import sys

import anthropic

SYSTEM_PROMPT = """You are a research assistant that produces brief, factual answers.

Rules:
- Lead with the direct answer, then supporting detail.
- If you are not confident in a claim, say so explicitly.
- Keep answers under 300 words unless asked for more.
- Plain prose only: no headers, no bullet lists."""

# USD per million tokens (input, output). Update when prices change.
PRICES = {
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-haiku-4-5": (1.00, 5.00),
}


def build_client() -> anthropic.Anthropic:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("Set the ANTHROPIC_API_KEY environment variable first.")
    # The SDK already retries 429/5xx with exponential backoff (default: 2
    # attempts). A CLI can afford more patience than a web server, so raise it.
    return anthropic.Anthropic(max_retries=4)


def ask(client, question: str, model: str, temperature: float, max_tokens: int):
    with client.messages.stream(
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": question}],
    ) as stream:
        for text in stream.text_stream:
            print(text, end="", flush=True)
        print()
        return stream.get_final_message()


def report_usage(message, model: str) -> None:
    u = message.usage
    line = f"[{model}] {u.input_tokens} tokens in, {u.output_tokens} out"
    if model in PRICES:
        p_in, p_out = PRICES[model]
        cost = (u.input_tokens * p_in + u.output_tokens * p_out) / 1_000_000
        line += f", ~${cost:.5f}"
    line += f", stop_reason={message.stop_reason}"
    print(line, file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the research assistant a question.")
    parser.add_argument("question")
    parser.add_argument("--model", default="claude-sonnet-4-6")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=1024)
    args = parser.parse_args()

    client = build_client()
    try:
        message = ask(client, args.question, args.model,
                      args.temperature, args.max_tokens)
    except anthropic.AuthenticationError:
        sys.exit("Authentication failed. Check ANTHROPIC_API_KEY.")
    except anthropic.RateLimitError:
        sys.exit("Still rate limited after retries. Wait a minute and try again.")
    except anthropic.APIConnectionError:
        sys.exit("Could not reach the API. Check your network and try again.")
    except anthropic.APIStatusError as e:
        sys.exit(f"API error {e.status_code}. Try again shortly.")

    report_usage(message, args.model)


if __name__ == "__main__":
    main()
```

The error handling deserves a closer look, because its structure is the lesson. We catch the most specific exceptions first and give each one a different, honest message: an auth failure tells the user to fix their key (no retry will save them), a rate-limit failure that survived four backoff attempts tells them to wait, a connection error points at the network. `APIStatusError` last, as the catch-all for anything else the API can throw. The usage report goes to stderr so you can pipe the answer somewhere clean: `python ask.py "..." > answer.txt` keeps the accounting on your screen and out of the file.

What this deliberately doesn't do, and production code would: structured logging instead of stderr prints, a timeout budget, and a circuit breaker if you were calling this in a loop. All of that arrives in Series 2 and 6, when there's a system around it to justify it.

## Checkpoint: run it

```bash
python ask.py "Why do container ships use bunker fuel instead of diesel?"
python ask.py --model claude-haiku-4-5 "Same question"
python ask.py --temperature 1.0 "Suggest an unusual name for a research CLI"
python ask.py --max-tokens 50 "Explain the history of the Suez Canal"
```

The first two let you compare a frontier model against a fast/cheap one on the same task, with the price difference printed for you. The last one should end mid-sentence with `stop_reason=max_tokens`: deliberate truncation, so you see exactly what it looks like before it ever surprises you.

If something breaks: `Authentication failed` means the env var isn't set in this shell (`echo $ANTHROPIC_API_KEY` to check). A hang of a few seconds before output on a flaky connection is usually the SDK quietly retrying, which is the system working as designed.

## Try this before next week

1. **Conversation mode.** Add a `--chat` flag that drops into a loop: read a question, stream the answer, append both turns to the `messages` list, repeat. You already know the key fact (the API is stateless, so you carry the history). Watch `input_tokens` grow each turn, and notice the cost implication of long conversations.
2. **A `--compare` flag.** Run the same question against Sonnet and Haiku, print both answers and a small cost/latency table. Reinforces: model choice is an engineering decision with a denominator, not a brand preference.
3. **Transcript writer.** A `--save` flag that appends each Q&A to `transcripts.md` with a timestamp, the model, settings, and cost. You are building the primitive that becomes observability in Series 6.

Worked solutions for all three are in the subscriber repo notebook for this lesson.

## What we actually learned

The program is small, but the four ideas under it are the ones everything else in this curriculum stands on. The API's statelessness means conversation, memory, and eventually agency are all things your code constructs by deciding what goes in the messages list. Tokens give every design decision a denominator: from now on you can ask "what does this cost?" about any feature in this series and actually answer. And treating failure as a first-class input, with typed exceptions and principled retries, is the habit that separates a script that worked once from a tool you'll still be using in lesson 1.5, when we point an eval harness at this exact program and find out whether the answers are any good.

## Next lesson

**1.2 - Structured Outputs You Can Trust:** today's program produces prose, which is fine for humans and useless for software. Next week we make the model return validated JSON that survives contact with real code: schemas, Pydantic, and the retry-on-invalid loop that turns "usually correct" into "correct or rejected." That's the bridge between an LLM that talks and an LLM your program can build on.

---

*Lesson write-ups are always free. Paid subscribers get the lessons repo: the complete runnable notebook for every lesson, with all code, solved challenges, and extra experiments, kept current as APIs change. Series 1 is free in full, so [the repo for this lesson](#) is open to everyone - it's a preview of exactly what subscribers get every week.*
