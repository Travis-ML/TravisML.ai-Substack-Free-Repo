# Structured Outputs You Can Trust

**Series 1: From API Call to Real System · Lesson 1.2 · 14 min read · 60 min to build**

Last week's CLI produces good prose, and prose is useless to software. The moment you want to store an answer in a database, filter it, count it, or feed it to another function, you need structure, and "I asked the model nicely for JSON" is not structure. By the end of this lesson you will have an extraction pipeline that turns raw text into validated, typed Python objects, and you will know exactly which failures the API now prevents for you and which ones are still your job.

## What you'll build

A CLI called `extract` that reads any text (an article, a transcript, a pasted blob) and produces machine-checked source notes: a title, a summary, a list of factual claims each tied to a verbatim quote, and a confidence rating. This is the data layer of our research assistant: in lesson 1.4 these structured notes become the raw material for cited answers.

```
$ python extract.py article.txt
{
  "title": "Red Sea Shipping Disruptions Continue",
  "summary": "Attacks on commercial vessels have rerouted...",
  "claims": [
    {
      "statement": "Suez transits fell roughly 50% year over year",
      "quote": "canal transits are down by half compared to last year",
      "confidence": "high"
    }
  ],
  "entities": ["Suez Canal", "Maersk", "Houthi movement"]
}

[claude-sonnet-4-6] attempt 1/3 ok, 1240 tokens in, 380 out, ~$0.00942
```

**Where we are in the project:** lesson 1.1 built `ask.py`, a streaming CLI that answers questions in prose. Today we build its sibling, the pipeline that turns unstructured text into typed data. Next week the two start working together when the model learns to call tools.

## Prerequisites

- [Lesson 1.1](#): working `ask.py`, API key set up, comfort with `messages.create()`
- `pip install pydantic` (the SDK already depends on it, so you likely have it)
- Total API cost for this lesson: under $0.50

## Concepts: the three layers of "valid"

### 1. Why prose breaks software, and why begging doesn't fix it

The obvious first move is to ask: "Respond with only JSON in this format: {...}". It works in your first test. Then you run it fifty times and meet the failure zoo: answers wrapped in markdown fences, a friendly "Here's the JSON you requested:" preamble, a trailing comma, a `confidence` of `"pretty high"` when you specified three allowed values, a missing field when the source text was thin. Each one crashes `json.loads()` or whatever sits behind it.

The deeper point: every prompt-only guarantee is probabilistic. You can push the failure rate down with better prompting, but a pipeline that runs a thousand times a day will find the tail. Engineering means moving guarantees out of the prompt and into the system, and that's exactly what the modern API lets you do.

### 2. Constrained decoding: the API can now guarantee syntax

The Messages API accepts an `output_config.format` parameter carrying a JSON Schema. This is not a stronger prompt. The API compiles your schema into a grammar and uses it to constrain sampling itself: at every step, tokens that would violate the schema are simply not available for the model to pick. Malformed JSON becomes impossible rather than unlikely.

```python
response = client.messages.create(
    model="claude-sonnet-4-6",
    max_tokens=2000,
    messages=[{"role": "user", "content": f"Extract key facts:\n\n{text}"}],
    output_config={
        "format": {
            "type": "json_schema",
            "schema": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "claims": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["title", "claims"],
                "additionalProperties": False,
            },
        }
    },
)
data = json.loads(response.content[0].text)  # cannot raise for syntax
```

Three costs you should know about, because nothing is free. First call with a new schema pays grammar-compilation latency (cached for 24 hours after). The API injects an explanatory system prompt, so input tokens tick up slightly. And two escape hatches remain where output can still violate the schema: a safety refusal (`stop_reason: "refusal"`) and truncation (`stop_reason: "max_tokens"`). You met `stop_reason` in lesson 1.1; here it graduates from diagnostic to control flow.

### 3. Schemas are contracts, so write them as code

Hand-writing JSON Schema gets old immediately. Pydantic models are the contract written once, in Python, and used three ways: the SDK derives the wire schema from them, validates the response against them, and hands you a typed object instead of a dict.

```python
class Claim(BaseModel):
    statement: str
    quote: str
    confidence: Literal["high", "medium", "low"]
```

That `Literal` is doing real work: in schema terms it becomes an enum, and constrained decoding makes `"pretty high"` unrepresentable. Field descriptions do real work too. They are transmitted with the schema, and the model reads them the way a developer reads docstrings. A schema with good descriptions is a prompt; treat it with the same care as your system prompt. This idea, definitions-as-prompts, comes back with force next week when tools enter the picture.

### 4. The API guarantees syntax. Semantics are still your job.

Here is the trap this lesson exists to teach. Constrained decoding guarantees the output *parses* and *matches the schema*. It cannot guarantee the output is *true to the source*. A claim can be schema-perfect and fabricated. A `quote` field can contain a beautifully formed string that appears nowhere in the article. The grammar has no opinion on that.

So validation has three layers, and you need all of them:

| Layer | Example failure it catches | Who enforces it |
|-------|---------------------------|-----------------|
| Syntax | trailing comma, markdown fence | API (constrained decoding) |
| Schema | missing field, invalid enum value | API + Pydantic |
| Semantics | quote not actually in the source | you |

For semantic failures the right move is the retry-on-invalid loop: check the output, and if it fails, ask again *with the failure report in the prompt*. Models are good at fixing mistakes they can see. A bounded loop (three attempts, then give up loudly) converts "usually faithful" into "faithful or rejected," which is the property the rest of your system gets to rely on.

## The build

Four steps, from fragile to trustworthy.

### Step 1 - Feel the naive failure

Worth doing once so you never argue with anyone about whether it's necessary. Grab any article text into `article.txt`, then:

```python
import json
import anthropic

client = anthropic.Anthropic(max_retries=4)
text = open("article.txt").read()

prompt = f"""Extract the title and 3 key claims from this article.
Respond with ONLY valid JSON: {{"title": str, "claims": [str, ...]}}

{text}"""

m = client.messages.create(
    model="claude-sonnet-4-6",
    max_tokens=1000,
    temperature=1.0,
    messages=[{"role": "user", "content": prompt}],
)
print(json.loads(m.content[0].text))
```

Run it a handful of times (temperature 1.0 stacks the deck to make failures arrive faster). You will likely see it work several times and then die on a markdown fence or a chatty preamble. The notebook runs this twenty times and tallies the carnage; the write-up version of the lesson is simply: this approach has a tail, and production finds tails.

### Step 2 - Make syntax impossible to get wrong

Same extraction, with the schema moved out of the prompt and into `output_config` (full code in the concepts section above). Run it twenty times at temperature 1.0: `json.loads` never fails, because it can't. Notice in passing that your prompt got shorter and cleaner. All the "ONLY valid JSON, no preamble, no markdown" pleading is gone, replaced by a parameter. Prompts should carry intent; format enforcement now lives in the request structure.

### Step 3 - Promote the schema to a Pydantic contract

Create the heart of the pipeline, `schema.py` thinking, then fold it into `extract.py`:

```python
from typing import Literal
from pydantic import BaseModel, Field

class Claim(BaseModel):
    statement: str = Field(description="One factual claim, stated plainly in your own words")
    quote: str = Field(description="The exact, verbatim substring of the source that supports this claim. Copy it character for character.")
    confidence: Literal["high", "medium", "low"] = Field(
        description="high: stated directly by the source. medium: strongly implied. low: hedged or single-sourced.")

class SourceNotes(BaseModel):
    title: str = Field(description="The source's title, or a 5-10 word descriptive title if none")
    summary: str = Field(description="2-3 sentence neutral summary")
    claims: list[Claim] = Field(description="The 3-8 most important factual claims")
    entities: list[str] = Field(description="People, organizations, and places central to the text")
```

Then the call becomes:

```python
response = client.messages.parse(
    model="claude-sonnet-4-6",
    max_tokens=2000,
    messages=[{"role": "user", "content": f"Take research notes on this text:\n\n{text}"}],
    output_format=SourceNotes,
)
notes = response.parsed_output   # a SourceNotes instance, not a dict
print(notes.claims[0].confidence)  # typed, autocompletes, mypy-checkable
```

`messages.parse()` is `create()` plus the contract: it derives the JSON Schema from your model, sends it as `output_config`, validates what comes back, and gives you `parsed_output` as a real object. One subtlety worth knowing: the API's schema support is deliberately limited (no `minLength`, no numeric bounds), so the SDK strips unsupported constraints from the wire schema, folds them into field descriptions, and still enforces the original constraints when validating the response. Your contract holds even where the grammar can't carry it.

### Step 4 - Validate semantics, retry with feedback

The quote field is our tripwire. If the model paraphrases instead of copying, the claim's provenance is broken, and no grammar will catch it. So we check it ourselves, and feed failures back:

```python
def semantic_problems(notes: SourceNotes, source: str) -> list[str]:
    problems = []
    for i, claim in enumerate(notes.claims):
        if claim.quote not in source:
            problems.append(
                f"claims[{i}].quote is not a verbatim substring of the source. "
                f"You wrote: \"{claim.quote[:80]}...\" Copy the exact text instead.")
    if not notes.claims:
        problems.append("claims is empty; extract at least one claim.")
    return problems


def extract(client, text: str, max_attempts: int = 3) -> SourceNotes:
    feedback = ""
    for attempt in range(1, max_attempts + 1):
        prompt = f"Take research notes on this text:\n\n{text}"
        if feedback:
            prompt += ("\n\nYour previous attempt failed these checks. "
                       f"Fix them and try again:\n{feedback}")
        response = client.messages.parse(
            model="claude-sonnet-4-6",
            max_tokens=2000,
            temperature=0.2,
            messages=[{"role": "user", "content": prompt}],
            output_format=SourceNotes,
        )
        if response.stop_reason == "max_tokens":
            raise RuntimeError("Truncated: raise max_tokens and retry.")
        notes = response.parsed_output
        problems = semantic_problems(notes, text)
        if not problems:
            print(f"[extract] attempt {attempt}/{max_attempts}: ok", file=sys.stderr)
            return notes
        feedback = "\n".join(f"- {p}" for p in problems)
        print(f"[extract] attempt {attempt}/{max_attempts}: "
              f"{len(problems)} problem(s), retrying", file=sys.stderr)
    raise RuntimeError(f"Extraction failed semantic checks after {max_attempts} attempts:\n{feedback}")
```

Read the shape of this loop carefully, because you will write it many more times in this curriculum: attempt, check, feed the checker's report back, bound the attempts, fail loudly. It is the same structure as a critic loop in Series 2 and an eval-driven retry in Series 6, just at the smallest possible scale. Note also what the loop does *not* do: it never retries syntax or schema failures, because those can no longer happen. Each layer of guarantee shrinks what the layer above must handle.

The full `extract.py` in the repo wraps this in the same CLI conventions as `ask.py`: argparse, a file-or-stdin input, the typed exception handling from lesson 1.1, JSON to stdout, diagnostics to stderr.

## Checkpoint: run it

```bash
# any article, blog post, or transcript saved as text
python extract.py article.txt

# or pipe straight from ask.py: structured notes on a generated answer
python ask.py "Summarize the current state of the Panama Canal drought" | python extract.py -

# pretty-print and query it like data, because now it is data
python extract.py article.txt | python -m json.tool
python extract.py article.txt | python -c "import json,sys; print(len(json.load(sys.stdin)['claims']))"
```

Expected: valid JSON on stdout every run, attempt diagnostics on stderr. To see the retry loop earn its keep, watch stderr across several runs: most extractions pass on attempt 1, and occasionally you'll catch an `attempt 2` where a paraphrased quote got bounced and corrected.

If something breaks: a noticeable delay on the very first run is grammar compilation for your new schema (cached afterwards, so run two is fast). If you consistently fail with truncation on long articles, raise `--max-tokens`; structured outputs can't save a response that ran out of budget mid-object.

## Try this before next week

1. **Batch mode.** Point `extract.py` at a folder: extract every `.txt` file into one `notes.jsonl`, one JSON object per line, skipping files that fail after three attempts and reporting them at the end. Hint: the per-file logic doesn't change at all; this is about building pipelines around a reliable unit. Reinforces: reliable units compose.
2. **Evolve the schema.** Add a `published_date: str | None` field and a per-claim `stance: Literal["reported", "opinion", "disputed"]`. Watch what happens on the first run after the change (grammar recompile) and check how the model handles sources with no date. Reinforces: schemas are living contracts, and optional fields are design decisions.
3. **The faithfulness judge.** Write `judge.py`: a second `parse()` call that takes the source and your extracted notes and returns `{"faithful": bool, "issues": [str]}` for each claim. Compare what it catches versus the verbatim-quote check. Reinforces: programmatic checks catch what they encode; model-based checks catch what you didn't think to encode. This is the seed of lesson 1.5.

Worked solutions for all three are in the subscriber repo notebook for this lesson.

## What we actually learned

The lesson looks like it's about JSON, but it's really about where guarantees live. Prompt-level guarantees are probabilistic; parameter-level guarantees (constrained decoding) are absolute but narrow; code-level guarantees (semantic validation with bounded retries) cover what the grammar can't see. A system you can trust is layered exactly this way, with each layer handling the failures the one below can't express. And the retry-with-feedback loop you wrote today is the embryonic form of self-correction, which is most of what makes agents in Series 2 feel intelligent.

## Next lesson

**1.3 - Giving the Model Tools:** our assistant can write structured data, but it still only knows what's in its training data and what we paste into the prompt. Next week the model gets hands: a calculator and live web search it can decide to call, and you build the request-execute-respond round trip that powers every agent you've ever seen. That round trip is the single most important mechanic in this entire curriculum.

---

*Lesson write-ups are always free. Paid subscribers get the lessons repo: the complete runnable notebook for every lesson, with all code, solved challenges, and extra experiments, kept current as APIs change. Series 1 is free in full, so [the repo for this lesson](#) is open to everyone - it's a preview of exactly what subscribers get every week.*
