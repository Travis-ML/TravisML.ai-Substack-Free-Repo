#!/usr/bin/env python3
"""extract.py - Lesson 1.2 checkpoint: prose in, validated JSON out."""

import argparse
import os
import sys
from typing import Literal

import anthropic
from pydantic import BaseModel, Field

# ---------------------------------------------------------------- contract

class Claim(BaseModel):
    statement: str = Field(
        description="One factual claim, stated plainly in your own words")
    quote: str = Field(
        description="The exact, verbatim substring of the source that supports "
                    "this claim. Copy it character for character.")
    confidence: Literal["high", "medium", "low"] = Field(
        description="high: stated directly by the source. medium: strongly "
                    "implied. low: hedged or single-sourced.")


class SourceNotes(BaseModel):
    title: str = Field(
        description="The source's title, or a 5-10 word descriptive title if none")
    summary: str = Field(description="2-3 sentence neutral summary")
    claims: list[Claim] = Field(
        description="The 3-8 most important factual claims")
    entities: list[str] = Field(
        description="People, organizations, and places central to the text")


# ---------------------------------------------------------------- pipeline

def build_client() -> anthropic.Anthropic:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("Set the ANTHROPIC_API_KEY environment variable first.")
    return anthropic.Anthropic(max_retries=4)


def semantic_problems(notes: SourceNotes, source: str) -> list[str]:
    """Checks the grammar can't do: is the output true to the source?"""
    problems = []
    for i, claim in enumerate(notes.claims):
        if claim.quote not in source:
            problems.append(
                f"claims[{i}].quote is not a verbatim substring of the source. "
                f"You wrote: \"{claim.quote[:80]}...\" Copy the exact text instead.")
    if not notes.claims:
        problems.append("claims is empty; extract at least one claim.")
    return problems


def extract(client, text: str, model: str, max_tokens: int,
            max_attempts: int = 3) -> SourceNotes:
    feedback = ""
    for attempt in range(1, max_attempts + 1):
        prompt = f"Take research notes on this text:\n\n{text}"
        if feedback:
            prompt += ("\n\nYour previous attempt failed these checks. "
                       f"Fix them and try again:\n{feedback}")
        response = client.messages.parse(
            model=model,
            max_tokens=max_tokens,
            temperature=0.2,
            messages=[{"role": "user", "content": prompt}],
            output_format=SourceNotes,
        )
        if response.stop_reason == "max_tokens":
            raise RuntimeError("Truncated: raise --max-tokens and retry.")
        notes = response.parsed_output
        problems = semantic_problems(notes, text)
        if not problems:
            print(f"[extract] attempt {attempt}/{max_attempts}: ok, "
                  f"{response.usage.input_tokens} tokens in, "
                  f"{response.usage.output_tokens} out", file=sys.stderr)
            return notes
        feedback = "\n".join(f"- {p}" for p in problems)
        print(f"[extract] attempt {attempt}/{max_attempts}: "
              f"{len(problems)} problem(s), retrying", file=sys.stderr)
    raise RuntimeError(
        f"Extraction failed semantic checks after {max_attempts} attempts:\n{feedback}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract validated source notes from text.")
    parser.add_argument("path", help="text file to extract from, or - for stdin")
    parser.add_argument("--model", default="claude-sonnet-4-6")
    parser.add_argument("--max-tokens", type=int, default=2000)
    parser.add_argument("--max-attempts", type=int, default=3)
    args = parser.parse_args()

    text = sys.stdin.read() if args.path == "-" else open(args.path).read()
    if not text.strip():
        sys.exit("No input text.")

    client = build_client()
    try:
        notes = extract(client, text, args.model, args.max_tokens,
                        args.max_attempts)
    except anthropic.AuthenticationError:
        sys.exit("Authentication failed. Check ANTHROPIC_API_KEY.")
    except anthropic.RateLimitError:
        sys.exit("Still rate limited after retries. Wait a minute and try again.")
    except anthropic.APIConnectionError:
        sys.exit("Could not reach the API. Check your network and try again.")
    except anthropic.APIStatusError as e:
        sys.exit(f"API error {e.status_code}. Try again shortly.")
    except RuntimeError as e:
        sys.exit(str(e))

    print(notes.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
