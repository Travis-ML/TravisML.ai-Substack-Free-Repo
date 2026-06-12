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
