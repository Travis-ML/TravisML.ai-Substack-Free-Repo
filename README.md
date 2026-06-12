# TravisML.ai Subscriber Materials

Welcome! This is the private companion repo for paid subscribers of [TravisML.ai](https://substack.com/@travisml). It contains the complete, runnable materials behind every lesson: notebooks, scripts, and configs that the free write-ups walk through.

If you're reading this, you're a paid subscriber. Thank you for supporting the project.

## What this is

A project-based curriculum for technical people who understand how AI works but haven't built with it yet. Each series is a mini-course of 4-6 weekly lessons that builds one real, working project end to end. Several series evolve the same system (a research/analysis assistant), so you watch it grow from a single API call into a production-grade agentic platform.

Lesson write-ups are published free on the Substack. This repo holds everything else: the full notebooks, working code, and configurations for each lesson.

## Repo structure

```
series-1/
  lesson-1.1/
    lesson-1.1.ipynb   # the complete lesson notebook
    ask.py             # finished working code from the lesson
    writeup.md         # the lesson write-up
  lesson-1.2/
  lesson-1.3/
  ...
```

Each lesson folder is self-contained: a notebook you can run top to bottom, the finished scripts, and the write-up. Every lesson ends with a working checkpoint plus extension challenges.

## The curriculum arc

1. **Series 1: From API Call to Real System.** A CLI research assistant: API mechanics, structured outputs, tool use, context management, and a first eval harness.
2. **Series 2: Agentic Loops from Scratch.** Turn the assistant into an autonomous agent with no framework: the think-act-observe loop, tool registries, memory, sandboxed code execution, planning, and guardrails.
3. **Series 3: Retrieval and Context Engineering.** Make the agent expert in a private corpus: chunking, hybrid search, reranking, agentic retrieval, and honest retrieval evals.
4. **Series 4: Multi-Agent Orchestration.** A lead agent delegating to parallel specialist workers: handoffs, shared state, the critic pattern, and failure modes.
5. **Series 5: MCP and the Tool Ecosystem.** Build and consume MCP servers so your tools work everywhere, with real attention to security and trust boundaries.
6. **Series 6: Production.** Tracing, eval-driven development, cost engineering, guardrails, and operating the system for real.
7. **Capstone.** Design and build your own end-to-end agentic workflow for a problem from your actual job, with a template, rubric, and worked examples.

## What to expect

New lessons land weekly, one folder per lesson, following the arc above. Materials are maintained: when APIs or SDKs change, existing lessons get updated rather than left to rot. Watch the repo to get notified when new lessons are pushed.

## Getting help

Questions about a lesson are best asked in the comments of the corresponding Substack post, so answers benefit everyone. Spot a bug in the code? Open an issue here.
