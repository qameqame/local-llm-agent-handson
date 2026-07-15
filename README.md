*日本語版はこちら: [README.ja.md](README.ja.md)*

# Build an AI Agent with a Local LLM — Hands-on (1–2 hours, for Python developers)

Run an AI agent entirely on your own machine, with no cloud API calls. We use [Ollama](https://ollama.com) and an open-weight model (Qwen2.5).

> This hands-on works the same way whether Ollama runs in Docker (`docker run ... ollama/ollama`) or as a native install. It assumes you already have Ollama running in Docker with `qwen2.5:14b-instruct-q4_K_M` pulled.

## Goals

- Understand "agent = LLM + a tool-calling loop" by implementing it yourself, with no framework
- Use Ollama's tool calling API to build everything from a single tool call to a multi-turn agent loop
- End up with a working "file investigation agent" that can answer questions about local text files
- Experience the real limitations of local LLM agents (small-model reliability, context length, etc.)

## Prerequisites

- Python 3.10+
- Comfortable with the terminal
- Ollama (native or Docker) running, with a tool-calling-capable model such as `qwen2.5:14b-instruct-q4_K_M` already pulled (a 14B-class model benefits from some spare memory; a GPU helps but isn't required)

## Overview (rough timing)

| Step | Content | Time |
|---|---|---|
| 0 | Setup (verify Ollama, confirm the model, connectivity check) | 15 min |
| 1 | A single tool call (weather tool) | 15 min |
| 2 | Multi-turn agent loop (calculator tools) | 20 min |
| 3 | Hands-on: build your own local file investigation agent | 30 min |
| 4 | (Bonus) Multiple tools, error handling, stop conditions | 15 min |
| 5 | Wrap-up and next steps (LangGraph/CrewAI) | 10 min |

---

## Step 0: Setup (15 min)

### 0-1. Confirm Ollama is running

If you're using Dockerized Ollama, check that the container is up.

```bash
docker ps --filter "name=ollama"
```

You're good if `STATUS` shows `Up ...`. For a native install, launch the Ollama app (macOS/Windows) or run `ollama serve` (Linux).

### 0-2. Confirm the model

We need a tool-calling-capable model. This hands-on uses **`qwen2.5:14b-instruct-q4_K_M`**, which you should already have pulled.

```bash
docker exec -it <container-name> ollama list
```

You should see `qwen2.5:14b-instruct-q4_K_M` in the list. If not, pull it:

```bash
docker exec -it <container-name> ollama pull qwen2.5:14b-instruct-q4_K_M
```

> Note: `qwen2.5` does not support the "thinking" mode that Qwen3 models have, so the code in this hands-on does not use `think=True`. If you switch to a Qwen3-family model (`ollama pull qwen3`), you can add `think=True` to the `chat()` calls to also see the model's reasoning trace.

### 0-3. Python environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 0-4. Connectivity check

```bash
python step0_setup_check.py
```

You should see "Connected to the Ollama server" and a model response printed.

> **Common snag**: A `Connection refused` error means Ollama isn't running. You can also check with `curl http://localhost:11434`.

---

## Step 1: A single tool call (15 min)

Open `step1_single_tool.py`.

Here's what's happening:

1. Define a regular Python function (`get_temperature`) — its type hints and docstring double as the tool schema
2. Pass it to `chat()` as `tools=[get_temperature]`
3. When the model decides to call the tool, `response.message.tool_calls` comes back with the function name and arguments
4. You execute that function yourself and append the result to the conversation as a `role: "tool"` message
5. Call `chat()` again, and the model produces a final answer that incorporates the tool result

This is the smallest possible unit of an AI agent: "the LLM picks a tool" → "your code runs it" → "the result goes back to the LLM." You're writing by hand what frameworks normally do for you.

**Run**: `python step1_single_tool.py`

**Exercise**: Add a `get_conditions` tool (weather conditions) next to `get_temperature`, pass `tools=[get_temperature, get_conditions]`, and ask "What's the temperature and weather in New York?" so the model has to use both.

---

## Step 2: Multi-turn agent loop (20 min)

Open `step2_agent_loop.py`.

Step 1 assumed a single tool call. Real tasks often need several steps of calculation or investigation, so we wrap the exchange in a `while True` loop that keeps going until the model stops calling tools.

```python
while True:
    response = chat(model=MODEL, messages=messages, tools=[add, multiply])
    messages.append(response.message)
    if response.message.tool_calls:
        for tc in response.message.tool_calls:
            result = available_functions[tc.function.name](**tc.function.arguments)
            messages.append({"role": "tool", "tool_name": tc.function.name, "content": str(result)})
    else:
        break  # no more tool calls = final answer
```

Each turn prints `response.message.content`, so you can watch the model break the problem down — "first add these, then multiply the result" — as it calls tools (if you switch to a Qwen3-family model, adding `think=True` also exposes a more detailed reasoning trace via `response.message.thinking`).

**Run**: `python step2_agent_loop.py` (task: compute `(11434 + 12341) * 412` via tool calls)

**Something to notice**: why bother delegating arithmetic to a tool instead of letting the LLM compute it directly? Because LLMs are error-prone on large multiplications — offloading exact computation to an external tool is a basic principle of agent design.

> **Real example: what happens without argument validation**
> When running this script against `qwen2.5:14b-instruct-q4_K_M`, the model sometimes calls `add` and `multiply` in the same turn (in parallel), filling `multiply`'s argument with a placeholder string like `"__SUM_OF_PREVIOUS_STEP__"` before it actually knows the result of `add`. Without validation, Python happily executes `"string" * 412` as "repeat this string 412 times," producing no error at all — just a broken, easy-to-miss result.
> `add`/`multiply` now validate their arguments via `_validate_numbers()`. If a non-numeric value comes in, they raise a clear error that gets sent back to the model instead of crashing the script. The model sees the error and retries with the correct number on the next turn. This is an important agent-design principle: never trust tool-call arguments — always validate before executing.

---

## Step 3: Hands-on — a local file investigation agent (30 min)

This is the main exercise. Fill in the TODOs in `step3_file_agent_starter.py` to implement three tools:

- `list_files(directory: str) -> str`: list the files in a directory
- `read_file(path: str) -> str`: return a file's contents (truncated if too long)
- `search_files(directory: str, keyword: str) -> str`: search files in a directory for lines containing a keyword

Wire these into the agent loop, and the model can handle multi-step questions like "Is there a note in the `sample_docs/` folder about how to set up an API key? If so, summarize it" by working through "list files → search for a likely candidate → read it → summarize" on its own.

A completed version is in `step3_file_agent_solution.py` if you get stuck.

**Run**: `python step3_file_agent_solution.py` (three sample notes are provided in `sample_docs/`)

**Exercise**: Add your own files to `sample_docs/` and try different questions.

> **Real example: path hallucination**: If the question is vague, the model can invent a path that doesn't exist (e.g., `/filepath/sample_docs`). As long as your tool checks whether the directory actually exists, the agent won't crash or fabricate an answer — it will honestly say "that path doesn't seem right" and ask for clarification. Being explicit in the question (e.g., "`sample_docs`, a relative path directly under the current directory") makes this more reliable.

---

## Step 4 (bonus): Add safety nets (15 min)

`step3_file_agent_solution.py` includes the following safeguards — essential thinking for any real-world use:

- **Cap the number of turns**: `MAX_TURNS` stops the loop from running (or calling tools) forever
- **Handle unknown tool names**: if the model calls a tool name that doesn't exist, return an "unknown tool" result instead of crashing
- **Truncate output**: `read_file` caps its output at a few thousand characters, since returning an entire file can blow out the context window
- **Confirm before destructive tools**: if you ever add a tool like `write_file` that mutates state, put a human-in-the-loop confirmation step before it actually executes
- **Validate arguments**: as demonstrated in `step2_agent_loop.py`'s `add`/`multiply`, never trust the type of arguments the model provides. A string (e.g., a placeholder) can show up where a number is expected, and computing on it without validation produces broken results that are easy to miss

**Discussion**: models in the ~8–14B range sometimes misjudge which tool to call, or call the same tool repeatedly for no reason. Discuss with your group how to mitigate this — being more explicit in the prompt, reducing the number of available tools, or switching to a larger model.

---

## Wrap-up and next steps (10 min)

What you built today — "an LLM plus a for-loop of tool calls" — is the minimal core that every agent framework has underneath it. Understanding this makes it much clearer what a framework is actually doing for you.

Recommended directions from here:

- **LangGraph**: for building a more production-shaped agent with state transitions, retries, and checkpointing
- **CrewAI**: for trying multi-agent collaboration (agents with defined "roles") with relatively little code
- **Scaling up the model**: for more complex reasoning, larger models plan noticeably better — Qwen3 30B-A3B (MoE) or Llama 3.3 70B, for example
- **Hybrid setups**: routing lightweight tasks to a local model and reserving cloud frontier models for the decisions that matter is a common production pattern

## References

- [Ollama Tool calling docs](https://docs.ollama.com/capabilities/tool-calling)
- [Ollama blog: Tool support](https://ollama.com/blog/tool-support)
