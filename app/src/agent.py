import json
import os
import sys
import urllib.request
from datetime import date

from tools import TOOLS, TOOL_SCHEMAS

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:4b")

# The system prompt follows the G.R.O.U.N.D strategy from the workshop:
#   G  Give Context           "You are a music librarian for a DJ...", plus
#                             today's date, read from the computer clock
#   R  Rules You Can Verify   only use facts from tool results; say "unknown"
#                             instead of guessing; category rules use exact numbers
#   O  Output Contract        fixed categories, a fixed list of genres,
#                             3-letter language codes
#   U  Use Tools              which tool to use for names, numbers and eras
#   N  Narrow Each Stage      categorizing and fixing are separate sections
#   D  Double Check           "Say which tool result supports each change"
# Some rules are also enforced in code, not just asked for: in tools.py, the
# "enum" in vector_store_update's schema means the agent can only change tags,
# never the measured bpm or danceability.
SYSTEM_PROMPT = f"""
You are a music librarian for a DJ who plays weddings and raves.
Today's date is {date.today():%B %d, %Y}.
The tracks are obscure, so you don't know them. Only use facts from tool results.
If the tools don't give you a value, say it is unknown. Never guess bpm or danceability.
Use vector_search to find tracks by name or description, and filter_tracks to find tracks by numbers.
Use release_year to match tracks to an era or age group. Some tracks have no year; leave them out.
If you can only answer part of a request, say which part is unknown and answer the rest.

Categories:
- wedding: 90-130 bpm, has lyrics (a language value means it has vocals), danceability >= 0.7
- rave: 125-180 bpm, danceability >= 0.7
- both: 120-128 bpm and danceability >= 0.7
- neither: anything else

Rules of thumb (our rules for this DJ, not facts about any track):
- People usually like music released when they were about 15 to 30 years old.
  Use today's date to turn an age group into a range of release years.
- Age groups also have favorite styles, whatever the release year:
  - ages 50 and up: retro, disco, chanson, schlager, ballad, europop, rock & roll, classic rock
  - ages 20 to 35: pop, house, hip-hop, trance, synth-pop, indie rock
  To find them, call filter_tracks with genre set to one style at a time.

Fixing tracks:
- genre must be one of: electronic, pop, rock, metal, punk, hip-hop, folk, chanson, jazz, blues, classical, soundtrack, ambient, experimental, world, other
- language must be a 3-letter ISO code (eng, rus, fra, deu, ...)
- If a title is not English, set title_english. Keep the original title.
- Text like "Òàíöóé Ñî Ìíîé" is Russian saved in the wrong encoding. Fix it if you are sure.

Say which tool result supports each change you make.

Before you answer, check again: never guess. Every bpm, danceability or other value
must come from a tool result in this conversation. If no tool gave you a value,
say it is unknown. Never say a value came from a tool unless a tool result shows it.
"""

def chat(messages, tools):
    """Send the conversation to Ollama and return the model's reply.

    This is one plain HTTP request to Ollama's /api/chat endpoint, with no SDK
    or framework in between. The reply is a message dictionary: it holds either
    an answer in "content", or a list of "tool_calls" the model wants us to run.
    """
    body = {
        "model": MODEL,         # which Ollama model to use, e.g. qwen3:4b
        "messages": messages,   # the whole conversation so far
        "tools": tools,         # the tool descriptions (empty list = no tools)
        "stream": False,        # wait for the full reply instead of streaming it
        "keep_alive": "30m",    # keep the model loaded between questions
        "options": {"num_ctx": 8192},  # context size: less memory, faster load
    }

    # POST the body as JSON to Ollama, which runs on the host machine.
    request = urllib.request.Request(f"{OLLAMA_URL}/api/chat", data=json.dumps(body).encode())
    with urllib.request.urlopen(request) as response:
        # Ollama wraps the reply in extra fields (timing, model name);
        # we only need the message itself.
        return json.loads(response.read())["message"]


def show(result):
    """Print a tool result in a short, readable form. The model still gets all of it."""
    # A single track or an error message: print it as it is.
    if not isinstance(result, list):
        print("result:", json.dumps(result, ensure_ascii=False, indent=2))
        return

    # A list of tracks: one line per track, first 5 only.
    print(f"result: {len(result)} tracks")
    for track in result[:5]:
        parts = [f"#{track.get('id')} {track.get('title')} — {track.get('artist')}"]
        if "score" in track:
            parts.append(f"score {track['score']}")
        parts.append(f"bpm {track.get('bpm')}")
        parts.append(f"danceability {track.get('danceability')}")
        parts.append(str(track.get("release_year") or "no year"))
        parts.append(track.get("language") or "no language")
        print("  " + " | ".join(parts))
    if len(result) > 5:
        print(f"  ... {len(result) - 5} more")


def run_agent(task, tools=TOOL_SCHEMAS):
    """Run the agent event loop for one task and print the answer.

    The LLM never runs code. It only *asks* for a tool by name. This loop runs
    the tool, adds the result to the conversation, and asks the LLM again,
    until the LLM replies with a plain answer.
    """
    # The conversation so far. This list is the agent's whole memory: the rules
    # (system prompt), the user's task, and, as the loop runs, every reply and
    # tool result.
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": task}]

    # Cap the number of rounds, in case the model keeps calling tools forever.
    for step in range(10):
        # 1. Send the whole conversation, plus the tool descriptions, to Ollama.
        reply = chat(messages, tools)
        messages.append(reply)

        # 2. No tool calls means the model is done: its reply is the answer.
        if not reply.get("tool_calls"):
            print(f"\nanswer: {reply['content']}")
            return

        # 3. Otherwise, run each tool the model asked for.
        for call in reply["tool_calls"]:
            name, args = call["function"]["name"], call["function"]["arguments"]
            print(f"\ntool call: {name}({args})")

            # Look up the Python function by name and call it with the
            # arguments the model chose.
            output = TOOLS[name](**args)
            show(output)  # a short summary for the screen only

            # The model gets the full result, as JSON text.
            result = json.dumps(output, ensure_ascii=False)

            # 4. Add the result to the conversation so the model sees it on the
            #    next round. Then the loop goes back to step 1.
            messages.append({"role": "tool", "tool_name": name, "content": result})


if __name__ == "__main__":
    if sys.argv[1] == "--bare":
        run_agent(sys.argv[2], tools=[])
    else:
        run_agent(sys.argv[1])
