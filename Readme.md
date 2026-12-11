# Music Track Agent

Companion code for the UCLA OARC workshop **Learn Prompt Engineering and
Retrieval Augmented Generation Using Open-Source LLMs**.

New music tracks arrive with messy tags. An LLM agent finds the tracks that fit
a **wedding**, a **rave**, or **both**, and fixes bad tags along the way. Every
fact comes from a **vector store** that the agent searches with **tools**, not
from the model's memory.

- `app/src/store.py`: the vector store (FAISS)
- `app/src/tools.py`: the four tools the agent can call
- `app/src/agent.py`: the agent (the prompt and the event loop)
- `app/data/tracks_slim.csv`: 1000 tracks with bpm, danceability, length,
  language, release year, genre and style already filled in

## Setup

You need [Docker](https://www.docker.com/products/docker-desktop/) and
[Ollama](https://ollama.com/download). Ollama runs on your machine, not in the
container; the container reaches it at `host.docker.internal:11434`.

```bash
git clone https://github.com/ucla-oarc-web/rag-for-open-source-llms.git
cd rag-for-open-source-llms

ollama serve        # not needed on Windows or with the macOS app
ollama pull qwen3:4b
```

To use a larger model, pull it, then run `export OLLAMA_MODEL=qwen3:14b`
before `music_build`.

Add these functions to your shell (bash/zsh; on Windows use WSL or Git Bash):

```bash
music_build() {
  docker compose up -d --build
}

store() {
  DOCKER_CLI_HINTS=false docker exec -it music_agent python store.py "$@"
}

agent() {
  DOCKER_CLI_HINTS=false docker exec -it music_agent python agent.py "$@"
}
```

Build the container and the vector store, from the repository root:

```bash
music_build
store build
```

The first build downloads the embedding model into `app/.hf-cache`; after that,
everything runs offline. `app/` is mounted into the container, so code and
prompt changes take effect on the next command.

---

## Part 1: The vector store (`store.py`)

Each track becomes one sentence (title, artist, tags), is embedded with
`paraphrase-multilingual-MiniLM-L12-v2`, and is added to a FAISS
`IndexIDMap(IndexFlatIP)` under its id. The track data itself lives in
`tracks.json` under the same ids.

### Search, add and update

```bash
store search "warm night"
store add "Neon Vows" "Test Artist"
store search "retro 80s synthwave"
```

The new track gets the next free id, 1000. It doesn't show up in that search
yet, because nothing in its data describes its sound. FAISS can't change a vector in
place, so an update is a remove plus an add with the same id:

```bash
store update 1000 style "retro 80s synthwave"
store search "retro 80s synthwave"
store remove 1000
```

After the update, Neon Vows comes back near the top. Better data gives better
retrieval.

### Persistence

`save()` writes `app/store/tracks.faiss` and `app/store/tracks.json`, and
`load()` reads them back. To start over, run `store build`.

---

## Part 2: The agent (`tools.py` and `agent.py`)

`run_agent` sends the conversation and the tool list to Ollama. If the model
asks for a tool, the loop runs it, adds the result, and asks again; otherwise
the reply is the answer. It stops after 10 steps.

The tools live in `tools.py`, each a plain Python function plus a description
(`TOOL_SCHEMAS`) that tells the model its name and arguments.

| Tool | Does |
|---|---|
| `vector_search` | Finds tracks by title, artist or description |
| `similarity_search` | Finds tracks similar to a given track |
| `filter_tracks` | Filters the whole list by bpm, danceability, release year, language, genre or style |
| `vector_store_update` | Changes one field of a track and saves the store |

`SYSTEM_PROMPT` follows the workshop's G.R.O.U.N.D strategy. Edit the numbers
under `Categories:` to change the rules.

### Without tools vs. with tools

```bash
agent --bare "What is the BPM of Warm Night by Sraunus?"
agent "What is the BPM of Warm Night by Sraunus?"
```

With `--bare`, the model can't look anything up, so it either guesses or says
it doesn't know. With tools, it reports `107.7`.

### Categorizing tracks

```bash
agent "Which of these should I play at the wedding and which at the rave: Warm Night by Sraunus, Gimme Back My Love by Bad Boys Blue, R-Strikes by Wols, Somewhere by Endless Melancholy?"

agent "Can you take a look at the entire song list and come up with a list of songs for a wedding for a demographic of people aged 55-75 and another separate list for people aged 25-30."
```

Check the answers against the numbers the tools returned. The second question
varies between runs; "unknown" is a valid answer.

### Fixing tags

```bash
agent "Fix the tags of track 106 and categorize it"
```

---

## Try it yourself

- Change the wedding bpm range in `SYSTEM_PROMPT` and ask again.
- Remove *"Never guess bpm or danceability"* and rerun the `--bare` question.
- Ask something the data can't answer, such as *"Which tracks mention love in the lyrics?"*
- Try a larger model with `OLLAMA_MODEL`.

## Known limits

- **No lyrics data.** The prompt treats a language value as a sign of vocals.
- **Half- and double-time bpm.** librosa sometimes reports 70 instead of 140.
- **Small models** sometimes call tools badly. Check the printed tool calls first.

## Troubleshooting

- **`Connection refused`:** Ollama isn't running. Start it with `ollama serve`.
- **`model not found`:** pull the model, or set `OLLAMA_MODEL` and run `music_build` again.
- **Text like `<function=vector_search>` in the answer:** update Ollama, or use a model with reliable tool calling, such as `qwen3:4b`.
- **`No such container: music_agent`:** run `music_build` from the repository root.
- **`FileNotFoundError` for `tracks.json`:** run `store build`.
- **`KeyError` for a field such as `release_year`:** the store was built from an older CSV. Run `store build` again.
- **Logs:** `docker logs music_agent`

Questions: webteam@oarc.ucla.edu
