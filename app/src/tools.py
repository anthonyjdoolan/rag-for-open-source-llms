"""The agent's tools.

A tool has two parts:
  - a plain Python function that does the work (vector_search, similarity_search,
    filter_tracks, vector_store_update)
  - a description in TOOL_SCHEMAS that tells the model the tool's name, what
    it's for, and its arguments

The model never runs these functions. It asks for a tool by name, and
run_agent in agent.py looks the function up in TOOLS and calls it.

The store is loaded once, when this file is imported. Run `store build` first.
"""
from store import TrackStore

store = TrackStore.load()


def vector_search(query, k=5):
    if not query.strip():
        return {"error": "query is empty. Search for a title, artist, genre or description."}
    return store.search(query, max(k, 5))


def similarity_search(track_id, k=5):
    return store.similar(track_id, k)


def filter_tracks(min_bpm=0, max_bpm=999, min_danceability=0, min_year=0, max_year=9999,
                  language="", genre="", k=10):
    results = []
    for track_id, track in store.tracks.items():
        try:
            bpm, danceability = float(track["bpm"]), float(track["danceability"])
            year = int(track["release_year"] or 0)
        except ValueError:
            continue
        if not (min_bpm <= bpm <= max_bpm and danceability >= min_danceability):
            continue
        if (min_year or max_year < 9999) and not (min_year <= year <= max_year):
            continue
        if language and track["language"] != language:
            continue
        if genre.lower() not in f"{track['genre']} {track['style']}".lower():
            continue
        results.append({"id": track_id, "title": track["title"], "artist": track["artist"],
                        "release_year": track["release_year"], "genre": track["genre"],
                        "style": track["style"], "bpm": bpm, "danceability": danceability,
                        "language": track["language"]})
    return results[:k]


def vector_store_update(track_id, field, value):
    store.update(track_id, field, value)
    store.save()
    return store.tracks[track_id]


# How our code finds a function from the name the model asks for:
# run_agent calls TOOLS[name](**args).
TOOLS = {"vector_search": vector_search,
         "similarity_search": similarity_search,
         "filter_tracks": filter_tracks,
         "vector_store_update": vector_store_update}

# What the model sees: the only way it knows the tools exist. Each entry has
# a name, a description, and the arguments in JSON Schema. The model picks a
# tool by reading its description, so write it like an instruction.
TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "vector_search",
        "description": "Find tracks by title, artist or description. Returns the closest matches with their "
                       "fields and ids, best first. Check the title and artist: the best match may not be the track you want.",
        "parameters": {"type": "object", "required": ["query"], "properties": {
            "query": {"type": "string"},
            "k": {"type": "integer"}}}}},
    {"type": "function", "function": {
        "name": "similarity_search",
        "description": "Find tracks similar to the track with this id.",
        "parameters": {"type": "object", "required": ["track_id"], "properties": {
            "track_id": {"type": "integer"},
            "k": {"type": "integer"}}}}},
    {"type": "function", "function": {
        "name": "filter_tracks",
        "description": "Scan the whole track list and return tracks within a bpm range, above a "
                       "danceability, and optionally within a release year range, in one language "
                       "(e.g. eng), or matching a genre or style (e.g. disco).",
        "parameters": {"type": "object", "properties": {
            "min_bpm": {"type": "number"},
            "max_bpm": {"type": "number"},
            "min_danceability": {"type": "number"},
            "min_year": {"type": "integer"},
            "max_year": {"type": "integer"},
            "language": {"type": "string"},
            "genre": {"type": "string"},
            "k": {"type": "integer"}}}}},
    {"type": "function", "function": {
        "name": "vector_store_update",
        "description": "Set one field of one track and save it to the vector store.",
        "parameters": {"type": "object", "required": ["track_id", "field", "value"], "properties": {
            "track_id": {"type": "integer"},
            "field": {"type": "string", "enum": ["title", "title_english", "artist", "genre",
                                                 "style", "language", "category"]},
            "value": {"type": "string"}}}}},
]
