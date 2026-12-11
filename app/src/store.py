"""The vector store: chunk, embed, store (slide 18).

1. Chunk: each track (one CSV row) becomes one sentence, describe().
2. Embed: the embedding model turns each sentence into a vector of 384 numbers.
3. Store: FAISS keeps the vectors under each track's id. The track data itself
   lives in a plain dictionary, self.tracks, under the same ids.

A search returns ids from FAISS, and we look the tracks up in the dictionary.

Run it from the command line: store build | search | similar | show | update | add | remove
"""
import csv
import json
import sys
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

DATA_DIR = Path(__file__).parent.parent
CSV_FILE = DATA_DIR / "data" / "tracks_slim.csv"
INDEX_FILE = DATA_DIR / "store" / "tracks.faiss"
TRACKS_FILE = DATA_DIR / "store" / "tracks.json"

# Multilingual, because many of the track titles are in Russian.
model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")


def embed(texts):
    # Turn each text into a vector of 384 numbers. Normalizing makes every vector
    # the same length, so comparing them with the inner product (IndexFlatIP)
    # gives cosine similarity: how close the texts are in meaning.
    return model.encode(texts, normalize_embeddings=True)


# The "chunk": one track becomes one sentence, and that sentence is what gets embedded.
# Fixing a field (like the title) changes the sentence, and so changes the vector.
def describe(track):
    text = f"{track.get('title')} — {track.get('artist')}"
    for field in ["title_english", "album", "genre", "style", "language", "category"]:
        if track.get(field):
            text += f". {field}: {track[field]}"
    return text


class TrackStore:
    def __init__(self, tracks, index):
        self.tracks = tracks
        self.index = index

    @classmethod
    def build(cls):
        with open(CSV_FILE, encoding="utf-8") as f:
            tracks = {i: row for i, row in enumerate(csv.DictReader(f))}
        for track in tracks.values():
            track["release_year"] = track["release_year"].removesuffix(".0")
        vectors = embed([describe(t) for t in tracks.values()])
        # IndexFlatIP compares the query with every vector. The vectors are
        # normalized, so this is cosine similarity. IndexIDMap lets us choose
        # the ids, so we can update or remove one specific track later.
        index = faiss.IndexIDMap(faiss.IndexFlatIP(vectors.shape[1]))
        index.add_with_ids(vectors, np.array(list(tracks)))
        return cls(tracks, index)

    def add(self, track):
        track_id = max(self.tracks, default=-1) + 1
        self.tracks[track_id] = track
        self.index.add_with_ids(embed([describe(track)]), np.array([track_id]))
        return track_id

    # FAISS can't change a vector in place, so an update is a remove plus an add
    # under the same id.
    def update(self, track_id, field, value):
        self.tracks[track_id][field] = value
        self.index.remove_ids(np.array([track_id]))
        self.index.add_with_ids(embed([describe(self.tracks[track_id])]), np.array([track_id]))

    def remove(self, track_id):
        self.index.remove_ids(np.array([track_id]))
        return self.tracks.pop(track_id)

    # The query is embedded the same way as the tracks. FAISS returns the ids
    # and scores of the closest vectors, and we attach the track data.
    def search(self, text, k=5):
        scores, ids = self.index.search(embed([text]), k)
        return [{"id": int(i), "score": round(float(s), 3), **self.tracks[int(i)]}
                for i, s in zip(ids[0], scores[0]) if i != -1]

    def similar(self, track_id, k=5):
        results = self.search(describe(self.tracks[track_id]), k + 1)
        return [r for r in results if r["id"] != track_id][:k]

    # Out of the box, FAISS lives in memory and is gone when the program exits.
    # save() and load() write it to disk and read it back.
    def save(self):
        INDEX_FILE.parent.mkdir(exist_ok=True)
        faiss.write_index(self.index, str(INDEX_FILE))
        TRACKS_FILE.write_text(json.dumps(self.tracks, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls):
        tracks = {int(i): t for i, t in json.loads(TRACKS_FILE.read_text(encoding="utf-8")).items()}
        return cls(tracks, faiss.read_index(str(INDEX_FILE)))


if __name__ == "__main__":
    command, *args = sys.argv[1:]
    store = TrackStore.build() if command == "build" else TrackStore.load()

    if command == "search":
        results = store.search(args[0])
    elif command == "similar":
        results = store.similar(int(args[0]))
    elif command == "show":
        results = [store.tracks[int(args[0])]]
    elif command == "update":
        store.update(int(args[0]), args[1], args[2])
        results = [store.tracks[int(args[0])]]
    elif command == "add":
        results = [{"id": store.add({"title": args[0], "artist": args[1]})}]
    elif command == "remove":
        results = [store.remove(int(args[0]))]
    else:
        results = []

    for r in results:
        print(json.dumps(r, ensure_ascii=False))
    print(f"{store.index.ntotal} tracks in the index")
    # Only commands that change the store save it, so changes survive to the next command.
    if command in ("build", "add", "update", "remove"):
        store.save()
