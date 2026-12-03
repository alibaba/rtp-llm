import json
from collections import Counter


def read_frontend_request_events(playback_directory):
    journal = playback_directory / "requests.jsonl"
    events = [json.loads(line) for line in journal.read_text().splitlines()]
    issued = Counter(
        int(event["request_id"]) for event in events if event.get("kind") == "ISSUED"
    )
    terminals = [event for event in events if event.get("kind") == "TERMINAL"]
    return issued, terminals
