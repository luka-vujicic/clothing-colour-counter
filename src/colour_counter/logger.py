"""Majority-vote colour per tracked person and an append-only CSV log of counted people."""

import csv
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

FIELDS = ["trial_id", "timestamp", "track_id", "shirt_color"]


class ColourVoteLogger:
    """
    A person (track id) is counted once their torso colour has been read `required_votes` times;
    the most common reading wins and one CSV row is written. Each program run is a new trial,
    numbered after the last trial already in the file.

    Only the colour, a timestamp and the tracker's numeric id are stored - no images.
    """

    def __init__(self, log_path, required_votes=10, clock=datetime.now):
        self.log_path = Path(log_path)
        self.required_votes = required_votes
        self.clock = clock
        self.votes = defaultdict(list)
        self.confirmed = {}
        self.trial_id = self._next_trial_id()

    def _next_trial_id(self):
        if not self.log_path.exists():
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(FIELDS)
            return 1
        with self.log_path.open(newline="", encoding="utf-8") as f:
            trials = [int(r["trial_id"]) for r in csv.DictReader(f) if r.get("trial_id", "").isdigit()]
        return max(trials, default=0) + 1

    def update(self, track_id, colour):
        """Adds one reading. Returns (status_text, is_confirmed)."""
        if track_id in self.confirmed:
            return self.confirmed[track_id], True
        if colour in ("unknown", "other"):
            return "analysing...", False
        self.votes[track_id].append(colour)
        n = len(self.votes[track_id])
        if n < self.required_votes:
            return f"voting {n}/{self.required_votes}", False
        winner = Counter(self.votes.pop(track_id)).most_common(1)[0][0]
        self.confirmed[track_id] = winner
        self._append(track_id, winner)
        return winner, True

    def _append(self, track_id, colour):
        row = [self.trial_id, self.clock().strftime("%Y-%m-%d %H:%M:%S"), int(track_id), colour]
        with self.log_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)

    def counts(self):
        return Counter(self.confirmed.values())
