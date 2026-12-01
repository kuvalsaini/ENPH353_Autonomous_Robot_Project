"""Decides which clue readings to submit. No ROS.

Each board is seen over many frames, so readings are collected while it's in
view and the most confident one is submitted once the board is gone (or a
different board shows up). A later sighting of the same board is resubmitted
only if it's more confident; the score tracker overwrites the old answer.
"""

from time_trials_pkg.clue_reader import CATEGORIES, find_boards, rectify_banner

READ_PERIOD = 0.5     # s between CNN reads (the CNNs are the slow part)
GONE_TIME = 1.0       # s without seeing the board before its best reading is submitted
MIN_CONFIDENCE = 0.5  # readings below this (category or weakest character) are ignored
MIN_BOARD_AREA = 1500  # px, smallest board outline find_boards will accept


class ClueTracker:
    def __init__(self, reader, share_with=None, allowed=None):
        """
        @param reader object with read(banner) -> (category, text, cat_conf, char_conf)
        @param share_with another ClueTracker (e.g. for a second camera) to share
               readings with, so a board seen by both cameras is only submitted
               when one of them has a more confident reading
        @param allowed set of clue locations (1-8) this tracker's camera may read;
               readings of any other board are ignored. None = all boards.
        """
        self.reader = reader
        self.allowed = allowed
        self.last_read = None
        self.current = None    # category of the board in view
        self.last_seen = None  # time it was last read confidently
        if share_with is None:
            self.best = {}         # category -> (confidence, text) best reading so far
            self.submitted = {}    # category -> confidence of what was submitted
        else:
            self.best = share_with.best
            self.submitted = share_with.submitted

    def update(self, frame, now):
        """
        @param frame BGR openCV image
        @param now time in seconds
        @return list of (location, text) to send to the score tracker
        """
        if self.last_read is not None and now - self.last_read < READ_PERIOD:
            return []
        self.last_read = now
        to_submit = []

        boards = find_boards(frame, MIN_BOARD_AREA)
        if boards:
            category, text, cat_conf, char_conf = self.reader.read(
                rectify_banner(frame, boards[0]))
            confidence = min(cat_conf, char_conf)
            location = CATEGORIES.index(category) + 1
            if self.allowed is not None and location not in self.allowed:
                confidence = 0.0  # another camera is assigned to this board
            if confidence >= MIN_CONFIDENCE:
                if self.current is not None and category != self.current:
                    to_submit += self._submit(self.current)  # moved on to a new board
                self.current = category
                self.last_seen = now
                if confidence > self.best.get(category, (0.0, ''))[0]:
                    self.best[category] = (confidence, text)

        if self.current is not None and now - self.last_seen > GONE_TIME:
            to_submit += self._submit(self.current)
            self.current = None
        return to_submit

    def flush(self):
        """Submit the board in view now instead of waiting for it to disappear,
        e.g. when this tracker's camera is about to be turned off.
        @return list of (location, text) to send to the score tracker"""
        if self.current is None:
            return []
        to_submit = self._submit(self.current)
        self.current = None
        return to_submit

    def _submit(self, category):
        confidence, text = self.best[category]
        if confidence <= self.submitted.get(category, 0.0):
            return []  # already submitted something at least this good
        self.submitted[category] = confidence
        return [(CATEGORIES.index(category) + 1, text)]
