"""Off-road steering target from detected lines. No ROS.

Smooths the left/right line positions with an EMA and turns them into a
target column, depending on the mode:
    CENTER      midpoint of the two lines (one line: offset by half a lane)
    LEFT_LINE   anchor to the left line + half a lane (for left branches)
    RIGHT_LINE  anchor to the right line - half a lane (for right branches)
"""

CENTER = 'CENTER'
LEFT_LINE = 'LEFT_LINE'
RIGHT_LINE = 'RIGHT_LINE'


class GrassFollower:
    def __init__(self, half_lane_px, alpha=0.5, mode=CENTER, reset_frames=5):
        """
        @param half_lane_px offset from a single line to the lane centre
        @param alpha EMA weight of the newest measurement (1 = no smoothing)
        @param mode CENTER, LEFT_LINE or RIGHT_LINE
        @param reset_frames forget a line's smoothed position after this many
               frames without seeing it, so a stale value isn't reused
        """
        self.half_lane_px = half_lane_px
        self.alpha = alpha
        self.mode = mode
        self.reset_frames = reset_frames
        self.left = self.right = None        # smoothed positions
        self.left_missing = self.right_missing = 0
        self.last_side = None                # 'left' / 'right': where a line was last seen

    def _smooth(self, old, new):
        return new if old is None else self.alpha * new + (1 - self.alpha) * old

    def update(self, left, right):
        """
        @param left, right this frame's detected line columns (None = not seen)
        @return (target, width): target column to steer to (None if no line),
                and the measured lane width when both lines are seen (else None)
        """
        if left is not None:
            self.left = self._smooth(self.left, left)
            self.left_missing = 0
        else:
            self.left_missing += 1
            if self.left_missing > self.reset_frames:
                self.left = None
        if right is not None:
            self.right = self._smooth(self.right, right)
            self.right_missing = 0
        else:
            self.right_missing += 1
            if self.right_missing > self.reset_frames:
                self.right = None

        # only steer on lines seen this frame (their smoothed positions)
        L = self.left if left is not None else None
        R = self.right if right is not None else None
        width = R - L if (L is not None and R is not None) else None

        if L is not None and R is None:
            self.last_side = 'left'
        elif R is not None and L is None:
            self.last_side = 'right'

        target = None
        if self.mode == LEFT_LINE:
            target = L + self.half_lane_px if L is not None else (
                R - self.half_lane_px if R is not None else None)
        elif self.mode == RIGHT_LINE:
            target = R - self.half_lane_px if R is not None else (
                L + self.half_lane_px if L is not None else None)
        else:  # CENTER
            if width is not None:
                target = (L + R) / 2
            elif L is not None:
                target = L + self.half_lane_px
            elif R is not None:
                target = R - self.half_lane_px
        return target, width
