"""Off-road steering target from detected lines. No ROS.

Smooths the left/right line positions with an EMA and turns them into a
target column, depending on the mode:
    CENTER      midpoint of the two lines (one line: offset by half a lane)
    LEFT_LINE   anchor to the left line + half a lane (for left branches)
    RIGHT_LINE  anchor to the right line - half a lane (for right branches)
    LEFT_ONLY   only the left line + half a lane; the right line is ignored (no line -> no target)

Turns (CENTER mode): when the lane turns, the line on the inside of the turn
leaves the image through the side (right line out the right edge on a right
turn), while the outside line bends across in front of the robot. Steering on
that outside line + half a lane would go straight. So when a line disappears
within EDGE_MARGIN px of its edge, keep steering off where it left (last
position -/+ half a lane) until it comes back, or for EXIT_HOLD_FRAMES frames.
"""

CENTER = 'CENTER'
LEFT_LINE = 'LEFT_LINE'
RIGHT_LINE = 'RIGHT_LINE'
LEFT_ONLY = 'LEFT_ONLY'


EDGE_MARGIN = 100       # px: a line lost this close to its image edge "left through the side"
EXIT_HOLD_FRAMES = 30   # frames to keep steering off it (~2 s at 15 fps) if it doesn't come back


class GrassFollower:
    def __init__(self, half_lane_px, alpha=0.5, mode=CENTER, reset_frames=5, image_width=640,
                 edge_margin=EDGE_MARGIN, exit_hold_frames=EXIT_HOLD_FRAMES):
        """
        @param half_lane_px offset from a single line to the lane centre
        @param alpha EMA weight of the newest measurement (1 = no smoothing)
        @param mode CENTER, LEFT_LINE or RIGHT_LINE
        @param reset_frames forget a line's smoothed position after this many
               frames without seeing it, so a stale value isn't reused
        @param image_width, edge_margin, exit_hold_frames see the module docstring (turns)
        """
        self.half_lane_px = half_lane_px
        self.alpha = alpha
        self.mode = mode
        self.reset_frames = reset_frames
        self.left = self.right = None        # smoothed positions
        self.left_missing = self.right_missing = 0
        self.last_side = None                # 'left' / 'right': where a line was last seen
        self.image_width = image_width
        self.edge_margin = edge_margin
        self.exit_hold_frames = exit_hold_frames
        self.left_raw = self.right_raw = None  # last detected positions (unsmoothed)
        self.left_exit = self.right_exit = 0   # frames left to steer off a line that left the image
        self.turning = None                    # 'left' / 'right' while steering off an exited line

    def _smooth(self, old, new):
        return new if old is None else self.alpha * new + (1 - self.alpha) * old

    def update(self, left, right):
        """
        @param left, right this frame's detected line columns (None = not seen)
        @return (target, width): target column to steer to (None if no line),
                and the measured lane width when both lines are seen (else None)
        """
        # a line that was seen last frame and is gone now, near its edge, left through the side
        if left is None and self.left_missing == 0 and self.left_raw is not None \
                and self.left_raw <= self.edge_margin:
            self.left_exit = self.exit_hold_frames
        if right is None and self.right_missing == 0 and self.right_raw is not None \
                and self.right_raw >= self.image_width - self.edge_margin:
            self.right_exit = self.exit_hold_frames
        if left is not None:
            self.left_raw, self.left_exit = left, 0
        if right is not None:
            self.right_raw, self.right_exit = right, 0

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
        self.turning = None
        if self.mode == CENTER and (self.left_exit > 0 or self.right_exit > 0):
            # turn: steer off where the inside line left the image (the most recent one)
            if self.right_exit >= self.left_exit:
                target = self.right_raw - self.half_lane_px
                self.turning = 'right'
                self.last_side = 'right'
            else:
                target = self.left_raw + self.half_lane_px
                self.turning = 'left'
                self.last_side = 'left'
            self.left_exit = max(0, self.left_exit - 1)
            self.right_exit = max(0, self.right_exit - 1)
            return target, width
        if self.mode == LEFT_ONLY:
            target = L + self.half_lane_px if L is not None else None
        elif self.mode == LEFT_LINE:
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
