"""Small PID controller. No ROS."""


class PID:
    def __init__(self, kp, ki=0.0, kd=0.0, output_limit=None):
        """
        @param kp, ki, kd gains
        @param output_limit output is clamped to [-output_limit, output_limit];
               None for no limit
        """
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.output_limit = output_limit
        self.reset()

    def reset(self):
        self.integral = 0.0
        self.prev_error = None

    def update(self, error, dt):
        """
        @param error current error
        @param dt seconds since the last update
        @return control output
        """
        derivative = 0.0
        if dt > 0:
            self.integral += error * dt
            if self.prev_error is not None:
                derivative = (error - self.prev_error) / dt
        self.prev_error = error

        output = self.kp * error + self.ki * self.integral + self.kd * derivative

        if self.output_limit is not None:
            output = max(-self.output_limit, min(self.output_limit, output))
        return output
