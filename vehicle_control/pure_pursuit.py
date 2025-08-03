import numpy as np
from .get_target_point import get_target_point

param_kp = 2
param_ki = 0
param_kd = 0
param_kdd = 0.4

class PurePursuit:
    def __init__(self, k_dd=param_kdd, wheel_base=2.65, waypoint_shift=1.4):
        self.k_dd = k_dd
        self.wheel_base = wheel_base
        self.waypoint_shift = waypoint_shift

    def get_control(self, waypoints, speed):
        waypoints[:, 0] += self.waypoint_shift
        look_ahead_distance = np.clip(self.k_dd * speed, 3, 20)
        track_point = get_target_point(look_ahead_distance, waypoints)
        if track_point is None:
            return 0

        alpha = np.arctan2(track_point[1], track_point[0])
        steer = np.arctan((2 * self.wheel_base * np.sin(alpha)) / look_ahead_distance)
        waypoints[:, 0] -= self.waypoint_shift
        return steer

class PIDController:
    def __init__(self, kp, ki, kd, set_point):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.set_point = set_point
        self.set_point = set_point
        self.int_term = 0
        self.derivative_term = 0
        self.last_error = None

    def get_control(self, measurement, dt):
        error = self.set_point - measurement
        self.int_term += error * self.ki * dt
        if self.last_error is not None:
            self.derivative_term = (error - self.last_error) / dt * self.kd
        self.last_error = error
        return self.kp * error + self.int_term + self.derivative_term

class PurePursuitPID:
    def __init__(self, pure_pursuit=PurePursuit(), pid=PIDController(param_kp, param_ki, param_kd, 0)):
        self.pure_pursuit = pure_pursuit
        self.pid = pid

    def get_control(self, waypoints, speed, desired_speed, dt):
        self.pid.set_point = desired_speed
        a = self.pid.get_control(speed, dt)
        steer = self.pure_pursuit.get_control(waypoints, speed)
        return a, steer