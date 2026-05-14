"""
AMR Coursework 3 - Drone Controller
"""

import numpy as np
import os
import datetime

# PID GAINS

# OUTER LOOP
# Position -> Desired Velocity
KP_POS_XY = 1.75
KP_POS_Z = 1.25

KI_POS_XY = 0.20
KI_POS_Z = 0.12

KD_POS_XY = 0.06
KD_POS_Z = 0.05

# INNER LOOP
# Velocity -> Velocity Command
KP_VEL_XY = 1.35
KP_VEL_Z = 0.85

KI_VEL_XY = 0.08
KI_VEL_Z = 0.04

KD_VEL_XY = 0.10
KD_VEL_Z = 0.020

# YAW
KP_YAW = 1.2

# LIMITS
MAX_VEL_XY = 1.45
MAX_VEL_Z = 1.20

INTEGRAL_CLAMP = 1.0

VEL_INTEGRAL_CLAMP = 0.35

# FILTERS
VEL_FILTER_ALPHA_XY = 0.25
VEL_FILTER_ALPHA_Z = 0.70

# BENCHMARK SETTINGS
TARGET_THRESHOLD = 0.01

TRANSIT_TIME_LIMIT = 10.0

MONITOR_DURATION = 10.0

# GLOBAL VARIABLES
_integral = np.array([0.0, 0.0, 0.05])

_vel_integral = np.zeros(3)

_prev_pos = None

_actual_vel_filtered = np.zeros(3)

_prev_vel_error = np.zeros(3)

_first_step = True

_elapsed_time = 0.0

# TARGET TRACKING
_current_target = None

_transit_start_time = 0.0

_target_reached = False

_monitoring_active = False

_monitor_start_time = 0.0

# ERROR STORAGE
_position_error_samples = []

_yaw_error_samples = []

# CSV LOGGING
_csv_initialized = False

_csv_file = None

# CSV INITIALIZATION
def initialize_csv():

    global _csv_initialized
    global _csv_file

    if _csv_initialized:
        return

    timestamp = datetime.datetime.now().strftime(
        "%Y-%m-%d_%H-%M-%S"
    )

    folder_name = f"run_{timestamp}"

    os.makedirs(folder_name, exist_ok=True)

    csv_path = os.path.join(
        folder_name,
        f"log_{timestamp}.csv"
    )

    _csv_file = open(csv_path, "w")

    _csv_file.write(
        "time,"
        "x,y,z,"
        "target_x,target_y,target_z,"
        "yaw,target_yaw,"
        "vx,vy,vz,yaw_rate,"
        "position_error,yaw_error\n"
    )

    _csv_initialized = True

    print("\n================================================")
    print("CSV LOGGING STARTED")
    print("================================================")
    print(csv_path)

# ANGLE WRAP
def wrap_angle(angle):

    return (angle + np.pi) % (2.0 * np.pi) - np.pi

# MAIN CONTROLLER
def controller(state, target_pos, dt, wind_enabled=False):

    global _integral
    global _vel_integral
    global _prev_pos
    global _actual_vel_filtered
    global _prev_vel_error
    global _first_step
    global _elapsed_time

    global _current_target
    global _transit_start_time
    global _target_reached

    global _monitoring_active
    global _monitor_start_time

    global _position_error_samples
    global _yaw_error_samples

    initialize_csv()

    # INVALID DT
    if dt <= 0:

        return (0.0, 0.0, 0.0, 0.0)

    # UPDATE TIME
    _elapsed_time += dt

    # UNPACK STATE
    pos = np.array(state[0:3], dtype=float)

    yaw = float(state[5])

    # UNPACK TARGET
    target_xyz = np.array(target_pos[0:3], dtype=float)

    target_yaw = float(target_pos[3])

    # DETECT NEW TARGET
    target_tuple = tuple(target_pos)

    if _current_target != target_tuple:

        _current_target = target_tuple

        _transit_start_time = _elapsed_time

        _target_reached = False

        _monitoring_active = False

        _position_error_samples = []

        _yaw_error_samples = []

        _integral[:] = 0.0

        _vel_integral[:] = 0.0

        print("\n================================================")
        print("NEW TARGET DETECTED")
        print("================================================")

        print(f"Target X   : {target_xyz[0]:.3f}")
        print(f"Target Y   : {target_xyz[1]:.3f}")
        print(f"Target Z   : {target_xyz[2]:.3f}")
        print(f"Target Yaw : {target_yaw:.3f}")

        print("\nTransit timer started...")

    # POSITION ERROR
    error_world = target_xyz - pos

    cos_y = np.cos(yaw)

    sin_y = np.sin(yaw)

    error_body = np.array([

        cos_y * error_world[0]
        + sin_y * error_world[1],

        -sin_y * error_world[0]
        + cos_y * error_world[1],

        error_world[2]

    ])

    position_error = np.linalg.norm(error_world)

    # VELOCITY ESTIMATION
    if _prev_pos is None:

        actual_velocity = np.zeros(3)

    else:

        velocity_world = (
            pos - _prev_pos
        ) / dt

        raw_velocity = np.array([

            cos_y * velocity_world[0]
            + sin_y * velocity_world[1],

            -sin_y * velocity_world[0]
            + cos_y * velocity_world[1],

            velocity_world[2]

        ])

        alpha = np.array([
            VEL_FILTER_ALPHA_XY,
            VEL_FILTER_ALPHA_XY,
            VEL_FILTER_ALPHA_Z
        ])

        _actual_vel_filtered = (
            alpha * _actual_vel_filtered
            + (1.0 - alpha) * raw_velocity
        )

        actual_velocity = _actual_vel_filtered

    _prev_pos = pos.copy()

    # POSITION DERIVATIVE
    position_derivative = -actual_velocity

    # OUTER LOOP INTEGRAL
    if position_error < 0.06:

        _integral += error_body * dt

        _integral = np.clip(
            _integral,
            -INTEGRAL_CLAMP,
            INTEGRAL_CLAMP
        )

    else:

        _integral *= 0.98

    # OUTER LOOP PID
    desired_velocity = np.array([

        KP_POS_XY * error_body[0]
        + KI_POS_XY * _integral[0]
        + KD_POS_XY * position_derivative[0],

        KP_POS_XY * error_body[1]
        + KI_POS_XY * _integral[1]
        + KD_POS_XY * position_derivative[1],

        KP_POS_Z * error_body[2]
        + KI_POS_Z * _integral[2]
        + KD_POS_Z * position_derivative[2]

    ])

    # SATURATION
    desired_velocity[0] = np.clip(
        desired_velocity[0],
        -MAX_VEL_XY,
        MAX_VEL_XY
    )

    desired_velocity[1] = np.clip(
        desired_velocity[1],
        -MAX_VEL_XY,
        MAX_VEL_XY
    )

    desired_velocity[2] = np.clip(
        desired_velocity[2],
        -MAX_VEL_Z,
        MAX_VEL_Z
    )

    # INNER LOOP
    velocity_error = desired_velocity - actual_velocity

    # INNER INTEGRAL
    if position_error < 0.20:

        _vel_integral += velocity_error * dt

        _vel_integral = np.clip(
            _vel_integral,
            -VEL_INTEGRAL_CLAMP,
            VEL_INTEGRAL_CLAMP
        )

    else:

        _vel_integral *= 0.95

    # DERIVATIVE
    if _first_step:

        _prev_vel_error = velocity_error.copy()

        _first_step = False

    derivative_velocity_error = (
        velocity_error - _prev_vel_error
    ) / dt

    _prev_vel_error = velocity_error.copy()


    # VELOCITY COMMAND
    velocity_command = np.array([

        KP_VEL_XY * velocity_error[0]
        + KI_VEL_XY * _vel_integral[0]
        + KD_VEL_XY * derivative_velocity_error[0],

        KP_VEL_XY * velocity_error[1]
        + KI_VEL_XY * _vel_integral[1]
        + KD_VEL_XY * derivative_velocity_error[1],

        KP_VEL_Z * velocity_error[2]
        + KI_VEL_Z * _vel_integral[2]
        + KD_VEL_Z * derivative_velocity_error[2]

    ])

    # NEAR TARGET DAMPING
    if position_error < 0.010:

        velocity_command *= 0.90

    # YAW CONTROL
    yaw_error = wrap_angle(
        target_yaw - yaw
    )

    yaw_rate_command = KP_YAW * yaw_error

    # OUTPUT LIMITS
    velocity_command = np.clip(
        velocity_command,
        -1.0,
        1.0
    )

    yaw_rate_command = np.clip(
        yaw_rate_command,
        -1.745,
        1.745
    )

    vx = float(velocity_command[0])

    vy = float(velocity_command[1])

    vz = float(velocity_command[2])

    yaw_rate = float(yaw_rate_command)

    yaw_error_abs = abs(yaw_error)

    # TRANSIT TIME

    transit_time = (
        _elapsed_time
        - _transit_start_time
    )

    # TARGET REACHED
    if not _target_reached:

        if position_error < TARGET_THRESHOLD:

            _target_reached = True

            print("\n================================================")
            print("TARGET REACHED")
            print("================================================")

            print(
                f"Reached Target In : "
                f"{transit_time:.2f} seconds"
            )

            if transit_time <= TRANSIT_TIME_LIMIT:

                print("10-Second Requirement : PASS")

            else:

                print("10-Second Requirement : FAIL")

            print("\nStarting 10-second monitoring window...")

            _monitoring_active = True

            _monitor_start_time = _elapsed_time

    # MONITORING WINDOW

    if _monitoring_active:

        _position_error_samples.append(
            position_error
        )

        _yaw_error_samples.append(
            yaw_error_abs
        )

        monitor_elapsed = (
            _elapsed_time
            - _monitor_start_time
        )

        if monitor_elapsed >= MONITOR_DURATION:

            _monitoring_active = False

            pos_mean = np.mean(
                _position_error_samples
            )

            pos_std = np.std(
                _position_error_samples
            )

            yaw_mean = np.mean(
                _yaw_error_samples
            )

            yaw_std = np.std(
                _yaw_error_samples
            )

            print("\n================================================")
            print("FINAL BENCHMARK RESULTS")
            print("================================================")

            print(
                f"Position Error Mean : "
                f"{pos_mean:.6f}"
            )

            print(
                f"Position Error Std  : "
                f"{pos_std:.6f}"
            )

            print(
                f"Yaw Error Mean      : "
                f"{yaw_mean:.6f}"
            )

            print(
                f"Yaw Error Std       : "
                f"{yaw_std:.6f}"
            )

            print("\n================================================")
            print("PASS / FAIL RESULTS")
            print("================================================")

            print(
                f"Position Error Mean < 0.01 m : "
                f"{'PASS' if pos_mean < 0.01 else 'FAIL'}"
            )

            print(
                f"Position Error Std < 0.01 m  : "
                f"{'PASS' if pos_std < 0.01 else 'FAIL'}"
            )

            print(
                f"Yaw Error Mean < 0.01 rad    : "
                f"{'PASS' if yaw_mean < 0.01 else 'FAIL'}"
            )

            print(
                f"Yaw Error Std < 0.001 rad    : "
                f"{'PASS' if yaw_std < 0.001 else 'FAIL'}"
            )

            print("================================================")

    # CSV LOGGING

    _csv_file.write(

        f"{_elapsed_time:.4f},"

        f"{pos[0]:.4f},"
        f"{pos[1]:.4f},"
        f"{pos[2]:.4f},"

        f"{target_xyz[0]:.4f},"
        f"{target_xyz[1]:.4f},"
        f"{target_xyz[2]:.4f},"

        f"{yaw:.4f},"
        f"{target_yaw:.4f},"

        f"{vx:.4f},"
        f"{vy:.4f},"
        f"{vz:.4f},"

        f"{yaw_rate:.4f},"

        f"{position_error:.6f},"
        f"{yaw_error_abs:.6f}\n"

    )

    # RETURN COMMANDS
    return (
        vx,
        vy,
        vz,
        yaw_rate
    )