\# PID based UAV Feedback Control and Position Stabilisation



\## Project Overview



This project focuses on developing a PID-based autonomous UAV feedback control system for stable 3D flight, waypoint tracking, and yaw stabilisation.



The controller was designed using a cascaded PID control architecture consisting of:



\- Outer-loop position controller

\- Inner-loop velocity controller



The system converts positional errors into velocity references and generates stable UAV motion commands for autonomous navigation.



Additional stabilisation mechanisms such as:



\- Velocity filtering

\- Coordinate frame transformations

\- Integral windup prevention

\- Command saturation

\- Near-target damping

\- Yaw stabilisation



were implemented to improve flight robustness and tracking accuracy.



The controller was tested extensively in simulation and real-world experimental conditions.



\---



\## Features



\- Cascaded PID Control

\- UAV Position Stabilisation

\- Waypoint Tracking

\- Yaw Stabilisation

\- Velocity Filtering

\- Wind Disturbance Testing

\- CSV Flight Logging

\- Benchmarking and Monitoring



\---



\## Technologies Used



\- Python

\- PyBullet

\- PID Control

\- Robotics

\- Feedback Control Systems



\---



\## Author



Ansper Miranda

