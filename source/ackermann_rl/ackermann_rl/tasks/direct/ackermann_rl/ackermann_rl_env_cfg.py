# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# from isaaclab_assets.robots.cartpole import CARTPOLE_CFG

from isaaclab.assets import ArticulationCfg
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg

from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.actuators import ImplicitActuatorCfg

from isaaclab.sensors import RayCasterCfg
from isaaclab.sensors.ray_caster import patterns
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass


@configclass
class AckermannRlEnvCfg(DirectRLEnvCfg):
    # env
    decimation = 2
    episode_length_s = 20.0
    # - spaces definition
    action_space = 2
    observation_space = 185
    state_space = 0

    # simulation
    sim: SimulationCfg = SimulationCfg(dt=1 / 120, render_interval=decimation)

    # robot(s)
    # robot_cfg: ArticulationCfg = CARTPOLE_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    robot_cfg: ArticulationCfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=UsdFileCfg(
            usd_path="/home/vidhun/ackermann_rl/source/ackermann_rl/assets/drive_bot_up.usd",
            rigid_props=RigidBodyPropertiesCfg(
                rigid_body_enabled=True,
                max_linear_velocity=20.0,
                max_angular_velocity=20.0,
                max_depenetration_velocity=5.0,
                enable_gyroscopic_forces=False,
            ),
        ),
        actuators={
            "steering": ImplicitActuatorCfg(
                joint_names_expr=[
                    "base_link_left_nuckle_joint",
                    "base_link_right_nuckle_joint",
                ],
                effort_limit=500.0,
                velocity_limit=10.0,
                stiffness=200.0,
                damping=40.0,
            ),
            "drive": ImplicitActuatorCfg(
                joint_names_expr=[
                    "left_nuckle_front_left_wheel_joint",
                    "left_wheel_plate_rear_left_wheel_joint",
                    "right_nuckle_front_right_wheel_joint",
                    "right_wheel_plate_rear_right_wheel_joint",
                ],
                effort_limit=2000,
                velocity_limit=100,
                stiffness=0.0,
                damping=2.0,
            ),
        },
    )

    lidar = RayCasterCfg(
        prim_path="/World/envs/env_.*/Robot/lidar_link",
        update_period=0.0,
        ray_alignment="yaw",
        pattern_cfg=patterns.LidarPatternCfg(
            channels=3,
            vertical_fov_range=(-2.0, 2.0),
            horizontal_fov_range=(-120, 120),
            horizontal_res=4.0,
        ),
        max_distance=10.0,
        debug_vis=False,
        mesh_prim_paths=["/World/ground", "/World/envs/env_.*/obstacle"],
    )
    # scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=64, env_spacing=4.0, replicate_physics=True
    )

    # custom parameters/scales
    # - controllable joint
    # cart_dof_name = "slider_to_cart"
    # pole_dof_name = "cart_to_pole"
    # - action scale
    action_scale = 2.0  # [N]
    # - reward scales
    rew_scale_alive = 1.0
    rew_scale_terminated = -2.0
    # rew_scale_pole_pos = -1.0
    rew_scale_cart_vel = -0.01
    # rew_scale_pole_vel = -0.005
    # - reset states/conditions
    # initial_pole_angle_range = [-0.25, 0.25]  # pole angle sample range on reset [rad]
    # max_cart_pos = 3.0  # reset if cart exceeds this position [m]
