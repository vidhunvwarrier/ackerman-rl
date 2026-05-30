# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
import torch
from collections.abc import Sequence

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils.math import sample_uniform
from isaaclab.sim.spawners.shapes import CuboidCfg
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg

from .ackermann_rl_env_cfg import AckermannRlEnvCfg


class AckermannRlEnv(DirectRLEnv):
    cfg: AckermannRlEnvCfg

    def __init__(self, cfg: AckermannRlEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        
        self.prev_throttle = torch.zeros(self.num_envs, device=self.device)
        self.prev_steering = torch.zeros(self.num_envs, device=self.device)
        self.prev_actions = torch.zeros((self.num_envs, self.cfg.action_space), device=self.device)
        # print("Joint Names:")
        # print(self.robot.joint_names)
        
        # self._cart_dof_idx, _ = self.robot.find_joints(self.cfg.cart_dof_name)
        # self._pole_dof_idx, _ = self.robot.find_joints(self.cfg.pole_dof_name)

        # self.joint_pos = self.robot.data.joint_pos
        # self.joint_vel = self.robot.data.joint_vel
        # print(self.robot.data.body_names)
        self.steer_joint_ids, _ = self.robot.find_joints(
            [
                "base_link_left_nuckle_joint",
                "base_link_right_nuckle_joint",
            ]
        )

        self.drive_joint_ids, _ = self.robot.find_joints(
            [
                "left_nuckle_front_left_wheel_joint",
                "left_wheel_plate_rear_left_wheel_joint",
                "right_nuckle_front_right_wheel_joint",
                "right_wheel_plate_rear_right_wheel_joint",
            ]
        )
        self.lidar = self.scene.sensors["lidar"]
        
        # print("STEER IDS:", self.steer_joint_ids)
        # print("DRIVE IDS:", self.drive_joint_ids)
        
        # print("JOINT POS:")
        # print(self.robot.data.joint_pos)

        # print("JOINT VEL:")
        # print(self.robot.data.joint_vel)

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot_cfg)
        
        # add ground plane
        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())
        
        obstacle_cfg = CuboidCfg(
            size= (1.0, 1.0, 1.0),
            
            rigid_props=RigidBodyPropertiesCfg(
                rigid_body_enabled=False,
            ),
            
            collision_props=sim_utils.CollisionPropertiesCfg(),
            
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(1.0, 0.0, 0.0),
            ),
        )
        
        obstacle_cfg.func(
            # /World/envs/env_.*/
            prim_path="/World/envs/env_.*/obstacle",
            cfg=obstacle_cfg,
            translation=(4.0, 0.0, 0.5)
        )
        # clone and replicate
        self.scene.clone_environments(copy_from_source=False)
        
        # we need to explicitly filter collisions for CPU simulation
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])
        # add articulation to scene
        self.scene.articulations["robot"] = self.robot
        self.scene.sensors["lidar"] = self.cfg.lidar.class_type(self.cfg.lidar)
        
        # add lights
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        alpha = 0.9
        
        self.actions = (
            alpha * self.prev_actions + (1 - alpha) * actions
        )
        
        self.actions_diff = self.actions - self.prev_actions
        self.prev_actions = self.actions.clone()
   
    
    def _apply_action(self):

        raw_steering = self.actions[:, 0] * 0.4
        raw_throttle = self.actions[:, 1] * 20.0

        alpha = 0.7

        steering = (
            alpha * self.prev_steering
            + (1 - alpha) * raw_steering
        )

        throttle = (
            alpha * self.prev_throttle
            + (1 - alpha) * raw_throttle
        )

        self.prev_steering = steering.clone()
        self.prev_throttle = throttle.clone()

        throttle_deadband = 0.5
        steering_deadband = 0.01

        throttle = torch.where(
            torch.abs(throttle) < throttle_deadband,
            torch.zeros_like(throttle),
            throttle
        )

        steering = torch.where(
            torch.abs(steering) < steering_deadband,
            torch.zeros_like(steering),
            steering
        )

        # -----------------------------
        # TARGETS
        # -----------------------------
        steering_targets = steering.unsqueeze(1).repeat(1, 2)
        wheel_targets = throttle.unsqueeze(1).repeat(1, 4)

        # print("STEERING TARGETS:", steering_targets)
        # print("WHEEL TARGETS:", wheel_targets)
        self.robot.set_joint_position_target(
            steering_targets,
            joint_ids=self.steer_joint_ids
        )

        self.robot.set_joint_velocity_target(
            wheel_targets,
            joint_ids=self.drive_joint_ids
        )
    def _get_observations(self):

        ray_hits = self.lidar.data.ray_hits_w

        sensor_pos = self.robot.data.root_pos_w.unsqueeze(1)

        lidar_distances = torch.norm(
            ray_hits - sensor_pos,
            dim=-1
        )
        
        # print(lidar_distances)
        
        
        
        lidar_distances = torch.nan_to_num(
            lidar_distances,
            nan= 10.0,
            posinf= 10.0,
            neginf=0.0
        )
        
        lidar_distances = torch.clamp(
            lidar_distances,
            0.0,
            10.0
        )
        lidar_distances = lidar_distances / 10.0
        
        # print("Lidar distance:", lidar_distances)
        min_distance = torch.min(lidar_distances, dim=1)[0]
        
        # print(min_distance)
        
        self.collision = min_distance < 0.2
        
        obs = torch.cat([
            lidar_distances,
            self.robot.data.root_lin_vel_b[:, :1],
            self.robot.data.root_ang_vel_b[:, 2:3],
        ], dim=1)
        
        # print("LIDAR DISTANCES:", lidar_distances)
        
        # lin_vel = self.robot.data.root_lin_vel_b[:, 0]
        # ang_vel = self.robot.data.root_ang_vel_b[:, 2]

        # steer_pos = self.robot.data.joint_pos[:, self.steer_joint_ids[0]]

        # obs = torch.stack([
        #     lin_vel,
        #     ang_vel,
        #     steer_pos,
        # ], dim=1)

        return {"policy": obs}
    
    def _get_rewards(self) -> torch.Tensor:

        forward_vel = self.robot.data.root_lin_vel_b[:, 0]
        ang_vel = torch.abs(self.robot.data.root_ang_vel_b[:, 2])

        # encourage forward motion
        forward_reward = forward_vel * 2.0

        # penalize excessive turning/spinning
        stability_penalty = ang_vel * 0.1
        
        collision_penalty = self.collision.float() * 20.0
        
        action_reward = torch.sum(torch.square(self.actions), dim=1) * 0.05

        # alive reward
        alive_reward = 0.2

        reward = (
            forward_reward
            + alive_reward
            - stability_penalty
            - collision_penalty
            - action_reward
        )

        return reward

    def _get_dones(self):

        terminated = self.collision

        time_out = self.episode_length_buf >= self.max_episode_length - 1

        return terminated, time_out

    def _reset_idx(self, env_ids):

        if env_ids is None:
            env_ids = self.robot._ALL_INDICES

        super()._reset_idx(env_ids)
        
        self.prev_throttle[env_ids] = 0.0
        self.prev_steering[env_ids] = 0.0
        self.prev_actions[env_ids] = 0.0
        
        x = torch.rand(len(env_ids), device=self.device) * 4.0 + 2.0
        y = (torch.rand(len(env_ids), device=self.device) -0.5) * 4.0

        default_root_state = self.robot.data.default_root_state[env_ids]

        default_root_state[:, :3] += self.scene.env_origins[env_ids]

        self.robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)

        self.robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)
        
        joint_pos = self.robot.data.default_joint_pos[env_ids]
        joint_vel = self.robot.data.default_joint_vel[env_ids]

        self.robot.write_joint_state_to_sim(
            joint_pos,
            joint_vel,
            env_ids=env_ids
        )

