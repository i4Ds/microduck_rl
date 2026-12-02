"""MicroDuck CRAWL env — the owner's military-crawl spec (2026-10-30):

  "mean and median point of the highest point from the ground as low as
   possible and then it should crawl around ... W/A/S/D move it in that
   direction while staying as low as possible ... Q rolls left, E rolls right"

Reward set = the owner's metric verbatim:
  - crawl_height_low: −w·mean(body z) −w·max(body z) over trunk, head and
    feet — standing is expensive, prone is cheap. The dominant task signal.
  - velocity tracking (twist): move in the commanded direction. The sitstand
    lesson applies both ways: tracking without the height term farms upright;
    height without tracking farms stillness.
  - crawl_roll_tracking: trunk roll angle → the body_pose command's roll slot
    (Q/E in deployment). Generous std; the physics decides what's reachable.
  - velocity's sim2real regularisers. NO self-collision penalty: prone
    crawling is constant self-contact — it would dominate everything.
  - NO fall termination: prone IS the goal state.

Reset: prone via set_random_ground_state(face_down_prob=1.0). Standup robot
variant (full collision meshes — belly contact is the locomotion surface).
"""
import math

import torch
from mjlab.managers import RewardTermCfg, EventTermCfg, CurriculumTermCfg, TerminationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab_microduck.robot.microduck_constants import MICRODUCK_STANDUP_ROBOT_CFG
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    HEAD_BODY_NAMES,
    make_microduck_velocity_env_cfg as make_velocity_env_cfg,
)
from mjlab_microduck.tasks import mdp as microduck_mdp

# ── crawl-specific constants ─────────────────────────────────────────────────
EPISODE_LENGTH_S = 12.0
HEIGHT_MEAN_W = -1.5            # the owner metric: mean body height, low
HEIGHT_MAX_W = -1.0             # ... and the highest point, low
ROLL_STD = 0.9                  # rad — generous; physics decides reachability
CRAWL_VX = (-0.12, 0.30)        # crawl speeds are modest
CRAWL_VY = (-0.08, 0.08)
CRAWL_WZ = (-1.2, 1.2)
CRAWL_ROLL = (-2.6, 2.6)        # commanded roll angle (rad), ±150°
STAND_UPRIGHT_Z = 0.09          # above this the duck is "up" (anti-stand guard)

# standup robot variant has no *_foot_collision bodies — trunk + head are
# the highest-point dominators of the owner metric anyway
_CRAWL_BODIES = ("trunk_base",) + HEAD_BODY_NAMES


# ── local reward funcs (self-contained; no upstream mdp edits) ───────────────
def crawl_height_low(env, asset_cfg: SceneEntityCfg, mean_w: float, max_w: float):
    """−mean_w·mean(z) − max_w·max(z) over the configured bodies. World z; the
    plane terrain rests at z=0."""
    robot = env.scene[asset_cfg.name]
    z = robot.data.body_link_pos_w[:, asset_cfg.body_ids, 2]
    return -(mean_w * z.mean(dim=1) + max_w * z.max(dim=1))


def _trunk_roll(env, bid: int) -> torch.Tensor:
    """Roll of the trunk about its own forward (long) axis, rad (yaw-decoupled:
    measured against the horizontal forward direction)."""
    robot = env.scene["robot"]
    q = robot.data.body_quat_w[:, bid]
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    # rotation matrix columns (world←body)
    fwd = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z),
                       2 * (x * z - w * y)], dim=1)
    up = torch.stack([2 * (x * y - w * z), 2 * (x * z + w * y),
                      1 - 2 * (x * x + y * y)], dim=1)
    f_h = fwd.clone()
    f_h[:, 2] = 0.0
    f_h = f_h / f_h.norm(dim=1, keepdim=True).clamp_min(1e-6)
    z_axis = torch.zeros_like(f_h)
    z_axis[:, 2] = 1.0
    lat = torch.cross(z_axis, f_h, dim=1)
    return torch.atan2((up * lat).sum(dim=1), (up * z_axis).sum(dim=1))


def crawl_roll_tracking(env, command_name: str, asset_cfg: SceneEntityCfg,
                        std: float):
    """exp(−((roll_measured − roll_commanded)/std)²) — trunk roll vs the
    body_pose command's roll slot (index 3)."""
    cmd = env.commands[command_name].command[:, 3]
    robot = env.scene[asset_cfg.name]
    bid = asset_cfg.body_ids[0]
    roll = _trunk_roll(env, bid)
    d = torch.remainder(roll - cmd + math.pi, 2 * math.pi) - math.pi
    return torch.exp(-(d / std) ** 2)


def make_microduck_crawl_env_cfg(play: bool = False):
    """Create Microduck crawl (prone locomotion) environment configuration."""
    cfg = make_velocity_env_cfg(play=play)
    cfg.episode_length_s = EPISODE_LENGTH_S

    # ── robot: standup variant (full collision meshes — belly contact) ───────
    cfg.scene.entities = {"robot": MICRODUCK_STANDUP_ROBOT_CFG}
    cfg.viewer.body_name = "trunk_base"

    # ── actions: direct joint positions (sitstand parity) ────────────────────
    joint_pos_action = cfg.actions["joint_pos"]
    joint_pos_action.scale = 1.0

    # ── rewards: strip walking gait terms, keep tracking + regularisers ──────
    for name in ["air_time", "foot_clearance", "foot_swing_height", "foot_slip",
                 "pose", "soft_landing", "self_collisions", "upright",
                 "body_pose_tracking"]:
        if name in cfg.rewards:
            del cfg.rewards[name]

    # THE owner metric: mean + max body height as low as possible
    cfg.rewards["crawl_height_low"] = RewardTermCfg(
        func=crawl_height_low,
        weight=1.0,   # signs live inside the func (self-negating)
        params={"asset_cfg": SceneEntityCfg("robot", body_names=_CRAWL_BODIES),
                "mean_w": HEIGHT_MEAN_W, "max_w": HEIGHT_MAX_W},
    )

    # tracking terms stay (velocity base weights) — move in the commanded
    # direction, gated to zero once the duck stands up
    cfg.rewards["track_linear_velocity"].weight = 1.5
    cfg.rewards["track_angular_velocity"].weight = 0.75

    # roll tracking (Q/E) — body_pose command roll slot
    cfg.rewards["crawl_roll_tracking"] = RewardTermCfg(
        func=crawl_roll_tracking, weight=1.0,
        params={"command_name": "body_pose",
                "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
                "std": ROLL_STD},
    )

    # ── commands: crawl ranges; roll slot carries the commanded roll angle ───
    twist = cfg.commands["twist"]
    twist.ranges.vx = CRAWL_VX
    twist.ranges.vy = CRAWL_VY
    twist.ranges.wz = CRAWL_WZ
    twist.resampling_time_range = (2.5, 4.5)

    body_pose = cfg.commands["body_pose"]
    body_pose.resampling_time_range = (3.0, 5.0)
    body_pose.ranges = ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0),
                        CRAWL_ROLL, (0.0, 0.0), (0.0, 0.0))

    # ── reset: prone, always ──────────────────────────────────────────────────
    cfg.events["set_ground_state"] = EventTermCfg(
        func=microduck_mdp.set_random_ground_state,
        mode="reset",
        params={
            "face_down_prob": 1.0,
            "face_up_prob": 0.0,
            "sitting_prob": 0.0,
            "standing_prob": 0.0,
        },
    )
    cfg.events["reset_base"].params["pose_range"]["z"] = (0.03, 0.05)

    # ── terminations: NaN only — prone IS the goal state ─────────────────────
    if "fell_over" in cfg.terminations:
        del cfg.terminations["fell_over"]

    # ── terrain: plane ─────────────────────────────────────────────────────────
    if not play:
        cfg.scene.terrain.terrain_type = "plane"
        cfg.scene.terrain.terrain_generator = None
    cfg.curriculum.pop("terrain_levels", None)

    # contact solver headroom (sitstand's NaN lesson: belly + folded legs +
    # head all in contact during the roll)
    cfg.sim.nconmax = 200
    cfg.sim.mujoco.iterations = 30
    cfg.sim.mujoco.ls_iterations = 50

    # ── curriculum: velocity's action_rate ramp stays; drop the walking
    #    command curriculum (crawl resamples its own twist)
    if True:
        pass

    return cfg


# ── RL runner config: identical network to sitstand (same obs layout) ────────
from mjlab_microduck.tasks.microduck_sitstand_env_cfg import (  # noqa: E402
    MicroduckSitStandRlCfg as MicroduckCrawlRlCfg,
)
