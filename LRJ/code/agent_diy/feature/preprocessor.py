#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

Enhanced feature preprocessor and reward design for DIY Agent.
"""

import math
import numpy as np
from agent_diy.conf.conf import Config

MAP_SIZE = Config.MAP_FULL_SIZE
MAX_MONSTER_SPEED = Config.MAX_MONSTER_SPEED
MAX_FLASH_CD = Config.MAX_FLASH_CD
MAX_BUFF_DURATION = Config.MAX_BUFF_DURATION
MAX_TREASURE_COUNT = Config.MAX_TREASURE_COUNT
MAX_FLASH_COUNT = Config.MAX_FLASH_COUNT


def _norm(v, v_max, v_min=0.0):
    v = float(np.clip(v, v_min, v_max))
    denom = v_max - v_min
    return (v - v_min) / denom if denom > 1e-6 else 0.0


def _dir_to_sin_cos(direction):
    direction = int(direction)
    if direction == 0:
        return 0.0, 0.0
    angles = {
        1: 0.0, 2: math.pi / 4, 3: math.pi / 2, 4: 3 * math.pi / 4,
        5: math.pi, 6: 5 * math.pi / 4, 7: 3 * math.pi / 2, 8: 7 * math.pi / 4,
    }
    angle = angles.get(direction, 0.0)
    return math.sin(angle), math.cos(angle)


class Preprocessor:
    def __init__(self):
        self.reset()

    def reset(self):
        self.step_no = 0
        self.max_step = 1000
        self.last_min_monster_dist_norm = 0.5
        self.last_nearest_treasure_dist_norm = 1.0
        self.treasures_collected_this_step = 0
        self.buffs_collected_this_step = 0
        self.reached_300 = False
        self.reached_500 = False
        self.reached_700 = False
        self.last_action = -1
        self.cur_min_mon_dist = 1.0

    def feature_process(self, env_obs, last_action):
        observation = env_obs.get("observation", env_obs)
        frame_state = observation.get("frame_state", {})
        env_info = observation.get("env_info", {})
        map_info = observation.get("map_info", None)
        legal_act_raw = observation.get("legal_action", [])

        self.step_no = observation.get("step_no", 0)
        self.max_step = env_info.get("max_step", 1000)
        self.last_action = last_action

        # ============= 1. Map Features (21x21 = 441D) =============
        map_feat = np.zeros(Config.MAP_DIM, dtype=np.float32)
        if map_info is not None and len(map_info) > 0:
            for r in range(min(len(map_info), Config.MAP_SIZE)):
                row = map_info[r]
                if isinstance(row, (list, np.ndarray)):
                    for c in range(min(len(row), Config.MAP_SIZE)):
                        map_feat[r * Config.MAP_SIZE + c] = float(row[c] != 0)

        # ============= 2. Hero Self (7D) =============
        hero = frame_state.get("heroes", {})
        hero_pos = hero.get("pos", {"x": 64, "z": 64})
        hero_x = float(hero_pos.get("x", 64))
        hero_z = float(hero_pos.get("z", 64))

        flash_cd = float(hero.get("flash_cooldown", env_info.get("flash_cooldown", 0)))
        buff_remain = float(hero.get("buff_remaining_time", 0))
        hero_speed = 2.0 if buff_remain > 0 else 1.0
        flash_count = float(env_info.get("flash_count", 0))
        is_accel = 1.0 if hero_speed > 1.0 else 0.0

        hero_feat = np.array([
            _norm(hero_x, MAP_SIZE),
            _norm(hero_z, MAP_SIZE),
            _norm(flash_cd, MAX_FLASH_CD),
            _norm(buff_remain, MAX_BUFF_DURATION),
            _norm(hero_speed, MAX_MONSTER_SPEED),
            _norm(flash_count, MAX_FLASH_COUNT),
            is_accel,
        ], dtype=np.float32)

        # ============= 3. Monster Features (8D x 2) =============
        monsters_raw = frame_state.get("monsters", [])
        monster_feats = []
        for i in range(Config.NUM_MONSTERS):
            if i < len(monsters_raw):
                m = monsters_raw[i]
                is_in_view = float(m.get("is_in_view", 0))
                m_pos = m.get("pos", {"x": 64, "z": 64})
                m_speed = float(m.get("speed", 1))
                m_dir = int(m.get("hero_relative_direction", 0))

                if is_in_view:
                    dx = float(m_pos.get("x", 64)) - hero_x
                    dz = float(m_pos.get("z", 64)) - hero_z
                    dist = math.sqrt(dx * dx + dz * dz)
                    dx_norm = _norm(dx, MAP_SIZE, -MAP_SIZE)
                    dz_norm = _norm(dz, MAP_SIZE, -MAP_SIZE)
                    dist_norm = _norm(dist, MAP_SIZE * 1.41)
                    speed_norm = _norm(m_speed, MAX_MONSTER_SPEED)
                else:
                    dx_norm, dz_norm = 0.0, 0.0
                    dist_norm = _norm(
                        float(m.get("hero_l2_distance", 5)) * 30.0, MAP_SIZE * 1.41
                    )
                    speed_norm = _norm(m_speed, MAX_MONSTER_SPEED)

                dir_sin, dir_cos = _dir_to_sin_cos(m_dir)
                danger = 1.0 if dist_norm < _norm(Config.DANGER_THRESHOLD, MAP_SIZE * 1.41) else 0.0

                monster_feats.append(np.array([
                    is_in_view, dx_norm, dz_norm, dist_norm,
                    speed_norm, dir_sin, dir_cos, danger,
                ], dtype=np.float32))
            else:
                monster_feats.append(np.zeros(Config.MONSTER_DIM, dtype=np.float32))

        # ============= 4. Organ Features =============
        organs_raw = frame_state.get("organs", [])
        treasures = []
        buffs = []
        for org in organs_raw:
            sub_type = int(org.get("sub_type", 0))
            org_pos = org.get("pos", {"x": 64, "z": 64})
            ox = float(org_pos.get("x", 64))
            oz = float(org_pos.get("z", 64))
            dx = ox - hero_x
            dz = oz - hero_z
            dist = math.sqrt(dx * dx + dz * dz)
            status = int(org.get("status", 0))
            if status != 1:
                continue
            entry = {
                "dx": _norm(dx, MAP_SIZE, -MAP_SIZE),
                "dz": _norm(dz, MAP_SIZE, -MAP_SIZE),
                "dist": _norm(dist, MAP_SIZE * 1.41),
                "raw_dist": dist,
            }
            if sub_type == 1:
                treasures.append(entry)
            elif sub_type == 2:
                buffs.append(entry)

        treasures.sort(key=lambda t: t["raw_dist"])
        buffs.sort(key=lambda b: b["raw_dist"])

        treasure_feats = np.zeros(Config.TREASURE_PER * Config.TREASURE_DIM, dtype=np.float32)
        prev_treasure_count = getattr(self, "_prev_treasure_count", len(treasures) + 1)
        self.treasures_collected_this_step = max(0, prev_treasure_count - len(treasures))
        self._prev_treasure_count = len(treasures)

        for i in range(Config.TREASURE_PER):
            base = i * Config.TREASURE_DIM
            if i < len(treasures):
                t = treasures[i]
                treasure_feats[base] = 1.0
                treasure_feats[base + 1] = t["dx"]
                treasure_feats[base + 2] = t["dz"]
                treasure_feats[base + 3] = t["dist"]

        prev_buff_count = getattr(self, "_prev_buff_count", len(buffs) + 1)
        self.buffs_collected_this_step = max(0, prev_buff_count - len(buffs))
        self._prev_buff_count = len(buffs)

        buff_feats = np.zeros(Config.BUFF_PER * Config.BUFF_DIM, dtype=np.float32)
        for i in range(Config.BUFF_PER):
            base = i * Config.BUFF_DIM
            if i < len(buffs):
                b = buffs[i]
                buff_feats[base] = 1.0
                buff_feats[base + 1] = b["dx"]
                buff_feats[base + 2] = b["dz"]
                buff_feats[base + 3] = b["dist"]

        # ============= 5. Progress (5D) =============
        step_norm = _norm(self.step_no, self.max_step)
        phase_ratio = self.step_no / max(self.max_step, 1)
        if phase_ratio < 0.3:
            phase = [1.0, 0.0, 0.0]
        elif phase_ratio < 0.5:
            phase = [0.0, 1.0, 0.0]
        else:
            phase = [0.0, 0.0, 1.0]
        survival_ratio = step_norm
        progress_feat = np.array([step_norm] + phase + [survival_ratio], dtype=np.float32)

        # ============= 6. Aggregated (6D) =============
        cur_min_mon_dist = 1.0
        for mf in monster_feats:
            if mf[0] > 0:
                cur_min_mon_dist = min(cur_min_mon_dist, mf[3])
        self.cur_min_mon_dist = cur_min_mon_dist
        num_vis_mon = sum(1.0 for mf in monster_feats if mf[0] > 0) / 2.0

        near_treasure_dist = treasures[0]["dist"] if treasures else 1.0
        near_buff_dist = buffs[0]["dist"] if buffs else 1.0
        treasure_remaining = _norm(env_info.get("total_treasure", 10) - env_info.get("treasures_collected", 0), MAX_TREASURE_COUNT)
        buff_active = is_accel

        agg_feat = np.array([
            cur_min_mon_dist, num_vis_mon, near_treasure_dist,
            near_buff_dist, treasure_remaining, buff_active,
        ], dtype=np.float32)

        # ============= 7. Legal Action (16D) =============
        legal_action = [0] * Config.LEGAL_DIM
        if isinstance(legal_act_raw, (list, np.ndarray)):
            if len(legal_act_raw) > 0 and isinstance(legal_act_raw[0], bool):
                for j in range(min(Config.LEGAL_DIM, len(legal_act_raw))):
                    legal_action[j] = int(legal_act_raw[j])
            elif len(legal_act_raw) > 0:
                valid_set = {int(a) for a in legal_act_raw if int(a) < Config.LEGAL_DIM}
                legal_action = [1 if j in valid_set else 0 for j in range(Config.LEGAL_DIM)]
        if sum(legal_action[:8]) == 0:
            legal_action[:8] = [1] * 8
        legal_action = [1 if a else 0 for a in legal_action]

        # ============= 8. Last Action (4D) =============
        if last_action >= 0 and last_action < 16:
            act_dir = last_action % 8
            was_flash = 1.0 if last_action >= 8 else 0.0
            was_move = 1.0 - was_flash
            angles = [0, math.pi / 4, math.pi / 2, 3 * math.pi / 4,
                      math.pi, 5 * math.pi / 4, 3 * math.pi / 2, 7 * math.pi / 4]
            angle = angles[act_dir]
            last_act_feat = np.array([math.sin(angle), math.cos(angle), was_flash, was_move], dtype=np.float32)
        else:
            last_act_feat = np.zeros(Config.LAST_ACT_DIM, dtype=np.float32)

        # ============= Concatenate All Features =============
        scalar_feat = np.concatenate([
            hero_feat,
            monster_feats[0], monster_feats[1],
            treasure_feats, buff_feats,
            progress_feat, agg_feat,
            np.array(legal_action, dtype=np.float32),
            last_act_feat,
        ])

        feature = np.concatenate([map_feat, scalar_feat])

        # ============= Reward Computation =============
        reward = self._compute_reward(
            cur_min_mon_dist, near_treasure_dist,
            treasure_remaining, buff_active, phase_ratio,
            last_action,
        )

        return feature, legal_action, reward

    def _compute_reward(self, cur_min_mon_dist, near_treasure_dist,
                        treasure_remaining, buff_active, phase_ratio,
                        last_action):
        # --- Survival reward (scaled by phase) ---
        phase_weight = 1.0 + phase_ratio
        survive_reward = phase_weight * Config.SURVIVE_REWARD

        # --- Monster distance shaping ---
        dist_shaping = Config.MONSTER_SHAPING_COEF * (cur_min_mon_dist - self.last_min_monster_dist_norm)
        self.last_min_monster_dist_norm = cur_min_mon_dist

        # --- Treasure distance shaping ---
        treasure_shaping = Config.TREASURE_SHAPING_COEF * (self.last_nearest_treasure_dist_norm - near_treasure_dist)
        self.last_nearest_treasure_dist_norm = near_treasure_dist

        # --- Treasure collection bonus ---
        treasure_bonus = Config.TREASURE_REWARD * self.treasures_collected_this_step

        # --- Buff collection bonus ---
        buff_bonus = Config.BUFF_REWARD * self.buffs_collected_this_step

        # --- Survival milestone rewards (one-time per episode) ---
        milestone_reward = 0.0
        if not self.reached_300 and self.step_no >= 300:
            milestone_reward += Config.MILESTONE_300
            self.reached_300 = True
        if not self.reached_500 and self.step_no >= 500:
            milestone_reward += Config.MILESTONE_500
            self.reached_500 = True
        if not self.reached_700 and self.step_no >= 700:
            milestone_reward += Config.MILESTONE_700
            self.reached_700 = True

        # --- Flash escape reward ---
        flash_reward = 0.0
        if last_action >= 8 and last_action < 16:
            # Used flash while in danger zone
            danger_threshold_norm = _norm(Config.DANGER_THRESHOLD, MAP_SIZE * 1.41)
            if cur_min_mon_dist < danger_threshold_norm:
                flash_reward = Config.FLASH_ESCAPE_REWARD

        reward = [survive_reward + dist_shaping + treasure_shaping
                  + treasure_bonus + buff_bonus + milestone_reward + flash_reward]
        return reward
