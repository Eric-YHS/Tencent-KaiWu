#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

Configuration for DIY Agent (Gorge Chase Enhanced PPO).
"""

import numpy as np


class Config:

    # ==================== Map ====================
    MAP_SIZE = 21        # 21x21 local observation map
    MAP_DIM = MAP_SIZE * MAP_SIZE  # 441

    # ==================== Scalar Feature Dims ====================
    HERO_DIM = 7         # pos_x, pos_z, flash_cd, buff_remain, speed, flash_count, is_accelerated
    MONSTER_DIM = 8      # is_in_view, dx, dz, dist, speed, dir_sin, dir_cos, danger
    NUM_MONSTERS = 2
    TREASURE_PER = 4     # top-4 nearest visible treasures
    TREASURE_DIM = 4     # exists, dx, dz, dist
    BUFF_PER = 2         # top-2 nearest visible buffs
    BUFF_DIM = 4         # exists, dx, dz, dist
    PROGRESS_DIM = 5     # step_norm, phase_onehot(3), survival_ratio
    AGG_DIM = 6          # min_mon_dist, num_vis_mon, near_treasure_dist, near_buff_dist, treasure_remain, buff_active
    LEGAL_DIM = 16       # full 16-action legal mask (8 move + 8 flash)
    LAST_ACT_DIM = 4     # dir_sin, dir_cos, was_flash, was_move

    SCALAR_DIM = (HERO_DIM
                  + MONSTER_DIM * NUM_MONSTERS
                  + TREASURE_PER * TREASURE_DIM
                  + BUFF_PER * BUFF_DIM
                  + PROGRESS_DIM
                  + AGG_DIM
                  + LEGAL_DIM
                  + LAST_ACT_DIM)  # = 78

    # ==================== Total Feature ====================
    TOTAL_FEATURE_DIM = MAP_DIM + SCALAR_DIM  # 441 + 78 = 519

    # ==================== Action & Value ====================
    ACTION_NUM = 16      # 8 movement + 8 flash
    VALUE_NUM = 1

    # ==================== PPO Hyperparameters ====================
    GAMMA = 0.99
    LAMDA = 0.95
    INIT_LR = 3e-4
    CLIP_PARAM = 0.2
    VF_COEF = 1.0       # increased from 0.5 — value loss needs more weight
    BETA_START = 0.02    # increased from 0.005 — prevent exploration collapse
    BETA_END = 0.003     # minimum entropy coefficient
    BETA_DECAY_STEPS = 8000  # linear decay over this many steps
    GRAD_CLIP = 0.5

    # ==================== Reward Weights ====================
    SURVIVE_REWARD = 0.1
    TREASURE_REWARD = 10.0       # increased from 5.0
    TREASURE_SHAPING_COEF = 0.5  # increased from 0.3
    MONSTER_SHAPING_COEF = 0.2
    DEATH_PENALTY = -20.0        # increased from -10.0
    SURVIVAL_BONUS = 20.0        # increased from 10.0
    BUFF_REWARD = 1.0            # increased from 0.5

    # Survival milestone rewards
    MILESTONE_300 = 3.0   # survive past early phase
    MILESTONE_500 = 5.0   # survive past monster speedup
    MILESTONE_700 = 5.0   # deep survival

    # Flash reward
    FLASH_ESCAPE_REWARD = 3.0   # reward for using flash when in danger

    DANGER_THRESHOLD = 10.0  # grid cells; monster within this = danger

    # ==================== Normalization Constants ====================
    MAP_FULL_SIZE = 128.0
    MAX_MONSTER_SPEED = 5.0
    MAX_FLASH_CD = 2000.0
    MAX_BUFF_DURATION = 50.0
    MAX_TREASURE_COUNT = 10
    MAX_FLASH_COUNT = 20.0

    # Feature split indices (for model to separate map vs scalar)
    MAP_START = 0
    MAP_END = MAP_DIM                        # 441
    SCALAR_START = MAP_DIM
    SCALAR_END = MAP_DIM + SCALAR_DIM        # 519
