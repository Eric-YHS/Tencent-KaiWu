#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

Hybrid CNN + FC network for DIY Agent.
  - CNN branch: processes 21x21 local map
  - FC branch:  processes scalar features (hero, monsters, organs, etc.)
  - Merged -> Actor head (16 actions) + Critic head (1 value)
"""

import torch
import torch.nn as nn
from agent_diy.conf.conf import Config


def _ortho_init(layer, gain=1.0):
    nn.init.orthogonal_(layer.weight.data, gain)
    nn.init.zeros_(layer.bias.data)


class Model(nn.Module):

    def __init__(self, device=None):
        super().__init__()
        self.model_name = "gorge_chase_diy"
        self.device = device

        map_dim = Config.MAP_DIM            # 441
        scalar_dim = Config.SCALAR_DIM      # 78
        action_num = Config.ACTION_NUM      # 16
        value_num = Config.VALUE_NUM        # 1
        map_size = Config.MAP_SIZE          # 21

        # ---- CNN branch for 21x21 local map ----
        self.map_conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        # After conv: 64 channels x 11x11 (21//2+1) = 64*11*11 = 7744
        conv_out = 64 * 11 * 11
        self.map_fc = nn.Sequential(
            nn.Linear(conv_out, 256),
            nn.ReLU(),
        )
        # Orthogonal init for conv layers
        for layer in self.map_conv:
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                _ortho_init(layer, gain=1.0)
        _ortho_init(self.map_fc[0], gain=1.0)

        # ---- FC branch for scalar features ----
        self.scalar_net = nn.Sequential(
            nn.Linear(scalar_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )
        for layer in self.scalar_net:
            if isinstance(layer, nn.Linear):
                _ortho_init(layer, gain=1.0)

        # ---- Merge layer ----
        merge_dim = 256 + 128  # = 384
        self.merge_net = nn.Sequential(
            nn.Linear(merge_dim, 256),
            nn.ReLU(),
        )
        _ortho_init(self.merge_net[0], gain=1.0)

        # ---- Actor head (16 actions) ----
        self.actor_head = nn.Linear(256, action_num)
        _ortho_init(self.actor_head, gain=0.01)

        # ---- Critic head (1 value) ----
        self.critic_head = nn.Linear(256, value_num)
        _ortho_init(self.critic_head, gain=1.0)

    def forward(self, obs, inference=False):
        """
        Args:
            obs: (batch, TOTAL_FEATURE_DIM) = (batch, 519)
        Returns:
            logits: (batch, 16)
            value:  (batch, 1)
        """
        # Split map and scalar
        map_part = obs[:, :Config.MAP_DIM]                           # (B, 441)
        scalar_part = obs[:, Config.MAP_DIM:Config.MAP_DIM + Config.SCALAR_DIM]  # (B, 78)

        # CNN branch: reshape to (B, 1, 21, 21)
        batch_size = map_part.size(0)
        map_input = map_part.view(batch_size, 1, Config.MAP_SIZE, Config.MAP_SIZE)
        map_out = self.map_conv(map_input)
        map_feat = self.map_fc(map_out)  # (B, 256)

        # Scalar branch
        scalar_feat = self.scalar_net(scalar_part)  # (B, 128)

        # Merge
        merged = torch.cat([map_feat, scalar_feat], dim=1)  # (B, 384)
        hidden = self.merge_net(merged)  # (B, 256)

        # Heads
        logits = self.actor_head(hidden)   # (B, 16)
        value = self.critic_head(hidden)   # (B, 1)

        return logits, value

    def set_train_mode(self):
        self.train()

    def set_eval_mode(self):
        self.eval()
