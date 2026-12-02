# 腾讯开悟（峡谷追猎强化学习）

[English](README.md) · **中文**

基于腾讯开悟强化学习框架（KaiwuDRL）的「峡谷追猎」赛题代码与文档。智能体在 `128x128` 栅格地图中控制英雄躲避怪物追击、收集宝箱，并结合加速 Buff 与闪现技能完成路径规划与生存博弈。

## 目录结构

| 路径 | 说明 |
| :--- | :--- |
| [`LRJ/PROJECT_OVERVIEW.md`](LRJ/PROJECT_OVERVIEW.md) | 完整赛题背景、观测/动作空间与项目说明 |
| `LRJ/code/agent_ppo/` | PPO 基线智能体 |
| `LRJ/code/agent_diy/` | 自定义强化学习智能体、特征预处理与训练流 |
| `doc/` | 赛题参考资料 |
