# Tencent KaiWu (Canyon Hunt DRL)

Reinforcement learning agents built on Tencent KaiwuDRL for the "Canyon Hunt" (峡谷追猎) track. The hero moves on a `128x128` grid to evade two pursuing monsters and collect chests using movement, speed buffs, and flash skills.

基于腾讯开悟强化学习框架（KaiwuDRL）的「峡谷追猎」赛题代码与文档，包含 PPO 基线和自定义算法实现。

## Layout

| Path | Contents |
| :--- | :--- |
| [`LRJ/PROJECT_OVERVIEW.md`](LRJ/PROJECT_OVERVIEW.md) | Task rules, observation/action space, and project notes（完整赛题背景与项目说明） |
| `LRJ/code/agent_ppo/` | PPO baseline agent（PPO 基线） |
| `LRJ/code/agent_diy/` | Custom DRL agent, feature preprocessing, and training workflow（自定义算法与训练流） |
| `doc/` | Competition documents（赛题参考资料） |
