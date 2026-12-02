# Tencent KaiWu — Canyon Hunt DRL · 腾讯开悟「峡谷追猎」强化学习

Reinforcement learning agents built on **Tencent KaiwuDRL** for the **"Canyon Hunt" (峡谷追猎)** competition track: navigating a `128×128` grid map to evade pursuing monsters while collecting treasure chests and utilizing speed buffs and flash skills.

基于 **腾讯开悟分布式强化学习框架（KaiwuDRL）** 开发的「峡谷追猎」赛题智能体代码与文档仓库，涵盖路径规划、生存博弈、动作空间扩展（移动 + 闪现）与 PPO / 自定义算法实现。

## Repository Layout · 目录结构

| Path | Description |
| --- | --- |
| [`LRJ/PROJECT_OVERVIEW.md`](LRJ/PROJECT_OVERVIEW.md) | Detailed task rules, observation/action space, and framework overview（完整赛题背景、观测/动作空间与项目说明） |
| `LRJ/code/agent_ppo/` | PPO baseline agent implementation（PPO 基线智能体） |
| `LRJ/code/agent_diy/` | Custom DRL agent, feature preprocessor, reward design & training workflow（自定义算法、特征工程与训练流） |
| `doc/` | Competition reference documents（赛题参考资料） |
