# Kaiwu - 腾讯开悟"峡谷追猎"强化学习项目概述

## 1. 项目背景

本项目基于**腾讯开悟强化学习开发框架 (KaiwuDRL)**，针对"峡谷追猎"赛题，使用强化学习训练智能体在网格地图中控制英雄（鲁班七号）躲避怪物追击并收集宝箱。

**平台**: 腾讯开悟比赛平台
**框架**: KaiwuDRL（王者荣耀团队自研的分布式强化学习框架）

---

## 2. 任务目标

**路径规划 + 生存博弈**

- 英雄在规定步数（默认1000步）内，躲避2个怪物追击，同时尽可能多地收集宝箱
- 任务得分 = 步数得分（完成步数 x 1.5）+ 宝箱得分（每箱100分）
- 被怪物捕获则任务失败

---

## 3. 环境详述

### 3.1 地图

- **大小**: 128x128 栅格化地图，左上角原点 (0,0)
- **地图数量**: 15张 — 10张开放给选手训练/评估，5张隐藏用于最终测评
- **配置文件**: `agent_xxx/conf/train_env_conf.toml`

### 3.2 元素

| 元素 | 说明 |
|------|------|
| 英雄（鲁班七号） | 1个，可8方向移动，21x21视野域，默认1格/步 |
| 怪物 | 最多2个，追逐英雄。怪物1开局出现，���物2默认300步后出现。500步后加速 |
| 宝箱 | 最多10个，每个+100分 |
| 加速Buff | 最多2个，拾取后50步内2格/步，200步后刷新 |
| 闪现技能 | 直线10格/斜向8格，冷却100步，可穿障碍收集路径宝箱 |

### 3.3 动作空间

共16个离散动作：8个移动方向(0-7) + 8个闪现方向(8-15)。基线PPO仅使用8个移动方向。

```
方向枚举:
       上(2)
  左上(3)  右上(1)
     \    /
左(4) --+-- 右(0)
     /    \
  左下(5)  右下(7)
       下(6)
```

### 3.4 观测数据结构

```
env.reset() / env.step() 返回:
├── observation
│   ├── step_no (int32)             # 当前步数
│   ├── frame_state (FrameState)    # 帧状态
│   │   ├── heroes (HeroState)      # 英雄: pos, treasure_score, step_score, etc.
│   │   ├── monsters (MonsterState[]) # 怪物: pos, speed, distance_bucket, direction
│   │   └── organs (OrganState[])   # 物件: sub_type(1=宝箱,2=buff), pos, distance
│   ├── env_info (EnvInfo)          # 环境全局信息: total_score, max_step, etc.
│   ├── map_info (int32[][])        # 21x21局部地图 (1=可通行, 0=障碍物)
│   └── legal_act (bool[16])        # 合法动作掩码
└── extra_info
    ├── map_id, result_code, result_message
    └── frame_state (全局)
```

---

## 4. 代码包结构

```
code/
├── agent_ppo/              # PPO基线智能体（可运行的基线）
│   ├── agent.py            # Agent主类: predict/exploit/learn/save_model/load_model
│   ├── algorithm/
│   │   └── algorithm.py    # PPO算法: loss计算、梯度更新
│   ├── conf/
│   │   ├── conf.py         # 超参数配置 (特征维度、学习率、PPO参数等)
│   │   ├── monitor_builder.py  # 监控面板配置
│   │   └── train_env_conf.toml # 环境配置
│   ├── feature/
│   │   ├── definition.py   # 数据结构定义 (ObsData/ActData/SampleData) + GAE
│   │   └── preprocessor.py # 特征预处理 + 奖励设计
│   ├── model/
│   │   └── model.py        # Actor-Critic MLP网络
│   └── workflow/
│       └── train_workflow.py  # 训练工作流
├── agent_diy/              # DIY模板（空模板，供自定义算法使用）
│   └── (同上结构)
├── conf/
│   └── configure_app.toml  # 全局训练配置 (batch_size, 样本池等)
├── train_test.py           # 代码正确性测试脚本
└── kaiwu.json              # 项目元数据
```

---

## 5. 基线PPO实现详解

### 5.1 特征工程 (40维)

| 部分 | 维度 | 内容 |
|------|------|------|
| hero_self | 4 | pos_x归一化, pos_z归一化, 闪现冷却归一化, buff剩余归一化 |
| monster_1 | 5 | is_in_view, pos_x/z归一化, 速度归一化, 距离归一化 |
| monster_2 | 5 | 同上，未生成时全为0 |
| map_local | 16 | 英雄中心4x4局部地图通行性 |
| legal_action | 8 | 移动方向合法掩码 |
| progress | 2 | 步数归一化, 存活比例 |
| **合计** | **40** | |

### 5.2 奖励设计

- `survive_reward`: 每步 +0.01（生存奖励）
- `dist_shaping`: +/- 0.1 x delta_dist（怪物距离塑形，远离怪物有正奖励）
- 使用 GAE (gamma=0.99, lambda=0.95) 计算 advantage 和 reward_sum

### 5.3 模型结构

```
Input (40D) -> MLP骨干 (40->128->64) -> Actor头 (64->8) -> action logits
                                       -> Critic头 (64->1) -> state value
```
- 正交初始化，Adam优化器 (lr=3e-4)
- 合法动作掩码: 非法动作logits加大负数惩罚后softmax

### 5.4 损失函数

```
total_loss = vf_coef * value_loss + policy_loss - beta * entropy_loss
```
- `value_loss`: Clipped价值函数损失
- `policy_loss`: PPO Clipped surrogate目标 (clip=0.2)
- `entropy_loss`: 动作熵正则化 (beta=0.001)，鼓励探索

### 5.5 超参数

| 参数 | 值 |
|------|-----|
| GAMMA | 0.99 |
| LAMDA | 0.95 |
| LR | 3e-4 |
| CLIP_PARAM | 0.2 |
| VF_COEF | 1.0 |
| BETA | 0.001 |
| GRAD_CLIP | 0.5 |
| ACTION_NUM | 8 |

---

## 6. 分布式计算框架 (KaiwuDRL)

### 6.1 核心组件

| 组件 | 功能 |
|------|------|
| **Environment** | 运行强化学习环境，返回观测obs |
| **Aisrv** | 训练中枢，收集样本，运行工作流，处理数据传输 |
| **Actor** | 预测服务，调用 `predict()`/`exploit()` 生成动作 |
| **Learner** | 训练服务，调用 `learn()` 完成梯度计算和模型迭代 |
| **MemoryPool** | 样本存储，Aisrv打包样本 -> Learner消费 |
| **ModelPool** | 模型存储，Learner产出 -> Actor同步最新模型 |

### 6.2 训练流程

```
Aisrv -> Environment: 发送配置，创建episode
Environment -> Aisrv: 返回原始观测
Aisrv -> Actor: 发送预测请求
Actor -> Aisrv: 返回动作指令（经过特征处理+模型推理）
Aisrv -> Environment: 执行动作
Environment -> Aisrv: 返回新观测
（循环以上步骤收集轨迹）
Aisrv -> MemoryPool: 发送训练样本
Learner <- MemoryPool: 采样训练
Learner -> ModelPool -> Actor: 同步最新模型
```

### 6.3 关键接口

| 接口 | 装饰器 | 用途 |
|------|--------|------|
| `workflow(envs, agents, logger, monitor)` | @attached | 训练工作流主函数 |
| `predict(list_obs_data)` | @predict_wrapper | 训练时随机采样预测 |
| `exploit(observation)` | @exploit_wrapper | 评估时贪心预测 |
| `learn(list_sample_data)` | @learn_wrapper | 消费样本进行训练 |
| `load_model(path, id)` | @load_model_wrapper | 加载模型参数 |
| `save_model(path, id)` | @save_model_wrapper | 保存模型参数 |

---

## 7. 优化方向

### 7.1 特征工程
- 添加宝箱位置/距离/优先级
- 利用历史轨迹预测怪物未来位置
- 路径规划评估逃跑路线质量
- 地图记忆（已探索/安全区域）
- 时序特征利用

### 7.2 奖励设计
- 宝箱收集奖励
- 探索新区域奖励
- 合理使用闪现的奖励
- 分阶段奖励权重

### 7.3 模型结构
- 加深网络容量
- 注意力机制关注重要特征
- 多头价值分解
- 辅助任务增强特征学习

### 7.4 动作空间
- 扩展到16维（加入闪现技能，动作8-15）

---

## 8. 监控与日志

- **监控面板**: 训练步数、预测次数、模型加载次数、样本比、CPU/GPU使用率、算法指标(total_loss/policy_loss/value_loss/entropy/reward)、环境指标(score/treasure/step/buff/flash/monster)
- **自定义监控**: 通过 `monitor_builder.py` 配置面板，调用 `monitor.push_data()` 上报
- **日志**: 统一日志服务，60条/分钟限制，支持 INFO/WARNING/ERROR 级别
