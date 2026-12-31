# A3 Cards 二期 Issue 3：高强度 AI 训练方案报告

> 本轮完成方案设计、Python 模型和 Node/TS 数据桥接，未改现有 TypeScript 规则逻辑。总目标仍是四项：卡顿/性能优化、音乐、AI 强化、移动端适配。本报告只展开第 3 项，但模型大小、推理延迟、部署方式会受移动端和性能目标约束。

---

## 0. 结论摘要

推荐路线：

**“当前状态全合法动作枚举 + 实体 Transformer 策略价值网络 + PIMC/IS-MCTS 搜索 + 自博弈/联赛训练”**

具体说：

1. 每个决策点枚举**当前所有合法动作**，不是暴力展开整棵游戏树。
2. 网络对每个合法动作打分，softmax 得到策略；同时输出价值、排名、身份信念等辅助头。
3. 训练时用搜索生成更强的策略目标，网络学习搜索；推理时可以“策略网络直接出牌”或“网络+轻量搜索”。
4. 先行为克隆现有启发式 AI，再自博弈；用联赛避免只会打自己。
5. 线上/单机都保留规则动作掩码和启发式兜底，模型永远不能看到隐藏手牌。

这条路线的核心不是“模型直接记住规则”，而是让模型学会：

- 长局价值判断；
- 队友/独食身份推断；
- 贡牌、回牌、领回、公布的长远收益；
- 混合策略，而不是固定套路。

---

## 1. 游戏建模与难点

### 1.1 游戏特征

A3 是：

- 4 人、52 张牌、每人 13 张；
- 不完全信息：看不到别人手牌；
- 队伍动态：♠A/♠3 持有者同队，同一人拿齐为独食；
- 身份隐藏：♠A/♠3 未打出/未公布前，队伍不确定；
- 混合合作/竞争：2v2 时队友共享收益，独食时 1v3；
- 长局：单局计分、贡牌、回牌、领回、目标分；
- 可变动作空间：单/对/三/顺子/同花/一铺/炸弹/同花顺。

### 1.2 决策点

| 阶段 | 动作 | 是否需要模型 | 说明 |
|---|---|---|---|
| 确认手牌 | 确认/超时 | 否 | 固定动作 |
| 独食公布 | 公布/不公布 | 是 | 二元、长周期收益 |
| 出牌 | 所有合法牌型 + 过牌 | 是 | 主战场 |
| 回牌 | 选 Y 张 | 是 | 组合子集 |
| 领回 | 从回牌池选 1 张 | 是 | 小动作空间 |
| 贡牌 | 当前引擎自动选最大牌 | 否 | `applyTribute` 自动执行 |
| 下一局确认 | 确认/超时 | 否 | 固定动作 |

注意：当前 `applyTribute` 是自动贡牌，保留 ♦4/♠A/♠3，按最大牌给出。因此“贡牌给哪张”暂时不是策略问题；如果以后规则改成玩家自选，再加 give 子策略。

### 1.3 动作空间规模

当前 `AiPlayer` 已经在做枚举：

- 首出/领出：大小为 1、2、3、5 的组合；
- 跟牌：只枚举与上一手同张数的组合；
- 回牌：`C(n, need)` 个合法子集；
- 领回：回牌池大小，最多约 9；
- 公布：2 个动作。

13 张手牌的全部 1/2/3/5 组合约为：

```text
C(13,1) + C(13,2) + C(13,3) + C(13,5)
= 13 + 78 + 286 + 1287
= 1664
```

再经过牌型识别、跟牌合法性、首手 ♦4 过滤后，通常只剩几十到几百个。**当前决策点全枚举是可行的；整棵游戏树全展开不可行。**

---

## 2. 推荐总体架构

```text
观测量（只含合法信息）
        │
        ▼
状态编码器：卡牌 token + 玩家 token + 全局特征 + 历史
        │
        ├── 策略头：对当前所有合法动作打分 → softmax
        ├── 价值头：队伍/独食的最终收益
        ├── 排名头：本局/长局名次
        ├── 身份信念头：♠A/♠3 归属、隐藏手牌概率
        └── 公布头：公布/不公布
        │
        ▼
动作选择：argmax / 低温度采样 / PIMC/IS-MCTS 搜索增强
```

训练时：

```text
自博弈 → 搜索产生策略目标 → 网络学习 → 新网络继续自博弈
```

推理时二选一：

- **Policy-only**：模型打分 + softmax/argmax，延迟最低；
- **Model + Search**：模型作为先验和叶节点价值，PIMC/IS-MCTS 提升强度。

建议线上用后者，单机/移动端用前者或蒸馏小模型。

---

## 3. 模型网络设计

### 3.1 输入表示

不要让网络直接吃原始 JSON，也不要把完整 `GameState` 喂进去；必须先做**只含合法信息**的 observation。

#### 全局特征

- 当前阶段、局数、目标分、四家累计分；
- 当前行动者、座位、是否独食、独食是否已公布；
- 上一手牌型、张数、牌力、领牌者、过牌数；
- 四家余牌数、已出完顺序；
- 贡牌计划、回牌池、领回顺序、当前领回者；
- 已打出的身份牌、自己手牌中的身份牌；
- 当前 trick 是否为领出。

#### 卡牌 token（52 个）

每张牌一个 token，特征包括：

- rank / suit embedding；
- 是否在自己手牌；
- 是否已打出、由谁打出；
- 是否在当前 trick；
- 是否在回牌池/贡牌区；
- 是否已知身份牌；
- 未知牌的位置概率（可选，由信念头提供）。

#### 玩家 token（4 个）

- 座位、余牌数、是否出完、名次；
- 是否队友/敌人/未知/独食；
- 是否已公布独食；
- 是否刚过牌；
- 累计分、是否 AI/真人。

#### 历史编码

- 最近若干轮出牌序列；
- 或者聚合特征：每个 rank 已出张数、每花色已出张数、谁在什么位置过牌；
- 不建议一开始上很长的 Transformer 历史，先用“最近 N 手 + 聚合统计”。

#### 动作 token

每个合法动作编码为：

- 动作类型：play / pass / return / pick / reveal；
- 牌集合；
- 牌型 kind、size、classRank、rep、是否压过上一手；
- 出牌后剩余手牌数；
- 动作后的结构分变化、控制牌消耗、是否拆对子/三张；
- 对回牌/领回：返回/领取的牌集合、剩余手牌结构、回牌池状态。

### 3.2 网络结构推荐

推荐 **Entity Transformer / Set Transformer**：

```text
卡牌 token (52) ─┐
玩家 token (4)  ─┼→ Transformer trunk → 状态向量 h_s
全局特征       ─┘
动作 a → 动作编码器 → h_a
logit(a) = MLP([h_s, h_a, h_s ⊙ h_a])
```

理由：

- 52 张牌天然是集合，顺序无关；
- 动作数量可变，用共享动作编码器最自然；
- 注意力可以学习牌与牌、牌与玩家、玩家与历史之间的关系；
- 比纯 MLP 更容易表达顺子、同花、队伍关系。

#### 推荐参数

| 版本 | d_model | 层数 | 头数 | FFN | 参数量 | 用途 |
|---|---:|---:|---:|---:|---:|---|
| Small | 96 | 3 | 4 | 384 | ~0.6M | 浏览器/移动端 policy-only |
| Base | 192 | 4 | 4 | 768 | ~3M | 服务器训练/推理 |
| Large | 256 | 6 | 8 | 1024 | ~8M | 离线教师/蒸馏源 |

动作编码器建议 2 层 MLP：`192 → 256 → 256`，最后与状态向量拼接再过 `512 → 256 → 1`。

### 3.3 输出头

不要把所有阶段塞进一个 softmax，建议**共享 trunk + 分阶段动作头**：

| 头 | 动作集合 | 输出 |
|---|---|---|
| Play 头 | 所有合法牌型 + pass | softmax |
| Return 头 | 所有合法 Y 张子集 | softmax |
| Pick 头 | 回牌池每张牌 | softmax |
| Reveal 头 | 公布/不公布 | 2 类 softmax |
| Value 头 | — | 队伍/独食最终收益 |
| Rank 头 | — | 本局名次分布或长局排名 |
| Belief 头 | — | ♠A/♠3 归属、隐藏牌归属 |

分阶段头的关键好处：不同阶段的合法动作约束完全不同，混在一起会让 mask 和训练目标很别扭。共享 trunk 已经足够让它们互相迁移。

### 3.4 softmax 与非法动作

对每个阶段：

\[
\pi_\theta(a|s)=\frac{\exp(z_\theta(s,a))}{\sum_{a'\in A(s)}\exp(z_\theta(s,a'))}
\]

其中 \(A(s)\) 是规则层枚举出的合法动作。非法动作直接 mask 为 \(-\infty\)。这样模型永远不会输出非法牌型，规则引擎仍是最终裁判。

训练时温度 \(\tau=1\)，评估时 \(\tau \to 0\)；自博弈前 15–20 手用较高温度保证探索，之后降到 0.25 左右。

---

## 4. 训练方法

### 4.1 总体流程

```text
1. 行为克隆：用当前启发式 AI 生成示范
2. 搜索增强：PIMC/IS-MCTS 产生更强策略目标
3. 自博弈：当前网络与历史快照/启发式/搜索 AI 对战
4. 联赛：按 Elo 采样对手，避免只适应自己
5. 蒸馏/量化：导出服务器和移动端模型
```

### 4.2 搜索：PIMC / IS-MCTS

因为是不完全信息游戏，不能直接拿完整状态做普通 MCTS。

推荐：

1. 从公开信息采样 K 个一致的隐藏世界：
   - 自己手牌已知；
   - 已出牌已知；
   - 各家余牌数已知；
   - ♠A/♠3 归属按已公开信息约束采样；
   - 未知牌在对手之间按余牌数分配；
   - 可选：按对手策略似然加权。
2. 每个世界跑一次 MCTS，网络作为先验和叶节点价值。
3. 聚合各世界的访问次数/价值：

\[
Q(a)=\frac{1}{K}\sum_{k=1}^{K}Q_k(a),\quad
N(a)=\sum_{k=1}^{K}N_k(a)
\]

4. 用聚合后的访问分布作为策略目标。

参数建议：

- 训练：K=8–16 个 determinization，每世界 100–300 次模拟；
- 评估：K=16–32，300–800 次模拟；
- 根节点 Dirichlet 噪声：α=0.3，ε=0.25；
- 推理：K=4–8，100–200 次模拟，或直接 policy-only。

PIMC 有“策略融合/非局部性”偏差，不能保证博弈论最优。缓解方式：

- 增加 determinization 数量；
- 用 IS-MCTS 在信息集上搜索；
- 用信念头/对手模型加权采样；
- 残局用 CFR/CFR+ 求解并蒸馏；
- 评估时和不同风格对手打，避免自博弈过拟合。

### 4.3 训练目标

#### 策略目标

来自搜索访问分布：

\[
\pi^*(a|s)\propto N(s,a)^{1/\tau}
\]

#### 价值目标

从行动者视角定义最终收益：

- 2v2：队伍最终胜负/得分；
- 独食：独食者自己的最终胜负/得分；
- 可归一化到 \([-1,1]\)，也可用“最终分差/目标分”。

建议多任务价值：

- `v_team`：队伍最终获胜概率；
- `v_score`：最终得分差；
- `v_rank`：最终名次分布。

#### 身份/手牌信念目标

辅助头预测：

- ♠A 在哪个座位；
- ♠3 在哪个座位；
- 每张未知牌属于哪个玩家的概率（可选，52×4）。

这些目标只用于训练表征，不要求推理时全部使用。

### 4.4 损失函数

\[
L = L_{policy} + \lambda_v L_{value} + \lambda_r L_{rank} + \lambda_b L_{belief} - \lambda_e H(\pi) + \lambda_w \|\theta\|^2
\]

其中：

\[
L_{policy}=-\sum_{a}\pi^*(a|s)\log \pi_\theta(a|s)
\]

\[
L_{value}=\mathrm{Huber}(v^*-v_\theta(s))
\]

\[
L_{rank}=-\sum_{r=1}^{4}y_r\log p_\theta(r|s)
\]

\[
L_{belief}=\mathrm{BCE}(\text{identity ownership})
\]

建议初始权重：

| 项 | 权重 |
|---|---:|
| policy | 1.0 |
| value | 1.0 |
| rank | 0.3 |
| belief | 0.1 |
| entropy | 0.01 |
| weight decay | 1e-4 |

如果不用搜索目标，也可以做 REINFORCE：

\[
L_{pg}=-\log \pi_\theta(a|s)(G-V_\theta(s))
\]

但**不建议从零纯 REINFORCE**：方差大、样本效率低。先行为克隆 + 搜索目标，再自博弈，稳定得多。

### 4.5 训练超参数

| 参数 | 建议 |
|---|---|
| 优化器 | AdamW |
| 学习率 | 2e-4（大模型 1e-4） |
| 调度 | 5% warmup + cosine |
| batch | 512–2048 |
| grad clip | 1.0 |
| dropout | 0.1 |
| 自博弈局数 | 先 5–10 万，再 30–100 万 |
| 数据缓冲 | 100–500 万样本，优先近期 |
| 联赛快照 | 每 1–2 万局保存一次 |
| 评估局数 | 每次 2000–10000 局，换座/重复牌局 |

### 4.6 训练模拟器

这是最大的工程风险。当前规则引擎是 TypeScript，训练通常在 Python。三种选择：

| 方案 | 速度 | 规则一致性 | 工作量 |
|---|---|---|---|
| Node worker + 现有 TS 引擎 | 中 | 高 | 低 |
| Python 重写 | 中低 | 有分歧风险 | 中 |
| Rust/C++ 模拟器 + Python | 高 | 需差分测试 | 高 |

建议：

- **v1 用 Node/TS 引擎 + worker threads 自博弈**，保证规则完全一致；
- 模型训练在 Python/PyTorch，数据用 JSONL/Parquet 交换；
- 如果吞吐不够，再做 Rust 模拟器；
- 无论哪种，都要用现有 TS 规则测试做**差分验证**：随机状态、随机合法动作，比较两边结果。

---

## 5. 各阶段策略补齐

### 5.1 出牌/过牌

- 动作：所有合法牌型 + pass。
- 输入：手牌结构、控制牌（2/3）、身份牌、队友/对手余牌数、上一手牌型、是否领出、过牌数。
- 目标：搜索访问分布；价值头看长局。
- 当前 `AiPlayer.playScore` 的 `structureScore`、`controlCost`、`breakCost` 可以作为特征和教师信号。
- 残局：当总剩余牌数较少时，用 determinized alpha-beta/CFR 做精确搜索。

### 5.2 回牌策略

回牌是“收到贡牌后选 Y 张还回去”，不能选 ♦4/♠A/♠3。

- 动作：所有合法 Y 张子集；`C(n,Y)` 通常很小。
- 特征：
  - 回牌后手牌结构（对子/三张/顺子/同花/炸弹）；
  - 自己收到的贡牌；
  - 谁将进入领回、领回顺序；
  - 对手可能缺什么牌（信念）；
  - 保留 2/3 控制牌；
  - 是否拆掉现有结构。
- 训练目标：搜索/自博弈；回牌后的长局价值。
- 当前 `chooseReturnFor` 用 `keepValue`，只能算基线；模型应学会“给对手留什么牌”和“自己保留什么结构”。

### 5.3 领回策略

- 动作：回牌池中每张牌。
- 特征：手牌结构、回牌池组成、当前领回顺序、后续还有谁领、自己还差几张。
- 目标：搜索/自博弈；不仅要补自己的结构，还要阻止对手拿到关键牌。
- 当前 `choosePickFor` 用 `structureScore + rank`，是很好的 bootstrap 教师。

### 5.4 独食公布策略

公布是二元决策，但影响很长：

- 公布后本局取消贡牌；
- 但会暴露独食身份；
- 且下一局贡牌值按公布值计算。

不能只看本局，必须用**长局价值**。

网络设计：

- 共享 trunk；
- 单独 reveal 头输出 2 类 logits；
- 训练目标来自搜索：分别模拟“公布/不公布”两条分支，用 Q 值差生成软目标：

\[
\pi^*(reveal)=\mathrm{softmax}(Q(reveal)/\tau,\ Q(no\ reveal)/\tau)
\]

- 特征：手牌强度、控制牌数量、贡牌计划、当前比分/目标分、对手可能的身份、独食是否容易被识破。
- 当前 `shouldRevealSolo` 的“结构分 ≥26 且控制牌 ≥2”作为基线/教师。

公布数据会稀疏，建议：

- 对独食局面过采样；
- 用搜索给每个独食局面打两个分支的 Q 值；
- 用辅助头预测“公布后下一局贡牌收益变化”。

### 5.5 贡牌

当前自动执行，无需模型。若未来改成玩家选择，再增加 give 头：

- 动作：合法贡牌子集（保留身份牌/♦4）；
- 特征：手牌结构、给谁、下一局回牌/领回关系；
- 目标：搜索/自博弈。

### 5.6 队友/身份信念

这是高强度 AI 的关键。

- 公开信息：自己手牌、已出牌、已打出的 ♠A/♠3、公布状态、贡牌/回牌公开信息、余牌数。
- 隐藏信息：其他手牌、未公开的 ♠A/♠3 归属。
- 用粒子滤波/信念采样维护隐藏世界分布；
- 辅助头预测身份归属，帮助主网络；
- 2v2 时价值目标是队伍收益；独食时是自己的收益；
- 队友身份不确定时，不能强行当队友/对手，要按概率决策。

当前 `AiPlayer.publicTeams` 已经坚持“不读隐藏队伍”，新模型必须继承这个约束，并加自动化测试：改变隐藏手牌但不改变公开信息时，模型输出应保持不变（除通过合法观测变化）。

### 5.7 对手建模

- 用对手历史动作估计其手牌分布/风格；
- 联赛中保留不同风格快照；
- 对“激进/保守/爱留炸弹”等风格做条件化或采样；
- 不要只训练“打自己”，否则会机械。

---

## 6. 机器策略如何辅助模型

这里的“机器策略”可以理解为规则启发式、搜索、对手模型，它们不是替代网络，而是辅助：

| 作用 | 方式 |
|---|---|
| 教师 | 行为克隆当前 `AiPlayer`，冷启动 |
| 先验 | 搜索时用网络策略作为先验 |
| 兜底 | 模型加载失败/延迟超限时回退启发式 |
| 基线 | 评估新模型是否真的更强 |
| 特征 | `structureScore`、`controlCost`、`keepValue`、`publicTeams` 作为输入特征 |
| 数据 | 启发式/搜索自博弈生成训练数据 |
| 安全 | 规则动作 mask，禁止非法动作 |
| 探索 | 启发式对手 + 联赛快照，避免自博弈退化 |

当前代码的接入点：

| 当前方法 | 新策略 |
|---|---|
| `AiPlayer.choosePlay` | Play 头 + 搜索 |
| `AiPlayer.chooseReturn` | Return 头 |
| `AiPlayer.choosePick` | Pick 头 |
| `AiPlayer.shouldRevealSolo` | Reveal 头 |
| `AiPlayer.chooseAction` | 统一编排，按阶段调用对应头 |
| `legal.ts` | 扩展成 `legalActions(state, seat)` 全动作枚举 |
| `server/rooms.mjs` AI 调度 | 异步/worker 推理，保持 `A3_AI_DELAY_MS` 可调 |
| `OnlineGame` 提示 | 可复用轻量模型或服务端提示接口 |

---

## 7. 评估方法

### 7.1 基线

- 当前启发式 `AiPlayer`；
- 随机合法动作；
- 启发式 + 随机 rollout；
- 历史模型快照；
- 搜索版模型。

### 7.2 指标

- 对当前启发式的胜率/得分差；
- 2v2 与独食分开统计；
- 平均名次、目标分达成率；
- 贡牌/回牌/领回收益；
- 公布决策的期望收益；
- 非法动作率（必须为 0）；
- 单次决策延迟、内存、模型大小；
- 人类主观评价：是否“机械”。

### 7.3 评估协议

- 重复牌局 + 换座，降低发牌方差；
- 至少 2000–10000 局；
- 报告 95% 置信区间；
- 与多个风格对手打，不只打自己；
- 做消融：无搜索、无信念头、无 rank 头、无历史、不同模型大小。

### 7.4 防作弊测试

- 只给模型合法观测；
- 随机替换隐藏手牌，公开信息不变，模型输出应不变；
- 检查训练数据生成是否误用 `teams.groups` 或对手手牌；
- 线上 `GameView` 不包含隐藏信息。

---

## 8. 部署与性能

### 8.1 训练/推理技术栈

- 训练：Python + PyTorch；
- 导出：ONNX（推荐）或 TorchScript；
- 服务器：Node + `onnxruntime-node`，或把推理放到 worker thread；
- 浏览器：`onnxruntime-web`（WASM/WebGPU），小模型 + INT8 量化；
- 单机离线：Small 模型或启发式兜底；在线高强度：服务器 Base 模型 + 轻量搜索。

### 8.2 延迟预算

| 场景 | 目标 |
|---|---|
| 服务器 policy-only | < 30ms/决策 |
| 服务器 + 100–200 次搜索 | < 100–150ms/决策 |
| 浏览器 Small policy-only | < 20–30ms/决策 |
| 移动端 | 同上，必要时降低搜索或纯策略 |

注意：

- 当前在线 AI 在 `server/rooms.mjs` 里按计时器调度；模型推理如果同步会阻塞事件循环，建议 worker thread 或异步队列。
- 单机 `App.tsx` 的 AI 在浏览器主线程；必须用 Web Worker，避免卡动画。
- 这与“卡顿优化”目标直接相关：搜索不能阻塞渲染，模型不能太大。

### 8.3 模型发布

- 模型版本号 + 规则引擎版本号绑定；
- 线上灰度/A-B；
- 模型加载失败自动回退启发式；
- 记录每局模型版本，便于回放和评估；
- 移动端模型可单独发布，不与主包强绑定。

---

## 9. 里程碑建议

| 阶段 | 交付 |
|---|---|
| M0 | 统一 `observation` + `legalActions` API；现有 AI 行为基线；评估脚本 |
| M1 | 全合法动作枚举 + 启发式 PIMC 搜索；先超过当前 AI |
| M2 | 策略价值网络 + 行为克隆 + 搜索目标；离线评估 |
| M3 | 自博弈 + 联赛；2v2/独食分角色训练 |
| M4 | Return/Pick/Reveal 专用头 + 残局搜索/CFR |
| M5 | 蒸馏/量化/ONNX；服务器与浏览器接入；性能压测 |
| M6 | 人类评估、线上灰度、调参 |

---

## 10. 风险与待决策

1. **规则模拟器一致性**：训练引擎与 TS 引擎必须差分测试，否则模型学的是另一个游戏。
2. **PIMC 偏差**：不完全信息下 PIMC 不是博弈论最优；用 IS-MCTS/CFR 残局/信念头缓解。
3. **算力与数据量**：先小模型、少搜索，验证收益再扩大。
4. **自博弈过拟合**：联赛、历史快照、启发式对手。
5. **公布/回牌数据稀疏**：过采样 + 搜索打标。
6. **移动端延迟**：Small 模型/策略-only/Worker。
7. **隐藏信息泄漏**：观测层强约束 + 自动化测试。
8. **奖励设计**：只用最终胜负太稀疏；用得分/名次辅助，但最终仍以长局目标为准。

---

## 11. 对“暴力搜索 + 模型打分 + softmax”的评价

方向正确，但要精确限定：

- **应该暴力枚举**：当前决策点的所有合法动作；
- **不应该暴力展开**：整棵未来游戏树；
- **模型打分**：对每个合法动作输出 logit；
- **softmax**：在合法动作集合上归一化；
- **训练**：用搜索产生的访问分布作为 softmax 目标，而不是只用最终胜负做纯策略梯度；
- **推理**：可以 policy-only，也可以模型+搜索。

一句话：

> **动作层全枚举，未来层用搜索和网络估值；网络学搜索，搜索再用网络增强。**

这是当前工程条件下，兼顾强度、实现成本和移动端延迟的最稳妥路线。

---

## 12. 对应代码（Python + Node/TS）

本轮同步实现了一个可运行的 PyTorch 模型骨架，位于：

```text
training/
  a3_ai/
    schema.py     观察、动作、阶段、卡牌编码常量
    features.py   单样本/批次编码，动作 mask，目标张量
    model.py      实体 Transformer、动作编码器、分阶段策略头、价值/排名/信念头
    losses.py     policy/value/rank/belief/reveal/entropy 损失
    pimc.py       PIMC 搜索骨架，依赖 GameEnv 适配器
    selfplay_data.py  JSONL 读取与按阶段分组
    train.py      随机批次冒烟训练；--data 时读取真实自博弈 JSONL
    train_from_jsonl.py 真实自博弈 JSONL 的独立训练入口
  bridge/
    legalActions.ts  全阶段合法动作枚举与动作特征
    observation.ts   cheating-free Observation 特征导出
    selfplay.ts      使用现有 TS 规则引擎生成自博弈 JSONL
    tsconfig.json    独立 typecheck 配置（allowImportingTsExtensions）
  tests/
    test_model.py 形状、mask、softmax、损失、反向传播测试
    test_pimc.py  PIMC 规划器冒烟测试
  README.md       运行方式与接入说明
  requirements.txt
```

这份代码不是规则引擎的替代品，而是报告第 3–6 节模型与训练逻辑的参考实现。真实训练时，`Observation`、`Action` 和 `GameEnv` 应由 TypeScript 规则引擎导出，或由经过差分测试的 Python/Rust 模拟器实现。

### 12.1 最小闭环验证

使用现有 TS 规则引擎 + 当前启发式 `AiPlayer` 自博弈：

```bash
npm run selfplay -- --matches 1 --target 5 --max-rounds 8 --max-samples 300 --out training/data/selfplay.jsonl
```

本次生成 210 个样本：

```text
reveal: 1
play:   191
return: 5
pick:   13
fallbacks: 0
```

`fallbacks=0` 表示启发式 AI 选择的动作全部能在导出的合法动作集中找到，动作枚举与现有 AI 没有分歧。

用真实 JSONL 做一步训练：

```bash
python -m training.a3_ai.train --data training/data/selfplay.jsonl --batch-size 8 --steps 1
```

`training/a3_ai/train_from_jsonl.py` 是同一逻辑的独立入口。

实测输出：

```text
loaded samples: {'reveal': 1, 'play': 191, 'return': 5, 'pick': 13}
step 0001 total_loss=14.3168
  reveal: loss=1.8180 policy=0.4601 ...
  play:   loss=3.1254 policy=1.9963 ...
  return: loss=6.5043 policy=5.5341 ...
  pick:   loss=2.8691 policy=1.5766 ...
```

这证明“TS 规则引擎 → Observation/legalActions → JSONL → Python 模型 → 反向传播”链路已打通。当前 `policy` 是启发式 AI 的 one-hot 目标，只用于最小闭环；下一步应替换为 PIMC/IS-MCTS 搜索访问分布。

桥接层已通过独立 typecheck：

```bash
npx tsc -p training/bridge/tsconfig.json --noEmit
```

---

## 13. 训练运行、Verify 与 Benchmark

### 13.1 配置文件

- `training/configs/train.json`：本地小步数调试；
- `training/configs/train.server.json`：服务器长训练；
- `training/configs/smoke.json`：3 步端到端冒烟。

主要字段：

| 字段 | 作用 |
|---|---|
| `training.max_steps` | 硬性训练步数上限 |
| `training.verify_interval` | 每隔多少步跑一次 holdout benchmark |
| `training.verify_patience` | 连续未提升多少次后调整 |
| `training.min_delta` | 判定提升的最小幅度 |
| `training.verify_metric` | verify 指标，如 `policy_top1`、`value_mae`、`strength.win_rate` |
| `training.verify_mode` | `max` / `min` |
| `training.target_metric_value` | 达到后立即停止；`null` 关闭 |
| `training.lr_decay_factor` | 未提升时学习率乘数 |
| `training.max_lr_drops` | 最多降 LR 次数，用完后再触发 patience 就早停 |
| `benchmark.games/target/max_rounds/timeout_sec` | 强度 benchmark 参数 |
| `dashboard.host/port/refresh_seconds` | dashboard 监听地址和刷新间隔 |
| `model_server.host/port` | 本地模型推理服务地址 |

行为：

```text
每 verify_interval 步：
  holdout benchmark + 可选 strength benchmark
  写 metrics.jsonl / dashboard / last.pt
  指标提升 → best.pt
  连续 verify_patience 次未提升 → 降 LR
  LR 降级次数用完 → 早停
  达到 max_steps → 正常结束
  达到 target_metric_value → 立即结束
```

### 13.2 Dashboard 与模型服务

- Dashboard 默认 `127.0.0.1:8765`；
- 模型服务默认 `127.0.0.1:8766/predict`，只给本地 benchmark 用；
- 服务器配置 dashboard 绑 `0.0.0.0:8765`，建议通过 SSH 隧道访问：

```bash
ssh -L 8765:127.0.0.1:8765 user@your-server
```

Dashboard 显示：

- `policy_top1`、`policy_nll`、`policy_entropy`；
- `value_mae`、`value_rmse`、`score_mae`；
- `rank_acc`、`identity_acc`；
- `strength.win_rate`、`top2_rate`、`avg_rank`、`avg_score_diff`、`model_errors`；
- 当前 step、LR、best score、verify 时间、停止原因。

如果不想开放端口，使用 `training/configs/train.server.cli.json`：

```bash
python -m training.a3_ai.train \
  --config training/configs/train.server.cli.json
```

该配置关闭 dashboard（`dashboard.enabled=false`）和 strength benchmark（`benchmark.strength_enabled=false`），只在本终端输出：

- 每 `log_every` 步：loss / policy / value / LR / RSS；
- 每 `verify_interval` 步：完整 holdout 指标；
- 结束/早停/信号中断：`summary.json`；
- 异常：`status=error` summary + `[train] ERROR`；
- `SIGINT/SIGTERM`：当前 step 后停止，`stop_reason=signal_2/15`；
- 其他 `stop_reason`：`max_steps`、`target_metric_reached`、`verify_patience_exhausted`、`error_<Exception>`。

### 13.3 Benchmark 指标

离线 holdout：

- 策略 top-1 / NLL / entropy；
- 价值 MAE/RMSE；
- 得分差 MAE；
- 名次准确率；
- ♠A/♠3 归属准确率；
- 按 `play/return/pick/reveal` 分阶段统计。

强度 benchmark（`training/bridge/benchmark.ts`）：

- 模型占一个座位，其余座位用启发式 `AiPlayer`；
- 每个 game 轮换模型座位；
- 通过 `model_server` 本地推理，不读取隐藏手牌；
- 输出 win rate、top2 rate、平均名次、平均分差、模型错误数。

### 13.4 服务器迁移命令

```bash
cd /opt/a3cards

# 环境检查
bash training/scripts/check_server_env.sh

# Python 依赖
python3 -m pip install -r training/requirements.txt

# 生成自博弈数据
npm run selfplay -- \
  --matches 20 --target 5 --max-rounds 8 --max-samples 5000 \
  --out training/data/selfplay.jsonl

# 启动长训练（tmux/screen/systemd 里跑）
bash training/scripts/run_server_train.sh
# 或
python3 -m training.a3_ai.train --config training/configs/train.server.json

# 纯命令行、不开放端口
python3 -m training.a3_ai.train \
  --config training/configs/train.server.cli.json
```

如果 `tmux new -s a3train` 立即显示 `[exited]`，先检查：

```bash
echo "$TMUX"   # 非空表示已经在 tmux 内，不要嵌套
tmux ls
tmux new-session -d -s a3train
tmux attach -t a3train
```

不想用 tmux 时，直接在当前 SSH 终端跑 `train.server.cli.json`。

产物：

```text
training/runs/<run_name>-<timestamp>/
  config.json
  metrics.jsonl
  best.pt
  last.pt
  summary.json
```

`training/data/` 与 `training/runs/` 已被 `training/.gitignore` 忽略。

### 13.5 已完成的端到端冒烟

```bash
python -m training.a3_ai.train --config training/configs/smoke.json
```

实际结果：

```text
[train] samples train=168 holdout=42
[dashboard] http://127.0.0.1:8775/
[model-server] http://127.0.0.1:8776/predict
[verify] step=1 policy_top1=0.4048 best=0.4048 win_rate=0.000
[verify] step=2 policy_top1=0.1429 best=0.4048 win_rate=0.000
[verify] step=3 policy_top1=0.0952 best=0.4048 win_rate=0.000
[verify] reduce lr to 1.00e-04
[train] finished status=completed reason=max_steps steps=3
```

验证：

- dashboard `/metrics.json` 可读取；
- model server `/predict` 可被 TS benchmark 调用；
- strength benchmark 返回 `model_errors=0`；
- verify patience 在第 3 步触发 LR reduce；
- `python -m unittest discover -s training/tests -t . -v`：20 个测试通过（含动作数上限与单实例锁测试）；
- `npx tsc -p training/bridge/tsconfig.json --noEmit`：通过。

### 13.6 小内存服务器

如果训练进程在第一步左右被 `killed`，通常是云主机内存/cgroup 限制导致 OOM：

```bash
free -h
dmesg -T | tail -50
journalctl -k --since "15 min ago" | tail -50
cat /sys/fs/cgroup/memory.max 2>/dev/null
cat /sys/fs/cgroup/memory.events 2>/dev/null
```

使用低内存配置：

```bash
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MALLOC_ARENA_MAX=2

python -m training.a3_ai.train \
  --config training/configs/train.server.lowmem.json
```

该配置使用 `d_model=128`、2 层 Transformer、`batch_size=8`、最多 2500 条样本、8 局 strength benchmark。

如果仍然被 `killed`，先用极小配置定位：

```bash
python -m training.a3_ai.train \
  --config training/configs/train.server.tiny.json
```

该配置 `d_model=64 / 1 层 / batch=1 / 200 样本 / 20 步`。若 tiny 仍被杀，测 PyTorch 导入内存：

```bash
python - <<'PY'
import resource, torch
print("torch", torch.__version__, "threads", torch.get_num_threads())
print("maxrss_mb", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
PY
```

并检查 `free -h`、`/sys/fs/cgroup/memory.max`、`memory.events` 和 `dmesg`。如果 cgroup 只有 512M/1G，PyTorch 本身可能就接近上限，需要 swap 或更大内存实例。

2G 机器上还要注意 `eval_batch_size`。holdout benchmark 在 play 阶段动作数很多时会放大内存；它现在独立于训练 batch：

```json
"batch_size": 8,
"eval_batch_size": 8,
"max_samples": 2000
```

日志里的 `loaded samples=2500` 表示 `max_samples` 仍然没生效，需要检查配置文件并确认加载了 2000 条。仍然 OOM 时把 `eval_batch_size` 降到 2、`max_samples` 降到 500。

### 13.7 评估训练效果

每次 run 目录包含：

```text
config.json      本次训练配置（评估时用它复现 holdout）
metrics.jsonl    每步/每次 verify 记录
best.pt          按 verify_metric 选出的最佳 checkpoint
last.pt          最后一次 verify 的 checkpoint
summary.json     最终指标和 stop_reason
```

离线评估：

```bash
RUN=training/runs/a3-ai-server-cli-20261114-233631

python -m training.a3_ai.evaluate \
  --checkpoint "$RUN/best.pt" \
  --config "$RUN/config.json" \
  --skip-strength
```

模型 vs 启发式强度 benchmark：

```bash
python -m training.a3_ai.evaluate \
  --checkpoint "$RUN/best.pt" \
  --config "$RUN/config.json" \
  --strength-games 20 \
  --model-port 8776
```

对比 `last.pt`：

```bash
python -m training.a3_ai.evaluate \
  --checkpoint "$RUN/last.pt" \
  --config "$RUN/config.json" \
  --strength-games 20 \
  --model-port 8776
```

注意：

- `policy_top1` 只衡量与启发式目标的一致率，不等于真实强度；
- `value_mae`、`rank_acc`、`identity_acc` 衡量价值/信念学习；
- `strength.win_rate`、`top2_rate`、`avg_rank`、`avg_score_diff` 才是实际对局强度；
- 评估必须使用 run 目录里的 `config.json`，否则 holdout split 不一致。

---

## 14. 奖励驱动损失与本地训练

### 14.1 新增奖励标签

自博弈 JSONL 现在额外包含：

```text
round_reward  本局实际排名收益 = scoreRound(delta[seat]) / 4，[0, 1]
step_reward   一步局势变化收益 = clamp((positionValue(after) - positionValue(before)) * 4, -1, 1)
```

- `round_reward` 是真实的局末计分，直接反映本局排名收益；
- `step_reward` 是启发式局面价值的一步变化，作为密集 shaping reward；
- `positionValue` 使用自己/队伍余牌、控制牌、手牌结构、对手最少余牌、已出完人数，不读取隐藏手牌。

对应 TS：`training/bridge/reward.ts`；生成数据时必须重新跑 `npm run selfplay`。

### 14.2 模型头与损失

新增：

```text
round_reward_head -> sigmoid，预测 [0, 1] 的本局排名收益
step_reward_head  -> tanh，预测 [-1, 1] 的一步局势收益
```

损失为配置化线性组合：

\[
L = w_p L_{policy} + w_v L_{value} + w_s L_{score}
  + w_{round} L_{round} + w_{step} L_{step}
  + w_r L_{rank} + w_b L_{belief}
  - w_e H(\pi) + \lambda \|\theta\|^2
\]

`training/configs/train.local.json` 的主权重：

```json
"loss": {
  "policy": 0.5,
  "value": 0.3,
  "score": 0.2,
  "rank": 0.2,
  "round_reward": 1.5,
  "step_reward": 2.0,
  "belief": 0.05,
  "hand_owner": 0.0,
  "reveal": 0.1,
  "entropy": 0.01
}
```

即本局排名收益和一步局势收益为主目标，策略模仿降为辅助。

### 14.3 本机训练环境

本机检测：

```text
CPU: Intel i7-14650HX, 16C/24T
RAM: 16GB
GPU: NVIDIA RTX 4060 Laptop, 8GB, CUDA UMD 13.4
Python: 3.12.5
```

安装 CUDA 13 PyTorch：

```powershell
python -m pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.14.1+cu130
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

本机配置：`training/configs/train.local.json`

```text
d_model=256, 6 层, 8 头, FFN=1024
batch_size=32, eval_batch_size=16
max_samples=4000, max_steps=10000
AMP/TF32 开启
verify_metric=strength.win_rate, verify_interval=200
dashboard=8765, model_server=8766
```

启动：

```powershell
cd D:\A3Cards

npm run selfplay -- --matches 20 --target 5 --max-rounds 8 --max-samples 5000 --out training/data/selfplay.jsonl

python -m training.a3_ai.train --config training/configs/train.local.json
```

如果 8GB 显存不足：

```json
"batch_size": 16,
"eval_batch_size": 8
```

再不足则把 `d_model` 降到 192、层数降到 4，或关闭 AMP 对比稳定性。

### 14.4 首个可用 checkpoint（2026-12-31）

2026-11-15 的三次本机训练（`training/runs/a3-ai-local-20261115-*`）全部 CUDA OOM，
没有产出任何 checkpoint。排查结论与修复：

- 报错里 `17179869184.00 GiB` 这类数字是 Windows 驱动上报溢出后的错误值；
  真实情况是训练启动时显存已被其他进程占满（`0 bytes is free`）。
- 显存峰值的可控来源是合法动作数：`collate` 按批内最大动作数填充，`return`
  阶段的合法动作是组合爆炸的（实测单个样本有 167,960 个合法动作）。

修复内容（`training/a3_ai/runtime.py`、`selfplay_data.py`、`train_loop.py`）：

1. 启动前用 `torch.cuda.mem_get_info()` 预检空闲显存，不足直接退出；
2. `training/runs/.train.lock` 单实例锁，避免多个 run 叠加占显存；
3. `training.max_actions` 在加载阶段截断超长动作列表（策略目标动作永远保留）；
4. 按动作数分桶采样，避免离群样本撑大整批；
5. 每步与每次 verify 记录 `cuda_alloc_mb` / `cuda_reserved_mb` / `cuda_max_alloc_mb`。

产出的首个 checkpoint：

```text
training/runs/a3-ai-first-20261231-193111/
  best.pt / last.pt / config.json / metrics.jsonl / summary.json
```

结果：

```text
[verify] step=50  policy_top1=0.6338
[verify] step=100 policy_top1=0.6613
[verify] step=150 policy_top1=0.6763   <- best.pt（该数字受补齐列 argmax 问题影响，见 14.5）
[verify] step=200 policy_top1=0.6675
cuda_max_alloc_mb ≈ 96MB（8GB 卡）
```

评估（用 run 目录里的 `config.json`，保证 holdout split 一致）：

```text
policy_top1=0.6888  policy_nll=0.8389  value_mae=0.8816
rank_acc=0.3275  identity_acc=0.3163
```

注意：上面的 `policy_top1` 用的是修正后的掩码 argmax。原来的实现直接对
`logits` 取 argmax，而批次会按批内最大动作数补齐，非法（补齐）列同样带 logits，
会被误选成预测结果，使 `policy_top1` 随批次组成与排序在 0.14~0.68 之间漂移。
修正后该指标与批次组成无关。

命令：

```bash
python -m training.a3_ai.train --config training/configs/smoke.local.first.json
python -m training.a3_ai.train --config training/configs/train.local.first.json
python -m training.a3_ai.evaluate --checkpoint <run>/best.pt --config <run>/config.json --skip-strength
```

### 14.5 强度对比结论：当前模型弱于启发式（2026-12-31）

用同种子、同座位轮换的配对实验，把训练出的模型和“已被线上采用的简单启发式
`AiPlayer`”放在同一张桌子上对打（`training/bridge/heuristicBaseline.ts` 生成对照组，
`training/scripts/compare_strength.py` 做配对统计）。

累计 800 局（150/777/11-55 三批并集）：

```text
                              model    baseline   delta
win_rate                    0.2587       0.3200   -0.0612
（全启发式基线实测水平；2v2 计分下同队可并列第一，"随机水平 0.25"不成立）

配对名次：模型胜 216 / 平 321 / 基线胜 263
符号检验：n=479, k=216, 双尾 p=0.0355
配对 Bootstrap 95% CI（胜率差）：[-0.0988, -0.0225]
```

结论：**置信区间不含 0，模型显著弱于启发式基线**。这里的对照组是**全启发式
基线的实测胜率 0.32**，不是理论随机水平。

分批结果也说明单批结论不可靠：

```text
seed 150, 40 局    model 0.425 / baseline 0.250   （看着模型强，p=0.19，不显著）
seed 777, 160 局   model 0.250 / baseline 0.300
seeds 11-55, 600 局 model 0.250 / baseline 0.330
```

> 口径说明：早期文档里的 `[-0.1062, -0.0175]` 是**非配对** bootstrap，
> 与本节的**配对**区间口径不一致，已作废；当前以 `[-0.0988, -0.0225]` 为准。

原因分析：

1. **策略目标就是启发式本身**。`training/bridge/selfplay.ts` 导出的是启发式选择的
   one-hot，模型只是在用 2.9M 参数拟合启发式，本身没有任何超越启发式的信号；
   `policy_top1=0.6888` 意味着它有约 31% 的决策与启发式不同，这部分偏离只会引入噪声。
2. **训练规模不足**。200 步、4000 条样本、`d_model=192/4 层`，还没训练到收敛。
3. **推理延迟曾经不可接受**。合法动作数直接决定耗时。把 `collate` 向量化之后
   （原先每个动作一次 torch 标量赋值，167,960 个动作要 13.2 秒），
   单个决策的总耗时（特征构造 + 分块前向 + softmax）：

   ```text
   actions      p50        p95     peak_gpu_mb
         4     4.9ms      6.6ms           30.9
       256     4.7ms      6.6ms           32.0
      1024     8.4ms     10.5ms           36.7
     16796    28.8ms     33.5ms           60.7
    167960   223.6ms    237.3ms          135.9
   ```

   但端到端 HTTP 仍有 2.3 秒，瓶颈已经**不在模型**，而在传输：
   请求 JSON 25.30 MiB（每个动作带 25 维特征），响应 policy 3.69 MiB。
   贡牌阶段耗时分解：

   ```text
   client json.loads       =  614 ms   ← 客户端，发生在请求之前
   --- 以下都在 HTTP 往返之内 ---
   server observation parse =  901 ms
   server collate          =  335 ms
   model forward chunked   =  423 ms
   response json encode    =  113 ms
   HTTP 传输开销            =  493 ms
   ------------------------------------
   HTTP 往返合计            = 2264 ms
   ```

   要接入实时对局，还得按这个顺序继续优化：
   ① 客户端只传动作类型+牌 id，动作特征在 Python 侧算（砍掉大部分 25.30 MiB）；
   ② 响应只回 top-k 动作而不是完整 policy；
   ③ 根本上限制贡牌阶段的合法动作枚举。

因此当前 checkpoint **不具备替换线上启发式 AI 的条件**，游戏内仍应使用 `AiPlayer`。

下一步优先级建议：

1. 压缩贡牌阶段的 wire format（见上），把单次决策压到 100ms 以内；
2. 用 PIMC/IS-MCTS 访问分布替换 one-hot 目标，让模型有超越启发式的信号（M1/M2）；
3. 训练规模拉到收敛后再评估，强度评估必须用 ≥600 局并报告置信区间。

复现命令：

```bash
python training/scripts/serve_model.py \
    --checkpoint training/runs/a3-ai-first-20261231-193111/best.pt --port 8777

python training/scripts/compare_strength.py \
    --model-url http://127.0.0.1:8777/predict \
    --games 40 --target 5 --max-rounds 4 --seeds 150 \
    --out training/strength/seed150.json

python training/scripts/compare_strength.py \
    --model-url http://127.0.0.1:8777/predict \
    --games 160 --target 5 --max-rounds 4 --seeds 777 \
    --out training/strength/seed777.json

python training/scripts/compare_strength.py \
    --model-url http://127.0.0.1:8777/predict \
    --games 120 --target 5 --max-rounds 4 --seeds 11,22,33,44,55 \
    --out training/strength/seeds11-55.json

python training/scripts/summarize_strength_runs.py \
    --runs training/strength/seed150.json training/strength/seed777.json training/strength/seeds11-55.json
```

注意：`policy_top1` 只表示与启发式 one-hot 目标的一致率，不代表强度；
强度只看 `strength.win_rate`，且必须配合对照组和置信区间。


