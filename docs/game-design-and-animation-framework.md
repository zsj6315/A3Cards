# A3 游戏设计与动画框架

> 本文档描述当前代码的实际结构、状态流转和动画实现，不包含后续未落地的模型训练方案。
> 规则细节以 `docs/A3-rules.md` 为基准；当规则与本文冲突时，以当前代码和本文的“当前实现”说明为准。

---

## 1. 技术栈与总览

- 前端：React 19（react-dom）、TypeScript、Vite。
- 卡牌渲染：`card-motion`，统一 `MotionCard`，手牌/桌面/贡牌堆/飞牌均为同一套 80px 卡面。
- 规则引擎：`src/game` 下的纯函数模块，不依赖 React/DOM/计时器。
- AI：`src/ai/AiPlayer.ts` 的独立 `AiPlayer` 类，每个电脑座位一个实例；只读规则状态，不反向修改规则。
- 测试：Vitest，当前 9 个测试文件、97 个测试。
- 动画：DOM FLIP + Web Animations + CSS keyframes + 固定定位 FlightLayer。

```
src/
  game/            规则引擎（cards / combos / round / scoring / tribute / game / legal / rng）
  ai/              AiPlayer + 测试
  ui/              ActiveHand / SeatPanel / TableCenter / TributePile / FlightLayer / ResultPanel / shared / playOrder
  App.tsx          游戏编排、回合初始化、AI 调度、计时器、飞行层、公告
  styles.css       布局、卡牌、动画 keyframes
docs/
  A3-rules.md      原始规则说明
  4p-card-game-state-machine.md   早期状态机设计参考
  game-design-and-animation-framework.md   本文
```

---

## 2. 分层原则

1. **规则层严格独立**：`src/game` 不 import `src/ai`，不读 DOM，不启动计时器；所有操作通过 `applyGameAction` 纯状态转移完成。
2. **AI 层独立**：AI 通过 `AiPlayer` 实例读取 `GameState`，返回动作；规则不感知 AI 的策略。
3. **UI 只编排**：`App` 负责发牌/确认/贡牌/回牌/领回的展示顺序、动画和计时；出牌合法性、贡牌取消、回牌数量等仍由规则层判断。
4. **同一张牌只做平移/翻转**：桌面牌、手牌、贡牌堆、飞牌统一 80px 卡面，尽量不缩放、不重建视觉实体。

---

## 3. 规则层设计

### 3.1 数据模型

核心类型：

```ts
type Seat = 0 | 1 | 2 | 3;
type GamePhase = 'lobby' | 'returning' | 'picking' | 'playing' | 'roundOver' | 'matchOver';

interface GameState {
  phase: GamePhase;
  target: number;
  scores: number[];
  roundNumber: number;
  seed: number;
  round: RoundState | null;
  previousResult: RoundResult | null;
  inter: InterRoundState | null;
  history: RoundResult[];
  standings: Standing[] | null;
  lastTribute: {
    plan: TributePlan;
    given: Record<number, Card[]>;
    received: Record<number, Card[]>;
  } | null;
}
```

- `RoundState`：四名玩家手牌、座位、队伍/独食、当前 `turn`、`trick`、`history`、`finishOrder`。
- `InterRoundState`：贡牌计划、待回牌数量、回牌池、领回顺序。
- `lastTribute`：本局实际贡出的牌和收到的牌，用于动画和取消贡牌时恢复手牌。

### 3.2 回合流程

```mermaid
stateDiagram-v2
    [*] --> Lobby
    Lobby --> Returning: START_ROUND 且有贡牌
    Lobby --> Playing: START_ROUND 且无贡牌
    Returning --> Picking: 所有赢家回牌完成
    Picking --> Playing: 领回完成
    Playing --> RoundOver: 一队出完
    RoundOver --> Returning: 下一局开始且上一局有贡牌
    RoundOver --> Playing: 下一局开始且本局开局公布/无贡牌
    RoundOver --> MatchOver: 达到目标分
    MatchOver --> [*]
```

- 发牌：52 张，每人 13 张。
- 队伍：♠A、♠3 的持有者同队；若同一人持有两张则为 1v3“独食”。
- 首出：♦4 持有者领牌，第一手必须包含 ♦4。
- 跟牌：必须同张数且不小于上一手；五张内部按“顺子 < 同花 < 一铺 < 炸弹 < 同花顺”比较。
- 过牌：能压也可以过；一圈无人接后最后出牌者重新领牌。
- 出完：队伍全部出完时本局结束，记录名次并计分。

### 3.3 贡牌与回牌

贡牌由**上一局结果**决定：

| 上一局结果 | 下一局每名输家贡牌数 X |
| --- | --- |
| 2v2 名次 1,2 | 2 |
| 2v2 名次 1,3 | 1 |
| 2v2 名次 1,4 | 0（无贡牌） |
| 独食第 1，未公布/公布 | 对方每人 2 / 3 |
| 独食第 2，未公布/公布 | 对方每人 1 / 2 |
| 独食第 3，未公布/公布 | 独食自己 3 / 6 |
| 独食第 4，未公布/公布 | 独食自己 6 / 9 |

当前实现：

- `planTribute(previousResult)` 生成下一局计划；若上一局独食**已公布**，使用括号内的公布值（`result.revealed`）。
- `applyTribute` 在 `START_ROUND` 时直接修改下一局手牌，并把 `given` / `received` 记录到 `lastTribute`。
- 贡牌池按单牌全序排序（10 及以下也看花色），赢家按名次从高到低领取：
  - `X >= 2`：每次取池中最大 + 最小各一张；只剩一张则取一张。
  - `X = 1`：每次取最大一张。
  - 循环直到池空。
- 收到贡牌的玩家各回 Y 张（Y = 自己收到的数量），回牌不能是 ♦4/♠A/♠3。
- 回牌完成后，上一局输家按自己贡牌中最大牌降序依次领回，直到各自拿回与贡出数量相同。

### 3.4 独食公布与“本局取消贡牌”

这是当前最容易混淆的一条，按以下规则实现：

1. **上一局结果影响下一局贡牌**：上一局产生贡牌计划时，本局开局正常进入 `returning/picking`。
2. **本局开局公布**：独食在**确认手牌阶段**（发牌结束到所有人确认/超时之前）公布，则本局取消由上一局结果带来的贡牌。
3. 等价判定：**本局有贡牌/回牌阶段 ⇔ 上一局结果产生了贡牌计划，且本局开局无人公布。**

当前代码的落地方式（版本 B：Confirm 内公布）：

- 单机和在线共用同一个确认阶段：人类确认手牌窗口 10 秒，AI 在 800ms 后自动确认；独食玩家在 `confirm` 期间可点“公布独食”，没有独立的 `reveal` 阶段，也没有“不公布，继续”按钮。
- AI 独食在进入 `confirm` 后 300ms 由 `AiPlayer.shouldRevealSolo` 决定是否公布。
- 公布动作走 `REVEAL`；服务端只接受 `setup.phase === 'confirm'` 的公布，setup 结束后（贡牌/回牌/出牌阶段）一律拒绝。引擎同时只允许在**尚未发生任何 RETURN/PICK**、且贡牌尚未完成时公布。
- 公布后会把 `lastTribute.received` 从赢家手牌移除、把 `lastTribute.given` 还给输家，清空 `inter`，把阶段改为 `playing`，并清空 `lastTribute`；setup 随后直接跳过 give/distribute/receive。
- 本局公布后的**本局结果**仍会影响下一局；下一局按公布后的独食值计算。
- 公布时中央公告 1 秒：`{玩家名} 公布独食：本局取消贡牌`。

### 3.5 计分

- 每局按名次计分；2v2 与独食使用不同分值表。
- 达到 `target` 后进入 `matchOver`，按累计分排序。
- 计分/排名在 `scoring.ts`，不参与动画。

---

## 4. AI 设计

### 4.1 每座位一个实例

`src/ai/AiPlayer.ts`：

```ts
const aiPlayers = useMemo(
  () => ([1, 2, 3] as const).map((seat) => new AiPlayer(seat)),
  [],
);
const humanPolicy = useMemo(() => new AiPlayer(HUMAN_SEAT), []);
```

- 每个 AI 实例持有自己的座位。
- 对外方法：`choosePlay` / `chooseReturn` / `choosePick` / `chooseAction` / `shouldRevealSolo`。
- 内部策略函数不导出，规则层完全不知道 AI 的存在。

### 4.2 信息边界

AI 只使用：

- 自己的手牌；
- 已打出的牌；
- 独食是否公布；
- 各家余牌数；
- 当前牌、过牌数、轮次、回牌池等公开信息。

**不使用**：其他玩家隐藏手牌、引擎的隐藏队伍分组。

`publicTeams` 通过自己的身份牌、已打出的身份牌和公布状态推断队伍；未确定的座位按“未知”处理，不强行当队友或对手。

### 4.3 当前启发式

- 手牌结构分：对子/三张/炸弹、潜在顺子/同花、2/3 控制牌加分，散牌扣分。
- 领牌：能走完直接走；否则选让剩余手牌更整齐的牌，保留 2/3/炸弹。
- 跟牌：优先最小可压；对手/未知身份能压就压；已确认队友时，只有队友快出完、出了强牌，或自己只能用控制牌/拆结构去接时才让牌；否则用便宜牌接管。
- 回牌：回结构价值最低的牌，不拆对子/三张/炸弹，保留 2/3。
- 领回：优先补结构，平手拿最大。
- 公布独食：按自己手牌强度判断（结构分和控制牌），不是永远公布。

### 4.4 规则与 AI 的边界

- `src/game/legal.ts` 的 `hasLegalPlay` 是**纯规则**，用于 UI 的“要不起”判断。
- `AiPlayer` 的“过牌”是策略选择，不影响规则上的可出牌性。
- UI 的提示按钮使用 `humanPolicy.choosePlay`，不参与规则校验。

---

## 5. UI 编排

`App.tsx` 是唯一编排层：

- 持有 `game`、`setup`、`selected`、`returnDrafts`、`returnReady`、`handInsert`、`flights`、`playSources`、`announcement`、`resultReady` 等状态。
- `dispatch` 调用 `applyGameAction` 后，对 `PLAY` 记录来源点，对 `RETURN/PICK` 创建飞牌。
- 每个小局开始调用 `beginSetup`：从 `lastTribute` 还原贡牌前手牌，执行发牌动画，进入确认阶段。
- AI 行动：`aiPlayers` 找对应座位实例；`returning` 阶段由批量回牌 effect 处理。
- 人类超时：20 秒动作超时，5 秒纯确认超时（手牌确认为 10 秒，独食在确认阶段内公布），由 `humanPolicy` 自动决定。
- 公告/倒计时/结算延迟都在 App 层，不进入规则引擎。

主要组件职责：

| 组件 | 职责 |
| --- | --- |
| `ActiveHand` | 手牌、选牌、排序、拖动排序、拖动选择、提示、回牌、确认按钮、手牌上方贡牌 |
| `SeatPanel` | 电脑座位、牌背/翻开手牌、身份、余牌数、贡牌、确认标签 |
| `TableCenter` | 中央出牌、出牌动画、回牌池、贡牌堆、领回 |
| `TributePile` | 中央贡牌堆的加入/移除 FLIP |
| `FlightLayer` | 全局固定飞牌层 |
| `ResultPanel` | 小局/整场结算 |
| `shared.ts` | 座位/身份/排序/位置/当前行动者等纯 UI 工具 |

### 5.1 布局

- 牌桌全宽，左右两家的座位贴近屏幕左右边缘，对家居中靠上。
- 人类手牌区最大宽度 1200px，居中并贴底；手牌区隐藏滚动条。
- 人类收到的贡牌显示在手牌上方。
- 电脑收到的贡牌用绝对定位靠向牌桌中间：
  - 对家：手牌下方；
  - 左侧（上家）：手牌右方；
  - 右侧：手牌左方。
- 这些贡牌不参与座位布局，避免撑宽/撑高手牌区造成抖动或滚动条。
- 小局结束时，未出完的电脑手牌在座位原位翻开，使用与正常手牌一致的 80px 大牌；人类手牌在底部保留并按数字排序展示。

---

## 6. 动画框架

### 6.1 原则

1. **卡牌统一 80px**：手牌、桌面、贡牌、接收牌、飞牌全部使用 `MotionCard width={80}`。
2. **平移优先**：飞牌、手牌 FLIP、贡牌堆 FLIP 都只改 `transform: translate`；不使用布局重排造成的瞬移。
3. **目标先占位、后显示**：分配到各家的贡牌先以隐藏节点占位（`.pending`），飞牌到达后再显示，避免“先出现再飞”的抖动。
4. **同一实体不重建**：能在 DOM 内 FLIP 的（手牌、贡牌堆、牌背数量）不通过重新挂载实现。
5. **飞牌层固定定位**：跨区域（手牌→桌面→回牌池）的运动用 `.flight-layer`，避免被父级 `overflow/z-index` 裁切。

### 6.2 动画分层

| 层 | z-index | 用途 |
| --- | --- | --- |
| `.flight-layer` | 120 | 发牌、回牌、领回、贡牌分配等跨区域飞行 |
| `.table-announcement` | 200 | 独食公布中央公告 |
| 中央桌面/座位 | 2 | 出牌、贡牌堆、回牌池 |
| 手牌区 | 1 | 手牌、手牌上方贡牌 |
| 拖动中的手牌 | 1000 | 排序拖动时置顶 |

### 6.3 开局动画状态机

`setup.phase`：

```mermaid
stateDiagram-v2
    [*] --> Deal
    Deal --> Confirm: 52 张发完
    Confirm --> Give: 全员确认、有贡牌且未公布独食
    Confirm --> Playing: 全员确认、无贡牌或独食已公布
    Give --> Distribute: 所有贡牌确认完成
    Distribute --> Receive: 自动按领取者逐组分配完成
    Receive --> Playing: 所有人确认收牌
```

#### Deal

- 52 张牌按 `seat = i % 4` 从牌堆飞向四个座位。
- 每张间隔 100ms，飞行 420ms，带 ±360° 旋转。
- 人类手牌保持背面；发完后进入 Confirm。
- 发完后触发“集体下移出屏 → 屏幕外翻面并排序 → 从下方升回”。
- 自己的身份标签在发牌升回和排序完成后才显示。

#### Confirm

- AI 800ms 后自动确认；人类最多 10 秒。
- 人类按钮：`确认手牌`；独食玩家在同一阶段可点 `公布独食`。
- AI 独食在进入 Confirm 后 300ms 由 `shouldRevealSolo` 决定；人类不公布则视为继续。
- 所有人确认且发牌展开完成后进入 Give；如果本局无贡牌或独食已公布，直接进入 Playing。
- 不再有独立 Reveal 阶段；服务端只接受 Confirm 阶段的 `REVEAL`，贡牌/回牌/出牌阶段拒绝。

#### Give

- 人类被贡的牌自动选中并抬起。
- 每个贡牌者依次确认；AI 900ms 自动确认，人类 5 秒超时确认。
- 确认后牌从手牌/牌背飞向中央贡牌堆（`TributePile`）。
- `TributePile` 对已有牌做 FLIP 让位，对新牌从来源点平移入场。

#### Distribute

- 所有贡牌收齐后自动分配，不再额外确认。
- 按领取者分组，每组间隔 360ms：
  - 从贡牌堆当前位置飞到领取者的“手牌旁边”占位节点，飞行 300ms。
  - 该组到达后 300ms 显示（`.pending` 移除）。
  - 贡牌堆移除该组牌，剩余牌自动回中（FLIP）。
- 全部组完成后 450ms 进入 Receive。

#### Receive

- AI 700ms 自动确认；人类 5 秒确认。
- 人类按钮：`确认收牌`。
- 确认后所有已接收牌飞向各自手牌（人类→手牌区，AI→座位），占位牌立即隐藏。
- 飞牌 320ms 结束后，人类收到的牌才插入手牌尾部，并执行一次排序动画（`handInsert`）；AI 座位数量同样在飞牌结束后更新。
- 自己的身份显示在发牌展开和排序完成后才出现，避免在手牌尚未稳定时提前显示。

### 6.4 发牌后的翻开

三段式：

1. **下移** 280ms：`.hand.deal-sink`，整手牌向下移出屏幕并淡出。
2. **屏幕外翻面并排序**：手牌处于隐藏状态时切换正面，`setManual(false)`，按当前排序方式排好。
3. **升回** 420ms：`.hand.deal-rise`，整手牌从下方升回并淡入。

总时长约 860ms；发牌阶段显示背面，翻面发生在屏幕外，升回时已经是正面且已排好序。实现上 `dealReveal` 状态依次为 `sink/hidden/rise`。

### 6.5 出牌与身份牌

- 出牌来源：人类 `.hand-card` 位置；AI 取 `.mini-back` 中间位置。
- `TableCenter` 的 `playRef` 使用 `playSources` 把桌面牌从来源点平移到最终位置（300ms）。
- 同时 CSS `.play-from-*` 提供 0.28s 的入场辅助。
- 若打出的牌包含 ♠A/♠3：
  - 出牌动画结束后（延迟 0.32s），对应牌加 `identity-play` 类。
  - `identity-gold` 动画持续 1 秒：金色描边 + 左右抖动。
  - 一张或两张身份牌同时提示。

### 6.6 手牌动画

- **手牌重排 FLIP**：`handKey` 变化时，对仍存在的牌做 240ms 位移过渡；新牌直接出现在目标位置。
- **排序动画**：
  - `数字` / `花色` 按钮触发 `sorting-in`（收拢）→ 更新顺序 → `sorting-out`（展开）。
  - 手动拖动排序使用 `flipRects` + `flipTick` 的 FLIP。
- **拖动排序模式**：
  - 按钮切换 `select/reorder`。
  - reorder 模式下按指针 X 计算落点，插入位置排除被拖牌本身；松手后写入手动顺序并保持在落点。
  - 被拖牌 `z-index: 1000`，预览位移 + 1.04 缩放。
- **拖动选择**：
  - 以按下时的已有选择为基线；拖动经过的一段逐张翻转选中状态。
  - 已选变未选、未选变已选，与单点点击一致。
  - 回牌阶段受 `returnNeed` 上限约束。

### 6.7 小局结束、公告与结算

- 小局结束保留最后一手牌和桌面出牌；3 秒后才显示结算面板。
- 未出完者：
  - 电脑：座位内的大牌正面展示（`seat-open-hand`，80px），按数字优先排序。
  - 人类：手牌区保留，结算时强制按数字优先排序（`showdown`）。
- 结算延迟：`resultReady` 在 `roundOver/matchOver` 后 3000ms 置真。
- 独食公告：中央 `.table-announcement`，1 秒淡入淡出，显示“谁公布”和“本局取消贡牌”。

### 6.8 关键时序

| 动作 | 时长/间隔 |
| --- | --- |
| 发牌单张 | 间隔 100ms，飞行 420ms |
| 发牌结束到确认 | 总时长 5.7s，最后一手结束后约 120ms |
| 发牌翻开 | 下移 280ms + 屏幕外翻面/排序 + 升回 420ms |
| 人类手牌确认 | 10s（独食可在此期间公布） |
| AI 手牌确认 | 800ms |
| AI 独食决定 | 进入 Confirm 后 300ms |
| AI 单个贡牌 | 900ms |
| 人类贡牌确认 | 5s |
| 贡牌分组分配 | 每组 360ms，飞牌 300ms，到达后 300ms 显示 |
| 分配完成到收牌确认 | 450ms |
| AI 收牌确认 | 700ms |
| 人类收牌确认 | 5s |
| 收牌入手 | 飞牌 320ms，结束后再插入/排序 |
| 出牌移动 | 300ms（JS）+ 0.28s（CSS） |
| 身份牌金边抖动 | 1s，延迟 0.32s |
| 手牌 FLIP | 240ms |
| 公告 | 1s |
| 小局结算延迟 | 3s |
| 人类操作超时 | 20s |
| AI 操作间隔 | 1200ms（回牌 900ms） |

### 6.9 DOM 锚点与数据属性

| 属性 | 用途 |
| --- | --- |
| `data-deck` | 发牌牌堆位置 |
| `data-hand` | 人类手牌区域中心/末端 |
| `data-seat={seat}` | 电脑座位中心 |
| `data-card-id` | 手牌卡牌身份 |
| `data-play-card` | 桌面出牌 |
| `data-tribute-card` | 中央贡牌堆 |
| `data-received-card` | 分配给各家的贡牌占位 |
| `data-center` | 桌面中心 |
| `data-pool-card` | 回牌池 |

所有跨区域动画都通过 `pointOf(element)` 取矩形中心，避免硬编码坐标。

---

## 7. 状态机与不变量

规则层不变量（测试覆盖）：

- 每人 13 张，52 张不重复。
- 当前 `turn` 必须是未出完的玩家。
- 出牌必须同张数且不小于上一手；五张按内部牌型比较。
- 一圈过牌后回到最后出牌者，且 `lastPlay = null`。
- 本局有贡牌/回牌阶段当且仅当上一局产生贡牌计划且本局无人开局公布。
- 公布取消贡牌后，所有玩家手牌恢复到贡牌前，且不进入回牌/领回。
- 达到目标分后 `matchOver`，按累计分排序。

UI 不变量：

- 同一张牌不在手牌和桌面同时可见（由规则状态决定）。
- 飞牌层只负责视觉，动画完成不推进规则。
- 拖动排序的落点只依赖被拖牌之外的其他牌位置。
- 所有确认/超时最终都落到规则层的合法动作，不直接改手牌数组。

---

## 8. 扩展点与约束

- **AI 模型**：`AiPlayer` 是策略接口，可替换为本地 ONNX/远程本地推理服务；规则层、`hasLegalPlay`、UI 提示不需要改动。保持“AI 只读公开信息”和“规则不依赖 AI”两条边界。
- **动画扩展**：新增跨区域效果优先用 `FlightLayer` + `data-*` 锚点；区域内重排优先用 FLIP；不要把动画状态写进规则引擎。
- **性能**：五张牌型枚举最大约 `C(22,5) = 26334` 种，AI 每次决策会枚举合法候选；当前规模可接受，后续可做剪枝或缓存。
- **可访问性**：当前未做 `prefers-reduced-motion` 降级；如需可统一在动画入口判断。
- **移动端**：手牌拖动基于 Pointer Events；手牌区隐藏滚动条，使用 `overflow-y: hidden`。
- **规则文档同步**：`docs/A3-rules.md` 是基础规则；本局取消贡牌是当前实现新增的行为，修改规则时需同步本文与测试。

---

## 9. 常用命令

```bash
npm run dev -- --host 127.0.0.1 --port 5180
npm test
npm run typecheck
npm run build
```

当前验证：97 个测试通过，类型检查与生产构建通过。

