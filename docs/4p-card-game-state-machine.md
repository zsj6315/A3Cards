# 4 人「接牌」卡牌游戏：状态机设计

> 目标：4 人轮流出牌、必须用更大的同型牌压过上一手、记录出完顺序。
> 本文只设计**规则与状态机**，表现层（card-motion / GSAP）单独说明如何对接。

---

## 1. 规则假设（先定死，再写状态机）

| 项 | 约定 |
| --- | --- |
| 人数 | 4 人，自由混战（无队友），按出完先后排名 |
| 牌堆 | 推荐单副 **52 张（去掉大小王）**，每人 13 张，无底牌；后续可换 54 张或两副 108 张 |
| 座位 | 固定 `0 → 1 → 2 → 3 → 0` 顺时针 |
| 轮次 | 一人领出，其余按座位顺序依次响应 |
| 响应 | 可以出**同牌型且更大**的牌；也可以 `PASS`（能压也可以不压） |
| 一圈 | 连续 `activeCount - 1` 家 `PASS` 后本轮结束，最后出牌者重新领出 |
| 领出 | 领出者**不允许 PASS**，必须出合法牌型 |
| 出完 | 手牌清空立即记名次，退出轮转；**本轮立即结束**，下一位活跃玩家领出 |
| 结束 | 只剩 1 名活跃玩家时结束，自动补第 4 名 |

几个必须写进文档的取舍：

- **出完即结束本轮**：斗地主里出完就结束整局，这里要排名，所以改成「出完的人退出，本轮作废，下家领出」。这是本设计最重要的一条自定义规则。
- **允许“能压不压”**：否则状态机会变成“必须压”，失去策略性；规则上只禁止“压不上还出”。
- **炸弹/火箭**：见 §6。默认 `bomb`（4 张同点）可压任意非炸牌型，`rocket`（双王）最大。
- **出完的人不再参与**：轮转、PASS 计数、`activeCount` 都要排除已出完的人。

---

## 2. 状态模型

状态机是**纯数据 + 纯函数**，不引用 DOM、GSAP、网络、计时器。

```ts
type Seat = 0 | 1 | 2 | 3;
type CardId = string; // 物理牌的唯一 id，例如 "S-A"、"H-10"；不能只用点数

interface SeatState {
  id: Seat;
  hand: CardId[];                 // 只在本机/服务端保存；对客户端要裁剪
  status: 'active' | 'finished';
  place?: 1 | 2 | 3 | 4;          // 出完时写入
}

interface Trick {
  leader: Seat;                   // 本轮领出者
  lastPlay: Play | null;          // null = 自由领出阶段
  lastPlayer: Seat | null;        // 当前需要被压的人
  passes: number;                 // 自上次出牌以来的连续 PASS 数
}

interface Play {
  player: Seat;
  cards: CardId[];
  combo: Combo;
}

interface GameState {
  version: number;                // 单调递增，用于拒绝过期指令 / 对账
  phase: 'lobby' | 'playing' | 'over';
  seed: string;                   // 洗牌种子，保证可回放
  seats: SeatState[];             // 长度 4，下标即座位
  turn: Seat;                     // 现在该谁
  trick: Trick;
  finishOrder: Seat[];            // 先出完的顺序（人名次 = 下标 + 1）
  history: Play[];                // 出牌记录，可用于回放/复盘
}
```

**为什么 `turn` 和 `trick.lastPlayer` 要分开**

- `turn` 是“下一个该行动的人”，会跳过已出完的人。
- `lastPlayer` 是“当前这一手是谁出的”，一圈 PASS 后要回到他。
- 出完的人可能同时是 `lastPlayer`；此时本轮会被立即重置，所以**不变量**要求：`lastPlay !== null` 时 `lastPlayer` 一定仍是 `active`。

---

## 3. 状态机总览

```mermaid
stateDiagram-v2
    [*] --> Lobby
    Lobby --> FreeLead: START(seed) / 洗牌 + 发牌
    FreeLead --> Following: PLAY（领出，任意合法牌型）
    Following --> Following: PLAY（更大）
    Following --> Following: PASS（未满一圈）
    Following --> FreeLead: 连续 activeCount-1 家 PASS
    Following --> FreeLead: 有人出完，本轮作废
    FreeLead --> FreeLead: 出完且仍有人，下一位活跃者领出
    FreeLead --> Over: 只剩 1 人
    Following --> Over: 只剩 1 人
    Over --> [*]
```

> `FreeLead` / `Following` 是 `Playing` 的两个子状态，用 `trick.lastPlay` 是否为 `null` 推导。

`FreeLead` / `Following` 不是两个独立字段，而是由 `trick.lastPlay` 是否为 `null` 推导出来的**子状态**：

- `trick.lastPlay === null` → 自由领出，只能 `PLAY`，不能 `PASS`。
- `trick.lastPlay !== null` → 跟牌，可以 `PLAY`（更大）或 `PASS`。

这样不用维护两个可能互相矛盾的枚举值。

---

## 4. 转移表

| 当前子状态 | 事件 | 守卫（全部满足才转移） | 下一状态 / 副作用 |
| --- | --- | --- | --- |
| Lobby | `START` | 4 个座位就绪 | `Playing`，洗牌发牌，`turn = 0`，`trick.lastPlay = null` |
| FreeLead | `PLAY` | 是当前 `turn`、牌都在手里、牌型合法 | 移除手牌；未出完 → `Following`；出完 → 记名次 + 下家领出 |
| FreeLead | `PASS` | — | **拒绝**（`leader-must-play`） |
| Following | `PLAY` | 同上 + `beats(combo, lastPlay.combo)` | 移除手牌、`lastPlay/lastPlayer` 更新、`passes = 0`、轮到下一位活跃者 |
| Following | `PLAY`（出完） | 同上 | 记名次；本轮重置，下一位活跃者领出 |
| Following | `PASS` | 是当前 `turn` | `passes + 1`；未满一圈 → 下一位；满一圈 → `lastPlayer` 领出，清空 `lastPlay` |
| Playing | 任意非法指令 | — | **拒绝**，`state` 原样返回，`version` 不变 |
| Playing | 只剩 1 名活跃玩家 | — | `Over`，最后一人 `place = 4` |
| Over | 任意 | — | 拒绝（终态） |

**“满一圈”的判定**

```ts
passes >= activeCount - 1
```

其中 `activeCount` 是**当前**活跃人数。注意这里是 `-1`（除最后出牌者本人），不是 `-2`。

例：4 人局，0 出牌，1、2、3 依次 PASS → `passes = 3 = 4 - 1`，回到 0 领出。
若 2 已出完，活跃 3 人，1 PASS、3 PASS → `passes = 2 = 3 - 1`，回到 0。

> 用 XState 也可以：`lobby / playing.freeLead / playing.following / over` 建成复合状态，守卫放 `guards`，副作用放 `actions`。但**权威状态仍建议用纯 reducer**，XState 只做客户端会话层——否则联机对账、回放和时间旅行都会变复杂。

---

## 5. 核心算法

```ts
function activeCount(seats: SeatState[]): number {
  return seats.filter((s) => s.status === 'active').length;
}

/** 从 from 之后开始，找到下一个仍在局中的座位；必定存在（只剩 1 人时调用方应先判终局）。 */
function nextActive(seats: SeatState[], from: Seat): Seat {
  for (let i = 1; i <= 4; i++) {
    const id = ((from + i) % 4) as Seat;
    if (seats[id].status === 'active') return id;
  }
  throw new Error('no active seat');
}
```

### 5.1 出牌

```ts
function play(state: GameState, player: Seat, cards: CardId[]): Result {
  if (state.phase !== 'playing') return fail(state, 'bad-phase');
  if (state.turn !== player) return fail(state, 'not-your-turn');

  const seat = state.seats[player];
  if (seat.status !== 'active') return fail(state, 'finished');
  if (!isMultisetSubset(cards, seat.hand)) return fail(state, 'not-in-hand');

  const combo = classify(cards);
  if (!combo) return fail(state, 'invalid-combo');
  if (state.trick.lastPlay && !beats(combo, state.trick.lastPlay.combo)) {
    return fail(state, 'too-small');
  }

  const hand = removeCards(seat.hand, cards);
  const finished = hand.length === 0;
  const place = finished ? (state.finishOrder.length + 1) : seat.place;

  const seats = state.seats.map((s) =>
    s.id === player ? { ...s, hand, status: finished ? 'finished' : 'active', place } : s,
  );
  const finishOrder = finished ? [...state.finishOrder, player] : state.finishOrder;
  const action: Play = { player, cards, combo };
  const base = { ...state, version: state.version + 1, seats, finishOrder, history: [...state.history, action] };

  // 只剩一人：终局，补第 4 名
  if (finished && activeCount(seats) === 1) {
    const last = seats.find((s) => s.status === 'active')!;
    return { ok: true, state: { ...base, phase: 'over', turn: last.id,
      seats: seats.map((s) => (s.id === last.id ? { ...s, place: 4 } : s)) } };
  }

  // 出完：本轮作废，下一位活跃者自由领出
  if (finished) {
    const leader = nextActive(seats, player);
    return { ok: true, state: { ...base, turn: leader,
      trick: { leader, lastPlay: null, lastPlayer: null, passes: 0 } } };
  }

  // 正常跟牌/领出
  return { ok: true, state: { ...base, turn: nextActive(seats, player),
    trick: { ...state.trick, lastPlay: action, lastPlayer: player, passes: 0 } } };
}
```

### 5.2 过牌

```ts
function pass(state: GameState, player: Seat): Result {
  if (state.phase !== 'playing') return fail(state, 'bad-phase');
  if (state.turn !== player) return fail(state, 'not-your-turn');
  if (!state.trick.lastPlay) return fail(state, 'leader-must-play');

  const passes = state.trick.passes + 1;
  const active = activeCount(state.seats);

  if (passes >= active - 1) {
    // 一圈无人接：最后出牌者重新领出
    const leader = state.trick.lastPlayer!; // 不变量保证仍是 active
    return { ok: true, state: { ...state, version: state.version + 1, turn: leader,
      trick: { leader, lastPlay: null, lastPlayer: null, passes: 0 } } };
  }

  return { ok: true, state: { ...state, version: state.version + 1,
    turn: nextActive(state.seats, player), trick: { ...state.trick, passes } } };
}
```

### 5.3 入口

```ts
type Command =
  | { type: 'START'; seed: string }
  | { type: 'PLAY'; player: Seat; cards: CardId[]; baseVersion?: number }
  | { type: 'PASS'; player: Seat; baseVersion?: number }
  | { type: 'TIMEOUT'; player: Seat };

type RuleError =
  | 'bad-phase' | 'not-your-turn' | 'finished' | 'not-in-hand'
  | 'invalid-combo' | 'too-small' | 'leader-must-play' | 'stale-command';

type Result =
  | { ok: true; state: GameState }
  | { ok: false; error: RuleError; state: GameState };

const fail = (state: GameState, error: RuleError): Result => ({ ok: false, error, state });

function start(state: GameState, seed: string): Result {
  const deck = shuffle(createDeck(), mulberry32(hash(seed))); // 52 张，每人 13 张
  const seats = state.seats.map((s, i) => ({
    ...s,
    hand: deck.slice(i * 13, i * 13 + 13),
    status: 'active' as const,
    place: undefined,
  }));
  return { ok: true, state: { ...state, version: 1, phase: 'playing', seed, seats,
    turn: 0, trick: { leader: 0, lastPlay: null, lastPlayer: null, passes: 0 },
    finishOrder: [], history: [] } };
}

function reduce(state: GameState, cmd: Command): Result {
  if (cmd.baseVersion !== undefined && cmd.baseVersion !== state.version) {
    return fail(state, 'stale-command');     // 网络乱序/重试保护
  }
  switch (cmd.type) {
    case 'START': return start(state, cmd.seed);
    case 'PLAY':  return play(state, cmd.player, cmd.cards);
    case 'PASS':  return pass(state, cmd.player);
    case 'TIMEOUT':
      if (state.turn !== cmd.player) return fail(state, 'not-your-turn');
      return state.trick.lastPlay
        ? pass(state, cmd.player)                                  // 跟牌阶段自动过
        : play(state, cmd.player, [lowestCard(state.seats[cmd.player].hand)]); // 领出必须出
  }
}
```

---

## 6. 牌型与“必须更大”

### 6.1 牌型

```ts
type ComboKind =
  | 'single' | 'pair' | 'triple'
  | 'triple+1' | 'triple+2'
  | 'straight' | 'pair-straight' | 'airplane'
  | 'bomb' | 'rocket';

interface Combo {
  kind: ComboKind;
  main: number; // 用于比较的主牌点数：3<4<…<K<A<2<小王<大王
  size: number; // 牌张数
  run: number;  // 连张长度（顺子/连对/飞机），非连型为 1
}
```

`classify(cards)` 的要求：

- 输入是**物理牌 id 的多重集合**，先按点数分组再判断形状。
- 顺子：≥ 5 张连续单牌，不含 `2` 和王。
- 连对：≥ 3 对连续对子，不含 `2` 和王。
- 飞机：≥ 2 组连续三张，可带同数量的单张或对子（带牌规则要固定，建议先只做“纯飞机”）。
- 四带二按 `triple+2` 的扩展或独立牌型处理，**不要**当成炸弹。
- 单副牌里同点数最多 4 张，所以炸弹固定为 4 张；两副牌则需要额外定义“5 张以上同点”的炸弹大小。

### 6.2 比较函数

```ts
function beats(a: Combo, b: Combo): boolean {
  if (a.kind === 'rocket') return true;
  if (b.kind === 'rocket') return false;

  if (a.kind === 'bomb' && b.kind !== 'bomb') return true;
  if (b.kind === 'bomb' && a.kind !== 'bomb') return false;

  return a.kind === b.kind
    && a.size === b.size
    && a.run === b.run
    && a.main > b.main;
}
```

关键点：

- **只有同型、同张数、同连张长度才能比大小**；单张不能压对子，5 张顺子不能压 6 张顺子。
- 炸弹/火箭是唯一跨牌型的例外。
- `main` 对 `triple+1` 取三张的点数，带的那张不参与比较。
- 王不能进顺子、连对；`2` 也不能。

---

## 7. 状态机不变量（每次 reduce 后都应成立）

写成断言或测试，任何一条被破坏都说明 reducer 有 bug：

1. `seats.length === 4`，`id` 与下标一致。
2. 所有 `hand` 的并集 + 已打出的牌 + 未发的牌 = 牌堆，且无重复 `CardId`。
3. `phase === 'playing'` 时，`seats[turn].status === 'active'`。
4. `phase === 'playing'` 时，`trick.lastPlay !== null` ⇒ `trick.lastPlayer !== null` 且该座位仍 `active`。
5. `trick.passes < activeCount(seats)`。
6. `finishOrder` 无重复；`place` 与 `finishOrder` 顺序一致。
7. `phase === 'over'` 时，恰好 1 人 `active`（或被补为第 4 名），其余人都有 `place`。
8. 非法指令返回 `ok: false`，且 `state` 与输入**引用相同 / 内容相同**，`version` 不变。

---

## 8. 与 card-motion 对接

规则层输出状态，表现层只负责“把牌动到新位置”，不要把规则写进 DOM 或 GSAP。

### 8.1 牌堆划分

本地热座或单机 AI 局（所有手牌可见）：

```ts
type Pile = 'seat0' | 'seat1' | 'seat2' | 'seat3' | 'table' | 'discard';
```

- 每个座位一个 `fan()` 牌堆，摆在四条边（下方、右侧、上方、左侧）。
- `table` 放当前 `lastPlay` 的牌（`row()`）。
- `discard` 放之前打过的牌（`stack()`），或每个座位一个弃牌堆。

联机（对手手牌不可见）：

- 对手手牌**不要**为每张真实牌建节点，只渲染一个“牌背堆 + 数量徽标”。
- 自己的手牌才注册到 `useCardPiles`，牌堆模型里也只放自己知道的牌。
- 这样既不会剧透，也不会因为占位 id 破坏“稳定数字 id”的约束。

### 8.2 状态 → 动画

```ts
// 状态变化后，比对每张牌的目标牌堆，只对变化的牌调用 move
useEffect(() => {
  for (const card of myCards) {
    const to = pileOfCardInState(card.id, state);
    if (to !== enginePileOf(card.id)) void move(card.id, to);
  }
}, [state.version]);
```

- `move()` 返回的 Promise 只用来编排动画顺序（发牌 → 亮牌 → 结算），**不能**用它决定规则时序。
- 出牌后手牌减少，用 `relayout('hand')` 让扇形重新居中。
- 对手出牌时，先 `move` 到 `table`，再把上一手移到 `discard`；动画队列可以串行，但服务端状态早已前进。
- 出完牌的人：把手牌堆清空并隐藏，座位标“第 N 名”。

### 8.3 交互

- 点击选牌用你自己的 `selected: Set<CardId>`，不要依赖引擎的 `toggle`（它只负责视觉抬升）。
- “出牌”按钮的可用性来自纯函数：`classify(selected) !== null && (!lastPlay || beats(...))`。
- 拖拽出牌可用 `useCardDrag` 的 `resolveDrop` 返回 `'table'`，但**提交前仍要跑一遍 reducer 校验**，不能只信拖拽落点。

---

## 9. 联机、确定性与防作弊

1. **服务端权威**：客户端只发 `{ type: 'PLAY', cards }` 意图；服务端 `reduce` 后广播状态/事件。客户端本地可以做乐观展示，被拒后回滚。
2. **隐藏信息**：广播时按接收者投影，`seats[i].hand` 只给自己的那份，其他人只给 `handCount`。`history` 里也只保留已公开的 `Play`。
3. **确定性**：`START(seed)` 内部用种子洗牌（如 mulberry32），把 `seed` 存进状态；回放 = 同 seed + 同指令序列，结果必须逐字节一致。
4. **版本号**：每条指令带 `baseVersion`，服务端拒绝过期指令；客户端重连时拉全量投影状态。
5. **计时器在状态机之外**：服务端到点生成 `TIMEOUT` 事件；`TIMEOUT` 只是普通指令，`reduce` 仍然纯。
6. **幂等/重试**：同一 `(player, version, commandId)` 重复到达只应用一次。
7. **观战/回放**：消费 `history` + `seed`，不要录制动画。
8. **断线托管**：`LEAVE` 后由简单 AI 代替（领出最小单张，跟牌能压就压最小），或直接自动 PASS。

---

## 10. 测试清单

纯 reducer 的单元测试（不需要浏览器）：

- [ ] 领出阶段 `PASS` 被拒。
- [ ] 非当前玩家、已出完玩家出牌被拒。
- [ ] 出不在手里的牌、重复牌被拒。
- [ ] 每种牌型的 `classify` 正例/反例（含 `2` 和王不能进顺子）。
- [ ] `beats` 的完整矩阵：同型大压小、不同型拒绝、炸弹压普通、火箭压炸弹。
- [ ] 4 人各 PASS 一次后，回到最后出牌者且 `lastPlay === null`。
- [ ] 1 人已出完时，只需 2 家 PASS 就重置（`activeCount - 1`）。
- [ ] 有人出完：名次正确、轮转跳过、本轮重置。
- [ ] 第 3 人出完：`phase = 'over'`，最后一人 `place = 4`。
- [ ] 同一 seed + 同一指令序列重放，状态完全一致。
- [ ] 每条指令后跑一遍 §7 的不变量断言。

---

## 11. 已知边界与后续扩展

- **接风/队友**：当前是自由混战。若要 2v2 斗地主，需要给 `SeatState` 加 `team`，把“个人出完”改成“队伍胜负”，并处理队友手牌不可见与配合规则；核心状态机的骨架不变。
- **必须压的变体**：把 `PASS` 的守卫改成“手里确实没有能压的牌”，需要枚举所有可行组合，成本高，建议只做提示不做强制。
- **两副牌**：同点最多 8 张，需重新定义炸弹（4/5/6/8 张）与火箭（4 张王），`beats` 要加“炸弹张数优先”。
- **分数**：名次分可在 `Over` 时由 `finishOrder` 计算，属于纯函数，不要塞进 `PLAY` 分支。
- **撤销**：多人局不建议直接撤销；用事件日志回放或“本局重开”。
