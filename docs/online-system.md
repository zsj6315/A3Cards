# A3 Cards 联机版：账号、持久化与同步策略

当前版本已经从“本地单机 + 房间大厅”升级为：

- 注册、登录、登出、会话恢复；
- MySQL / SQLite 持久化用户、会话、房间快照和对局结果；
- 4 人联机房间，支持公开/隐私房间、AI 补位、准备、开始；
- 服务端权威牌局同步；
- 退出/断线后 AI 接管座位，回来自动收回；
- 小局结束自动倒计时进入下一局，所有真人确认则立即开始。

---

## 1. 运行方式

需要 Node.js 24+（使用内置 `node:sqlite`，服务端通过 `tsx` 直接加载共享的 TypeScript 规则引擎）。

### 开发

```bash
npm install
npm run dev
```

`scripts/dev.mjs` 会同时启动：

- 房间/账号/游戏服务：`http://127.0.0.1:3001`
- Vite 前端：`/api` 代理到 3001

如果 3001 已有一个**新版**服务在运行，会直接复用；如果检测到旧版服务，会提示先停止。

升级到本版本时，请先停止旧的 `npm run dev` / `npm run server` 进程，再重新运行 `npm run dev`。

只启动其中一部分：

```bash
npm run server
npm run dev:web
```

### 生产 / 本地单进程

```bash
npm run build
npm run server
```

服务端会托管 `dist`，访问 `http://127.0.0.1:3001/`。

### 环境变量

驱动解析顺序：显式 `A3_DB_DRIVER` > MySQL 连接变量 > SQLite。`NODE_ENV=production` 下如果解析结果是隐式 SQLite，服务会拒绝启动。

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `PORT` | `3001` | 服务端口 |
| `A3_DB_DRIVER` | 自动 | `mysql` 或 `sqlite`；显式设置时优先 |
| `A3_DB` | `data/a3.sqlite` | SQLite 数据库文件 |
| `A3_DATA_DIR` | `data` | 数据目录 |
| `A3_DB_HOST` | `127.0.0.1` | MySQL 主机 |
| `A3_DB_PORT` | `3306` | MySQL 端口 |
| `A3_DB_USER` | `a3` | MySQL 用户 |
| `A3_DB_PASSWORD` | 空 | MySQL 密码 |
| `A3_DB_NAME` | `a3cards` | MySQL 数据库名 |
| `A3_DB_POOL` | `10` | MySQL 连接池大小 |
| `COOKIE_SECURE` | 未设置 | 生产 HTTPS 环境设为 `1`，Cookie 加 `Secure` |

启动日志会打印实际驱动和目标：SQLite 打印文件路径，MySQL 打印 `host:port/database`；不会打印密码。

---

## 2. 目录结构

```text
server/
  index.mjs        HTTP、认证、SSE、静态文件、路由
  auth.mjs         scrypt 密码、Cookie 会话
  db.mjs           MySQL/SQLite 初始化、用户/会话/房间/对局持久化
  rooms.mjs        房间状态机、权威游戏、计时器、AI、下一局
  gameView.mjs     按玩家投影的 GameView、身份显示
src/
  Root.tsx         登录门禁 / 大厅 / 房间 / 在线牌桌 / 单机练习
  online/
    Auth.tsx       登录注册页
    Lobby.tsx      大厅、公开房间列表、创建/加入
    Room.tsx       等待房间、座位、AI 开关、准备、开始
    OnlineGame.tsx 在线牌桌、回牌/领回、下一局、长局结算
    useAuth.ts     /api/me、登录、注册、登出
    useRoomSystem.ts REST + SSE 房间/牌局状态
    types.ts       账号、房间、GameView、动作类型
    online.css     联机界面样式
  App.tsx          原单机练习，保留
```

---

## 3. 账号系统

### 功能

- 注册：用户名、密码、可选显示名。
- 登录：用户名 + 密码。
- 登出：删除服务端 session，清除 Cookie。
- 会话恢复：刷新页面调用 `GET /api/me`。
- 用户名：
  - 3–20 位；
  - 允许字母、数字、下划线、中文；
  - 数据库唯一，大小写不敏感。
- 密码：8–128 位。
- 显示名：最多 16 位，不填则使用用户名。

### 安全实现

- 密码使用 **scrypt**（N=16384, r=8, p=1, 64 字节）加随机 salt，格式：
  `scrypt$N$r$p$saltHex$hashHex`。
- 登录校验使用 `timingSafeEqual`。
- 会话：
  - 32 字节随机 token；
  - 数据库只保存 token 的 SHA-256；
  - Cookie 名 `a3_session`，`HttpOnly`、`SameSite=Lax`、`Path=/`、30 天；
  - 生产 HTTPS 建议设置 `COOKIE_SECURE=1`。
- 登录/注册有简单 IP 频率限制（20 次/分钟）。
- POST 请求校验 `Origin` 与 `Host` 一致，降低 CSRF 风险。
- 不存明文密码，不把密码哈希返回给客户端。

### 会话表

```sql
sessions(
  id TEXT PRIMARY KEY,       -- token hash
  user_id TEXT NOT NULL,
  created_at INTEGER,
  expires_at INTEGER,
  last_seen_at INTEGER
)
```

每小时清理过期 session。

---

## 4. 数据库持久化

使用 Node 24 内置 `node:sqlite`，无需额外数据库服务。默认文件 `data/a3.sqlite`。

### 表

```sql
users(
  id TEXT PRIMARY KEY,
  username TEXT UNIQUE COLLATE NOCASE,
  password_hash TEXT,
  display_name TEXT,
  created_at INTEGER,
  last_login_at INTEGER
)

sessions(...)

rooms(
  code TEXT PRIMARY KEY,
  data TEXT,          -- 房间 + 牌局完整 JSON 快照
  updated_at INTEGER
)

matches(
  id TEXT PRIMARY KEY,
  room_code TEXT,
  target INTEGER,
  started_at INTEGER,
  ended_at INTEGER,
  result_json TEXT    -- 最终分数、排名、出牌历史
)
```

### 持久化策略

- 房间每次变化（加入、准备、AI 开关、开局、出牌、计时截止更新、下一局确认等）都会：
  1. 更新内存对象；
  2. 写入 `rooms.data` JSON 快照；
  3. 通过 SSE 推送给在线客户端。
- 服务启动时从 `rooms` 表恢复所有房间和牌局：
  - 恢复座位、AI 保留、分数、手牌、牌局阶段、下一局倒计时；
  - 所有真人先标记为离线；
  - 30 秒内重连则取消 AI 接管；
  - 牌局计时器重新调度。
- 长局结束时写入 `matches`，保留最终结果和出牌历史。
- SQLite 使用 WAL 模式，适合当前单进程本地/小规模部署。
- 生产多实例时应替换为 PostgreSQL，并把房间锁/广播迁移到 Redis。

---

## 5. 房间系统

### 房间状态

- `waiting`：等待、准备、AI 补位。
- `playing`：牌局进行中。

### 房主与座位

- 4 个座位，0–3。
- 房主创建房间时坐 0 号位。
- 房主可以：
  - 在房间内调整目标分（15 / 20 / 25 / 30，默认 15，仅 `waiting` 阶段）；
  - 把空位设为 AI；
  - 取消未被保留的 AI；
  - 开始游戏；
  - 对局结束后重置房间。
- 其他真人加入时：
  - 优先坐空位；
  - 没有空位时，替换一个未被保留的 AI；
  - 不能替换被退出玩家保留的 AI 座位。
- 4 个座位全部有人/AI，且所有真人已准备，房主才能开始。

### 公开/隐私

- 公开房间出现在大厅列表。
- 隐私房间不出现在大厅，只能通过 6 位房间码加入。
- 两者都有房间码。

### 自动清房

- 房间每 60 秒检查一次。
- **无真人在座**的房间，从最后一名真人离开/被 AI 接管开始计算，默认 30 分钟后删除。
- `waiting` 阶段超过 6 小时没有任何活动的房间删除。
- 删除时会清理内存房间、牌局计时器、后台 AI 计时器和 SQLite 房间快照。
- 可通过环境变量调整：
  - `A3_EMPTY_ROOM_TTL_MS`，默认 30 分钟；
  - `A3_WAITING_ROOM_TTL_MS`，默认 6 小时；
  - `A3_ROOM_CLEANUP_INTERVAL_MS`，默认 60 秒。
- 手动清空当前所有房间（需先停止服务）：

```bash
npm run clear-rooms
```

该命令只删除房间，不删除用户、会话和对局历史。

### 退出、断线与 AI 接管

#### 主动退出

1. 点击“退出房间”，弹出确认。
2. 确认后调用 `POST /api/rooms/:code/leave`。
3. 服务端把座位改为：
   - `ai = true`
   - `reservedFor = userId`
   - `autoReclaim = false`
   - `userId = null`
   - `ready = true`
4. 人回到大厅，大厅显示“返回房间”。
5. 通过房间码或返回提示重新加入时，座位自动收回，AI 取消。

#### 断线

- SSE 连接关闭后，座位标记为离线。
- 30 秒宽限期后，服务端自动把座位交给 AI：
  - `ai = true`
  - `reservedFor = userId`
  - `autoReclaim = true`
- 玩家在宽限期内或之后重新连接：
  - 自动收回座位；
  - 取消 AI；
  - 牌局立即恢复。
- 主动退出不会自动收回，必须重新加入。

#### 房主离开

- 有其他真人：转让给座位号最小的真人。
- 没有真人：`hostId = null`；新房主由下一位加入者自动接任。
- 被保留的原房主座位仍是 AI 状态。

---

## 6. 联机同步策略

### 总体模型

```text
浏览器 A ─┐
浏览器 B ─┼─ REST 动作 ──→ 服务端权威 GameState
浏览器 C ─┘                     │
        ←──── SSE 全量状态 ─────┘
```

- **上行**：客户端只发送动作意图，不修改权威状态。
- **下行**：SSE 推送当前用户可见的完整状态快照。
- **权威**：规则引擎 `applyGameAction` 只在服务端执行。
- **客户端**：只负责渲染、选择、动画和按钮禁用。

没有使用 WebSocket 作为当前实现，因为 SSE + REST 已经满足：

- 服务端主动推送；
- 自动重连；
- 动作请求可靠返回；
- 比 WS 更容易在 Vite/反向代理下部署。

后续如果需要更低延迟、客户端心跳或二进制事件，可以把 SSE 换成 WebSocket；服务端权威模型和动作协议不变。

### 动作校验

服务端对每个动作校验：

1. 已登录；
2. 用户是该房间的当前座位；
3. 座位不是 AI 接管状态；
4. 房间处于 `playing`；
5. 当前牌局阶段允许该动作；
6. 规则引擎校验牌型、轮次、首手 ♦4、回牌、领回等。

非法动作返回 `409` 和中文原因，客户端只显示错误，不改变状态。

支持的动作：

- `PLAY` / `PASS`
- `REVEAL`（独食公布，仅确认手牌阶段）
- `RETURN` / `PICK`
- 下一局确认（独立接口）

`START_ROUND` 只能由服务端调用，客户端不能直接开始下一局。

### 服务器计时

| 事件 | 行为 |
| --- | --- |
| 人类操作 | 20 秒超时，超时用 AI 策略代打 |
| AI 操作 | 900ms 后行动 |
| 发牌 | 5.7 秒 + 下移/屏幕外翻面/升回 860ms |
| 人类确认手牌 | 10 秒（独食可在此期间公布） |
| AI 确认手牌 | 800ms |
| AI 独食决定 | 进入确认阶段后 300ms |
| 断线 AI 接管 | 30 秒 |
| 小局结束到下一局 | 10 秒倒计时；所有真人确认则立即开始 |
| 下一局 | 服务端调用 `START_ROUND`，重新进入发牌/确认 |
| 贡牌/分配/收牌 | 人类确认 5s，AI 贡牌 900ms / 收牌 700ms；全部贡牌确认后停留 2s；分配阶段 1.6s |
| 小局结算 | 最后一手后停留 3s 再显示分数板 |
| 最后一名领回 | 回牌收齐后 2s 自动领取剩余回牌，从中央飞入手牌 |

每个动作都会取消旧计时器并重新调度；房间快照记录 `gameDeadline`。客户端只在轮到自己操作、确认手牌（含独食公布）或领回时显示倒计时，不显示其他玩家的计时。

### 视图投影（防作弊）

服务端绝不把完整 `GameState` 广播给所有客户端。每个用户收到的是 `GameView`：

- 自己的完整手牌；
- 其他玩家只有 `handCount`；
- 桌面最后一手、过牌数、出完顺序、分数等公开信息；
- 自己的身份标签；其他人身份只在能公开推断时显示；
- 隐藏队伍 `teams.groups` 不发给客户端；
- 小局结束时才发送未出完玩家的 `showHand`；
- 回牌池、回牌需求、领回顺序属于公开流程信息。

服务端内部仍持有完整 `GameState`，用于规则、AI 和结算。

### 身份显示

服务端按“该玩家自己的手牌 + 已打出的身份牌 + 独食公布状态”计算每个座位的身份标签和颜色：

- 自己队：绿色；
- 对方队：蓝色；
- 独食未公布：黄色；
- 独食已公布：红色；
- 无法确定：灰色问号。

不会因为客户端拿到隐藏数据而提前暴露身份。

### 下一局与长局

- 小局结束（`roundOver`）：
  - 服务端写 `nextRound = { deadline: now + 10s, confirmed: [] }`；
  - 所有真人可点“确认下一局”；
  - 所有真人确认后立即开始；
  - 否则 10 秒倒计时结束自动开始。
- 长局结束（`matchOver`）：
  - 展示最终排名；
  - 房主可以“回到等待，再开一场”；
  - 本场结果写入 `matches`。
- 房间在对局结束后仍保持 `playing`，直到房主重置；重置后回到 `waiting`，保留座位和 AI 设置。

---

## 7. 联机牌局与单机版的对齐

在线牌桌复用单机版的座位、桌面、手牌、排序、结算和 `ResultPanel` 组件；顶部只保留“退出房间”按钮。

已对齐的开局流程：

- **发牌**：收到发牌阶段和手牌后，由前端启动固定的 5.7s 发牌时间线：52 张牌背从牌堆飞向四个座位，每张间隔 100ms、飞行 420ms。目标手牌/背面只在对应飞牌落地后才出现，飞行中的牌不会提前生成目标副本；动画只启动一次，不随服务端阶段刷新而重启；即使服务端先进入确认阶段，也会等本地发牌动画结束再显示“确认手牌”按钮。
- **锁定牌位**：发牌时先按 13 张完整布局生成目标牌位（未落地的牌位隐藏但参与布局），每张飞牌直接飞到自己的目标牌位中心；落地时只切换该牌位可见并移除飞牌，不会先飞到侧边再瞬移。
- **单张连续性**：发牌、出牌、回牌、领回、贡牌、收牌都采用单张唯一载体，不做“飞牌副本 + 目标牌”两套牌接力；贡牌期间贡牌者手牌先移除，中央贡牌堆持有该牌，接收牌在分配/收牌阶段才出现。
- **屏幕适配**：在线牌桌固定占满一个视口高度，桌面区域自适应收缩，手牌区固定在底部，页面不产生滚动条；手牌下移/升回动画在视口外完成，不会把页面撑出滚动条。
- **翻开**：发牌结束后整手牌向下移出屏幕，在屏幕外翻面并排序，再从下方升回；升回时已经是正面且排好序。自己的身份标签在升回/排序完成后才出现。
- **确认手牌**：AI 在 800ms 后自动确认，人类有 10 秒；独食可在确认阶段点“公布独食”；所有人确认并且发牌展开完成后才继续。
- **独食公布**：不再有独立公布阶段；人类在确认手牌阶段公布，AI 进入确认阶段后 300ms 决策，未公布则按正常贡牌流程继续。
- **贡牌**：按贡牌顺序逐个确认；每张贡牌由同一个 `CardStage` 节点从贡牌者手牌移动到中央贡牌位并排队，不在中央重新生成牌。所有贡牌确认完成后中央停留 2 秒，再进入分配。
- **收牌**：分配后接收牌从中央移动到接收者贡牌锚点；收牌阶段每个接收者确认（人类 5 秒，AI 700ms），确认完成后手牌一次性切到最终状态。
- **回牌/领回**：回牌卡使用单张 `CardStage` 从手牌移动到中央回牌锚点。回牌收齐后停留 2 秒开始选牌；领回时直接加入手牌，不需要额外确认。若只剩一个玩家需要领回，服务端等 2 秒后自动把剩余回牌全部给他，并从中央播放飞入手牌的动画。
- **结算**：最后一手打完后停留 3 秒，展示剩余手牌和最后出牌，再显示分数板；分数板内、分数信息下方同时显示“确认下一局”和倒计时，不需要先确认才能看到分数。
- **提示**：轮到自己出牌时显示“提示”按钮，使用 AI 决策选起当前能打/能接的最小合法牌。
- **记牌器**：右下角可展开/收起，显示本局贡牌/领取状态、回牌/领取状态、当前回牌池和已出牌花色表。
- **规则**：右上角“规则”按钮打开规则面板，内容为 A3 规则的简洁版。
- **当前行动者**：当前行动者的座位高亮并显示“思考中”；轮到自己时手牌区显示“轮到你出牌/回牌”。
- **过牌提示**：有人过牌时，其座位显示约 900ms 的“过”气泡。

当前仍与单机版有差异：

- 贡牌阶段已支持逐个确认贡牌和确认收牌；分配动画统一使用 `CardStage`，不再叠加 FlightLayer 与中央牌堆两套动画。
- 没有聊天、观战、排行榜、回放页面。

---

## 8. API

### 认证

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/api/auth/register` | 注册并自动登录 |
| POST | `/api/auth/login` | 登录 |
| POST | `/api/auth/logout` | 登出 |
| GET | `/api/me` | 当前用户 |

请求体：

```json
{ "username": "player1", "password": "password123", "displayName": "玩家一" }
```

### 房间

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/lobby` | 大厅 + 自己的房间 + 当前 GameView |
| GET | `/api/events` | SSE 状态推送 |
| POST | `/api/rooms` | 创建房间 |
| POST | `/api/rooms/:code/join` | 加入/返回房间 |
| POST | `/api/rooms/:code/leave` | 退出，座位转 AI 并保留 |
| POST | `/api/rooms/:code/ready` | 准备/取消准备 |
| POST | `/api/rooms/:code/target` | 房主修改目标分 |
| POST | `/api/rooms/:code/ai` | 房主设置/取消 AI |
| POST | `/api/rooms/:code/start` | 房主开始 |
| POST | `/api/rooms/:code/reset` | 房主重置房间 |
| POST | `/api/rooms/:code/action` | 牌局动作 |
| POST | `/api/rooms/:code/next-round` | 确认下一局 |
| GET | `/api/health` | 健康检查 |

牌局动作：

```json
{ "action": { "type": "PLAY", "cards": ["D-4"] } }
{ "action": { "type": "PASS" } }
{ "action": { "type": "REVEAL" } }
{ "action": { "type": "RETURN", "cards": ["D-4", "C-7"] } }
{ "action": { "type": "PICK", "card": "D-4" } }
{ "action": { "type": "CONFIRM_HAND" } }
{ "action": { "type": "GIVE_CONFIRM" } }
{ "action": { "type": "RECEIVE_CONFIRM" } }
```

### SSE

```text
data: {
  "type": "state",
  "lobby": { "rooms": [...] },
  "room": RoomView | null,
  "game": GameView | null
}
```

- 大厅列表只包含公开房间。
- `room` 只包含自己所在或被保留的房间。
- `game` 只在当前用户有活动座位时下发。
- 断线自动重连；另有 5 秒 HTTP 轮询兜底。

---

## 9. 安全与已知限制

已实现：

- scrypt 密码哈希；
- 服务端 session + HttpOnly Cookie；
- 会话过期清理；
- 登录/注册频率限制；
- Origin 检查；
- 服务端动作校验；
- 按玩家视图投影，隐藏其他手牌和队伍；
- 房主/座位权限校验。

当前限制：

- 没有 HTTPS；生产必须放在 Nginx/Caddy 等 TLS 反向代理后。
- SQLite 单进程；多实例部署需要 PostgreSQL + Redis。
- 没有邮箱验证、找回密码、账号删除。
- 没有 CSRF token（依赖 SameSite + Origin 检查）。
- 没有审计日志、管理员后台、封禁。
- SSE 不是 WebSocket；低频推送足够，高频观战/聊天后续可切换。
- 服务端重启后所有真人先离线，30 秒内重连可恢复；否则 AI 接管。
- 在线贡牌/收牌已支持逐个确认；发牌使用 FlightLayer，贡牌/分配/领回使用 CardStage 单张载体，二者不会同时驱动同一张牌。

---

## 10. 验证

- `npm test`：9 个测试文件、97 个测试通过。
- `npm run typecheck`：通过。
- `npm run build`：通过。
- 手工验证：
  - 注册、登录、错误密码、重复用户名、登出；
  - SQLite 重启后房间和牌局恢复；
  - 公开/隐私房间；
  - 双人 + AI 开局；
  - 服务端出牌动作与 AI 自动行动；
  - GameView 不包含其他玩家手牌；
  - 退出后座位 AI、返回后收回；
  - 房主转让；
  - SSE 鉴权推送。

---

## 11. 后续建议

1. 把 SQLite 换成 PostgreSQL，保持 `db.mjs` 接口不变。
2. 多实例时加 Redis：房间锁、SSE/WS 广播、在线状态。
3. 用 WebSocket 替换 SSE（动作/事件协议可复用）。
4. 继续打磨在线发牌/贡牌动画的时序和更多屏幕适配细节。
5. 增加对局历史页面、回放（`matches.result_json` 已有出牌历史）。
6. 增加邮箱验证、找回密码、登录设备管理。
7. 增加观察者、聊天、排行榜。
8. 增加 HTTPS、反向代理、进程守护和结构化日志。












