import { createReadStream, existsSync, statSync } from 'node:fs';
import { createServer } from 'node:http';
import { randomUUID } from 'node:crypto';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  createSession,
  currentUser,
  destroySession,
  hashPassword,
  verifyPassword,
} from './auth.mjs';
import {
  createUser,
  findUserByUsername,
  findUserCredentials,
  findUserById,
  markLogin,
  cleanupSessions,
  initDb,
  closeDb,
} from './db.mjs';
import {
  confirmNextRound,
  createRoom,
  gameAction,
  joinRoom,
  leaveRoom,
  setAi,
  setReady,
  setTarget,
  startRoom,
  resetRoom,
  stateFor,
  setRoomNotifier,
  recreateRoomEngine,
  findRoom,
  shutdownRoomEngine,
  cleanupRooms,
  ROOM_CLEANUP_INTERVAL,
  userConnected,
  userDisconnected,
} from './rooms.mjs';

const PORT = Number(process.env.PORT ?? 3001);
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const DIST = path.join(ROOT, 'dist');
const clients = new Map();

class HttpError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

function sendJson(response, status, payload) {
  response.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store',
  });
  response.end(JSON.stringify(payload));
}

function readBody(request) {
  return new Promise((resolve, reject) => {
    let raw = '';
    request.on('data', (chunk) => {
      raw += chunk;
      if (raw.length > 2_000_000) {
        reject(new HttpError(413, '请求体过大'));
        request.destroy();
      }
    });
    request.on('end', () => {
      if (!raw) {
        resolve({});
        return;
      }
      try {
        resolve(JSON.parse(raw));
      } catch {
        reject(new HttpError(400, '请求格式错误'));
      }
    });
    request.on('error', reject);
  });
}

async function requireUser(request) {
  const user = await currentUser(request);
  if (!user) throw new HttpError(401, '请先登录');
  return user;
}

function checkOrigin(request) {
  const origin = request.headers.origin;
  if (!origin) return;
  try {
    const parsed = new URL(origin);
    if (parsed.host !== request.headers.host) {
      throw new HttpError(403, '跨站请求被拒绝');
    }
  } catch (error) {
    if (error instanceof HttpError) throw error;
    throw new HttpError(403, '跨站请求被拒绝');
  }
}

function validateUsername(value) {
  const username = String(value ?? '').trim();
  if (!/^[\p{L}\p{N}_]{3,20}$/u.test(username)) {
    throw new HttpError(400, '用户名需要 3–20 个字母、数字、下划线或中文');
  }
  return username;
}

function validatePassword(value) {
  const password = String(value ?? '');
  if (password.length < 8 || password.length > 128) {
    throw new HttpError(400, '密码长度需要 8–128 位');
  }
  return password;
}

function displayName(value, fallback) {
  const name = String(value ?? '').replace(/[\u0000-\u001f]/g, '').trim().slice(0, 16);
  return name || fallback;
}

const authAttempts = new Map();
function checkAuthRate(request) {
  const key = request.socket.remoteAddress ?? 'unknown';
  const now = Date.now();
  const entry = authAttempts.get(key);
  if (!entry || entry.reset < now) {
    authAttempts.set(key, { count: 1, reset: now + 60_000 });
    return;
  }
  entry.count += 1;
  if (entry.count > 20) throw new HttpError(429, '操作过于频繁，请稍后再试');
}

function writeEvent(response, userId) {
  response.write(`data: ${JSON.stringify(stateFor(userId))}\n\n`);
}

function broadcast() {
  for (const [userId, entries] of clients.entries()) {
    for (const response of entries) writeEvent(response, userId);
  }
}

async function openEvents(request, response) {
  const user = await requireUser(request);
  userConnected(user);
  response.writeHead(200, {
    'Content-Type': 'text/event-stream; charset=utf-8',
    'Cache-Control': 'no-cache, no-transform',
    Connection: 'keep-alive',
    'X-Accel-Buffering': 'no',
  });
  response.write('retry: 2000\n\n');
  const entries = clients.get(user.id) ?? new Set();
  entries.add(response);
  clients.set(user.id, entries);
  writeEvent(response, user.id);
  response.on('close', () => {
    entries.delete(response);
    if (entries.size === 0) {
      clients.delete(user.id);
      userDisconnected(user.id);
      broadcast();
    }
  });
}

async function handleAuth(request, response, url) {
  if (url.pathname === '/api/me' && request.method === 'GET') {
    const user = await requireUser(request);
    sendJson(response, 200, { user });
    return true;
  }
  if (url.pathname === '/api/auth/register' && request.method === 'POST') {
    checkOrigin(request);
    checkAuthRate(request);
    const input = await readBody(request);
    const username = validateUsername(input.username);
    const password = validatePassword(input.password);
    if (await findUserByUsername(username)) throw new HttpError(409, '用户名已被占用');
    const passwordHash = await hashPassword(password);
    let user;
    try {
      user = await createUser({
        id: randomUUID(),
        username,
        passwordHash,
        displayName: displayName(input.displayName, username),
        createdAt: Date.now(),
      });
    } catch {
      throw new HttpError(409, '用户名已被占用');
    }
    await createSession(response, user.id);
    sendJson(response, 201, { user });
    return true;
  }
  if (url.pathname === '/api/auth/login' && request.method === 'POST') {
    checkOrigin(request);
    checkAuthRate(request);
    const input = await readBody(request);
    const username = String(input.username ?? '').trim();
    const password = String(input.password ?? '');
    const record = await findUserCredentials(username);
    if (!record || !(await verifyPassword(password, record.password_hash))) {
      throw new HttpError(401, '用户名或密码错误');
    }
    await markLogin(record.id);
    await createSession(response, record.id);
    sendJson(response, 200, { user: await findUserById(record.id) });
    return true;
  }
  if (url.pathname === '/api/auth/logout' && request.method === 'POST') {
    checkOrigin(request);
    await destroySession(request, response);
    sendJson(response, 200, { ok: true });
    return true;
  }
  return false;
}

async function handleApi(request, response, url) {
  if (url.pathname === '/api/health' && request.method === 'GET') {
    sendJson(response, 200, { ok: true, online: true, version: 18 });
    return;
  }

  if (url.pathname === '/api/events' && request.method === 'GET') {
    await openEvents(request, response);
    return;
  }

  if (url.pathname.startsWith('/api/auth/') || url.pathname === '/api/me') {
    if (await handleAuth(request, response, url)) return;
  }

  if (url.pathname === '/api/lobby' && request.method === 'GET') {
    const user = await requireUser(request);
    userConnected(user);
    sendJson(response, 200, stateFor(user.id));
    return;
  }

  if (url.pathname === '/api/rooms' && request.method === 'POST') {
    checkOrigin(request);
    const user = await requireUser(request);
    const input = await readBody(request);
    createRoom(user, input);
    sendJson(response, 201, stateFor(user.id));
    return;
  }

  const match = url.pathname.match(/^\/api\/rooms\/([^/]+)(?:\/([a-z-]+))?$/);
  if (!match) throw new HttpError(404, '接口不存在');
  let code;
  try {
    code = decodeURIComponent(match[1]).toUpperCase();
  } catch {
    throw new HttpError(404, '房间不存在');
  }
  const action = match[2] ?? '';
  const room = findRoom(code);
  if (!room) throw new HttpError(404, '房间不存在');

  if (request.method === 'GET' && action === '') {
    const user = await requireUser(request);
    userConnected(user);
    sendJson(response, 200, stateFor(user.id));
    return;
  }

  if (request.method !== 'POST') throw new HttpError(405, '方法不允许');
  checkOrigin(request);
  const user = await requireUser(request);
  userConnected(user);
  const input = await readBody(request);

  if (action === 'join') {
    joinRoom(room, user);
  } else if (action === 'leave') {
    leaveRoom(room, user.id, true);
  } else if (action === 'ready') {
    setReady(room, user.id, Boolean(input.ready));
  } else if (action === 'target') {
    setTarget(room, user.id, input.target);
  } else if (action === 'ai') {
    setAi(room, user.id, input.seat, Boolean(input.enabled));
  } else if (action === 'start') {
    startRoom(room, user.id);
  } else if (action === 'reset') {
    resetRoom(room, user.id);
  } else if (action === 'action') {
    gameAction(room, user.id, input.action);
  } else if (action === 'next-round') {
    confirmNextRound(room, user.id);
  } else {
    throw new HttpError(404, '接口不存在');
  }

  sendJson(response, 200, stateFor(user.id));
}

function contentType(filePath) {
  if (filePath.endsWith('.html')) return 'text/html; charset=utf-8';
  if (filePath.endsWith('.js')) return 'text/javascript; charset=utf-8';
  if (filePath.endsWith('.css')) return 'text/css; charset=utf-8';
  if (filePath.endsWith('.json')) return 'application/json; charset=utf-8';
  if (filePath.endsWith('.svg')) return 'image/svg+xml';
  if (filePath.endsWith('.png')) return 'image/png';
  return 'application/octet-stream';
}

function serveStatic(request, response, pathname) {
  if (request.method !== 'GET' && request.method !== 'HEAD') {
    response.writeHead(405);
    response.end();
    return;
  }
  const relative = pathname === '/' ? 'index.html' : pathname.replace(/^\/+/, '');
  const target = path.resolve(DIST, relative);
  const inside = target === DIST || target.startsWith(DIST + path.sep);
  if (!inside || !existsSync(target) || !statSync(target).isFile()) {
    const fallback = path.join(DIST, 'index.html');
    if (!existsSync(fallback)) {
      response.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
      response.end('前端尚未构建，请先运行 npm run build，或使用 Vite 开发服务器。');
      return;
    }
    response.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
    createReadStream(fallback).pipe(response);
    return;
  }
  response.writeHead(200, {
    'Content-Type': contentType(target),
    'Cache-Control': target.endsWith('.html') ? 'no-store' : 'public, max-age=31536000, immutable',
  });
  createReadStream(target).pipe(response);
}

setRoomNotifier(broadcast);

try {
  await initDb();
  await recreateRoomEngine();
} catch (error) {
  console.error('[db] 初始化失败：', error instanceof Error ? error.message : error);
  process.exit(1);
}

void cleanupSessions().catch((error) => {
  console.error('[db] 清理会话失败：', error instanceof Error ? error.message : error);
});
setInterval(() => {
  void cleanupSessions().catch((error) => {
    console.error('[db] 清理会话失败：', error instanceof Error ? error.message : error);
  });
}, 60 * 60 * 1000);
const roomCleanup = setInterval(cleanupRooms, ROOM_CLEANUP_INTERVAL);

const server = createServer(async (request, response) => {
  const url = new URL(request.url ?? '/', `http://${request.headers.host ?? 'localhost'}`);
  try {
    if (url.pathname.startsWith('/api/')) {
      await handleApi(request, response, url);
      return;
    }
    serveStatic(request, response, url.pathname);
  } catch (error) {
    if (response.headersSent) {
      response.end();
      return;
    }
    const status = error instanceof HttpError || Number.isInteger(error.status)
      ? error.status
      : 500;
    sendJson(response, status, { error: error instanceof Error ? error.message : '服务器错误' });
  }
});

const heartbeat = setInterval(() => {
  for (const entries of clients.values()) {
    for (const response of entries) response.write(': ping\n\n');
  }
}, 20_000);

function shutdown() {
  clearInterval(heartbeat);
  clearInterval(roomCleanup);
  shutdownRoomEngine();
  void closeDb().catch(() => {});
  server.close(() => process.exit(0));
  setTimeout(() => process.exit(0), 1000);
}

process.on('SIGINT', shutdown);
process.on('SIGTERM', shutdown);

server.on('error', (error) => {
  if (error.code === 'EADDRINUSE') {
    console.error(`[server] 端口 ${PORT} 已被占用，请先停止旧服务。`);
    process.exit(1);
  }
  throw error;
});

server.listen(PORT, '0.0.0.0', () => {
  console.log(`A3 room server listening on http://127.0.0.1:${PORT}`);
});














