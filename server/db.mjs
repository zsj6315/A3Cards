import { mkdirSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import mysql from 'mysql2/promise';
import { resolveDbDriver } from './db-config.mjs';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const dataDir = process.env.A3_DATA_DIR ?? path.join(root, 'data');

const dbName = process.env.A3_DB_NAME ?? 'a3cards';
const dbConfig = {
  host: process.env.A3_DB_HOST ?? '127.0.0.1',
  port: Number(process.env.A3_DB_PORT ?? 3306),
  user: process.env.A3_DB_USER ?? 'a3',
  password: process.env.A3_DB_PASSWORD ?? '',
  waitForConnections: true,
  connectionLimit: Number(process.env.A3_DB_POOL ?? 10),
  charset: 'utf8mb4',
  timezone: 'Z',
};

let sqlite = null;
let pool = null;

function sqliteGet(sql, params = []) {
  return sqlite.prepare(sql).get(...params);
}

function sqliteAll(sql, params = []) {
  return sqlite.prepare(sql).all(...params);
}

function sqliteRun(sql, params = []) {
  return sqlite.prepare(sql).run(...params);
}

export async function initDb() {
  if (sqlite || pool) return;

  const driver = resolveDbDriver();
  if (driver === 'sqlite') {
    mkdirSync(dataDir, { recursive: true });
    const sqlitePath = process.env.A3_DB ?? path.join(dataDir, 'a3.sqlite');
    console.log(`[db] driver=sqlite path=${sqlitePath}`);
    const { DatabaseSync } = await import('node:sqlite');
    sqlite = new DatabaseSync(sqlitePath);
    sqlite.exec(`
      PRAGMA journal_mode = WAL;
      PRAGMA foreign_keys = ON;

      CREATE TABLE IF NOT EXISTS users (
        id TEXT PRIMARY KEY,
        username TEXT NOT NULL UNIQUE COLLATE NOCASE,
        password_hash TEXT NOT NULL,
        display_name TEXT NOT NULL,
        created_at INTEGER NOT NULL,
        last_login_at INTEGER
      );

      CREATE TABLE IF NOT EXISTS sessions (
        id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        created_at INTEGER NOT NULL,
        expires_at INTEGER NOT NULL,
        last_seen_at INTEGER NOT NULL,
        FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
      );

      CREATE TABLE IF NOT EXISTS rooms (
        code TEXT PRIMARY KEY,
        data TEXT NOT NULL,
        updated_at INTEGER NOT NULL
      );

      CREATE TABLE IF NOT EXISTS matches (
        id TEXT PRIMARY KEY,
        room_code TEXT NOT NULL,
        target INTEGER NOT NULL,
        started_at INTEGER NOT NULL,
        ended_at INTEGER NOT NULL,
        result_json TEXT NOT NULL
      );

      CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id);
      CREATE INDEX IF NOT EXISTS idx_sessions_expires ON sessions(expires_at);
    `);
    return;
  }

  console.log(`[db] driver=mysql host=${dbConfig.host}:${dbConfig.port} database=${dbName}`);
  const bootstrap = await mysql.createConnection(dbConfig);
  try {
    await bootstrap.query(
      `CREATE DATABASE IF NOT EXISTS \`${dbName}\`
       CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci`,
    );
  } catch (error) {
    const code = error && typeof error === 'object' ? error.code : '';
    if (code !== 'ER_DBACCESS_DENIED_ERROR' && code !== 'ER_ACCESS_DENIED_ERROR') {
      throw error;
    }
  } finally {
    await bootstrap.end();
  }

  pool = mysql.createPool({ ...dbConfig, database: dbName });
  await pool.query('SELECT 1');

  await pool.query(`
    CREATE TABLE IF NOT EXISTS users (
      id VARCHAR(64) PRIMARY KEY,
      username VARCHAR(20) NOT NULL UNIQUE,
      password_hash VARCHAR(255) NOT NULL,
      display_name VARCHAR(32) NOT NULL,
      created_at BIGINT NOT NULL,
      last_login_at BIGINT NULL
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
  `);

  await pool.query(`
    CREATE TABLE IF NOT EXISTS sessions (
      id CHAR(64) PRIMARY KEY,
      user_id VARCHAR(64) NOT NULL,
      created_at BIGINT NOT NULL,
      expires_at BIGINT NOT NULL,
      last_seen_at BIGINT NOT NULL,
      INDEX idx_sessions_user (user_id),
      INDEX idx_sessions_expires (expires_at),
      CONSTRAINT fk_sessions_user
        FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
  `);

  await pool.query(`
    CREATE TABLE IF NOT EXISTS rooms (
      code VARCHAR(8) PRIMARY KEY,
      data LONGTEXT NOT NULL,
      updated_at BIGINT NOT NULL
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
  `);

  await pool.query(`
    CREATE TABLE IF NOT EXISTS matches (
      id VARCHAR(64) PRIMARY KEY,
      room_code VARCHAR(8) NOT NULL,
      target INT NOT NULL,
      started_at BIGINT NOT NULL,
      ended_at BIGINT NOT NULL,
      result_json LONGTEXT NOT NULL
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
  `);
}

export async function closeDb() {
  if (sqlite) {
    sqlite.close();
    sqlite = null;
    return;
  }
  if (!pool) return;
  const current = pool;
  pool = null;
  await current.end();
}

function getPool() {
  if (!pool) throw new Error('数据库尚未初始化');
  return pool;
}

function rowUser(row) {
  if (!row) return null;
  return {
    id: row.id,
    username: row.username,
    displayName: row.display_name,
    createdAt: Number(row.created_at),
    lastLoginAt: row.last_login_at === null ? null : Number(row.last_login_at),
  };
}

export async function findUserById(id) {
  if (sqlite) {
    return rowUser(sqliteGet('SELECT * FROM users WHERE id = ?', [id]));
  }
  const [rows] = await getPool().execute('SELECT * FROM users WHERE id = ?', [id]);
  return rowUser(rows[0]);
}

export async function findUserByUsername(username) {
  if (sqlite) {
    return rowUser(sqliteGet(
      'SELECT * FROM users WHERE username = ? LIMIT 1',
      [username],
    ));
  }
  const [rows] = await getPool().execute(
    'SELECT * FROM users WHERE username = ? LIMIT 1',
    [username],
  );
  return rowUser(rows[0]);
}

export async function findUserCredentials(username) {
  if (sqlite) {
    return sqliteGet('SELECT * FROM users WHERE username = ? LIMIT 1', [username]) ?? null;
  }
  const [rows] = await getPool().execute(
    'SELECT * FROM users WHERE username = ? LIMIT 1',
    [username],
  );
  return rows[0] ?? null;
}

export async function createUser(input) {
  if (sqlite) {
    sqliteRun(
      `INSERT INTO users
        (id, username, password_hash, display_name, created_at, last_login_at)
       VALUES (?, ?, ?, ?, ?, ?)`,
      [
        input.id,
        input.username,
        input.passwordHash,
        input.displayName,
        input.createdAt,
        input.createdAt,
      ],
    );
    return findUserById(input.id);
  }
  await getPool().execute(
    `INSERT INTO users
      (id, username, password_hash, display_name, created_at, last_login_at)
     VALUES (?, ?, ?, ?, ?, ?)`,
    [
      input.id,
      input.username,
      input.passwordHash,
      input.displayName,
      input.createdAt,
      input.createdAt,
    ],
  );
  return findUserById(input.id);
}

export async function markLogin(userId) {
  if (sqlite) {
    sqliteRun('UPDATE users SET last_login_at = ? WHERE id = ?', [Date.now(), userId]);
    return;
  }
  await getPool().execute(
    'UPDATE users SET last_login_at = ? WHERE id = ?',
    [Date.now(), userId],
  );
}

export async function createSessionRecord(input) {
  if (sqlite) {
    sqliteRun(
      `INSERT INTO sessions
        (id, user_id, created_at, expires_at, last_seen_at)
       VALUES (?, ?, ?, ?, ?)`,
      [input.id, input.userId, input.createdAt, input.expiresAt, input.createdAt],
    );
    return;
  }
  await getPool().execute(
    `INSERT INTO sessions
      (id, user_id, created_at, expires_at, last_seen_at)
     VALUES (?, ?, ?, ?, ?)`,
    [input.id, input.userId, input.createdAt, input.expiresAt, input.createdAt],
  );
}

export async function findSession(id) {
  if (sqlite) {
    return sqliteGet('SELECT * FROM sessions WHERE id = ? LIMIT 1', [id]) ?? null;
  }
  const [rows] = await getPool().execute(
    'SELECT * FROM sessions WHERE id = ? LIMIT 1',
    [id],
  );
  return rows[0] ?? null;
}

export async function touchSession(id) {
  if (sqlite) {
    sqliteRun('UPDATE sessions SET last_seen_at = ? WHERE id = ?', [Date.now(), id]);
    return;
  }
  await getPool().execute(
    'UPDATE sessions SET last_seen_at = ? WHERE id = ?',
    [Date.now(), id],
  );
}

export async function removeSession(id) {
  if (sqlite) {
    sqliteRun('DELETE FROM sessions WHERE id = ?', [id]);
    return;
  }
  await getPool().execute('DELETE FROM sessions WHERE id = ?', [id]);
}

export async function cleanupSessions() {
  if (sqlite) {
    sqliteRun('DELETE FROM sessions WHERE expires_at <= ?', [Date.now()]);
    return;
  }
  await getPool().execute(
    'DELETE FROM sessions WHERE expires_at <= ?',
    [Date.now()],
  );
}

export async function saveRoomSnapshot(room) {
  if (sqlite) {
    sqliteRun(
      `INSERT INTO rooms (code, data, updated_at)
       VALUES (?, ?, ?)
       ON CONFLICT(code) DO UPDATE SET data = excluded.data, updated_at = excluded.updated_at`,
      [room.code, JSON.stringify(room), Date.now()],
    );
    return;
  }
  await getPool().execute(
    `INSERT INTO rooms (code, data, updated_at)
     VALUES (?, ?, ?)
     ON DUPLICATE KEY UPDATE data = VALUES(data), updated_at = VALUES(updated_at)`,
    [room.code, JSON.stringify(room), Date.now()],
  );
}

export async function loadRoomSnapshots() {
  const rows = sqlite
    ? sqliteAll('SELECT code, data FROM rooms')
    : (await getPool().query('SELECT code, data FROM rooms'))[0];
  const result = [];
  for (const row of rows) {
    try {
      result.push(JSON.parse(row.data));
    } catch {
      await removeRoomSnapshot(row.code);
    }
  }
  return result;
}

export async function removeRoomSnapshot(code) {
  if (sqlite) {
    sqliteRun('DELETE FROM rooms WHERE code = ?', [code]);
    return;
  }
  await getPool().execute('DELETE FROM rooms WHERE code = ?', [code]);
}

export async function clearRoomSnapshots() {
  if (sqlite) {
    const result = sqliteRun('DELETE FROM rooms');
    return Number(result.changes ?? 0);
  }
  const [result] = await getPool().query('DELETE FROM rooms');
  return result.affectedRows ?? 0;
}

export async function recordMatch(input) {
  if (sqlite) {
    sqliteRun(
      `REPLACE INTO matches
        (id, room_code, target, started_at, ended_at, result_json)
       VALUES (?, ?, ?, ?, ?, ?)`,
      [
        input.id,
        input.roomCode,
        input.target,
        input.startedAt,
        input.endedAt,
        JSON.stringify(input.result),
      ],
    );
    return;
  }
  await getPool().execute(
    `REPLACE INTO matches
      (id, room_code, target, started_at, ended_at, result_json)
     VALUES (?, ?, ?, ?, ?, ?)`,
    [
      input.id,
      input.roomCode,
      input.target,
      input.startedAt,
      input.endedAt,
      JSON.stringify(input.result),
    ],
  );
}
