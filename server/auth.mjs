import { createHash, randomBytes, scrypt, timingSafeEqual } from 'node:crypto';
import { promisify } from 'node:util';
import {
  createSessionRecord,
  findSession,
  findUserById,
  removeSession,
  touchSession,
} from './db.mjs';

const scryptAsync = promisify(scrypt);
const COOKIE_NAME = 'a3_session';
const SESSION_TTL = 30 * 24 * 60 * 60 * 1000;
const SCRYPT_N = 16384;
const SCRYPT_R = 8;
const SCRYPT_P = 1;
const KEY_LENGTH = 64;

export function hashToken(token) {
  return createHash('sha256').update(token).digest('hex');
}

export async function hashPassword(password) {
  const salt = randomBytes(16);
  const derived = await scryptAsync(password, salt, KEY_LENGTH, {
    N: SCRYPT_N,
    r: SCRYPT_R,
    p: SCRYPT_P,
    maxmem: 64 * 1024 * 1024,
  });
  return [
    'scrypt',
    SCRYPT_N,
    SCRYPT_R,
    SCRYPT_P,
    salt.toString('hex'),
    Buffer.from(derived).toString('hex'),
  ].join('$');
}

export async function verifyPassword(password, stored) {
  const parts = String(stored).split('$');
  if (parts.length !== 6 || parts[0] !== 'scrypt') return false;
  const [, n, r, p, saltHex, hashHex] = parts;
  const salt = Buffer.from(saltHex, 'hex');
  const expected = Buffer.from(hashHex, 'hex');
  try {
    const derived = await scryptAsync(password, salt, expected.length, {
      N: Number(n),
      r: Number(r),
      p: Number(p),
      maxmem: 64 * 1024 * 1024,
    });
    const actual = Buffer.from(derived);
    return actual.length === expected.length && timingSafeEqual(actual, expected);
  } catch {
    return false;
  }
}

export function parseCookies(header) {
  const result = new Map();
  if (!header) return result;
  for (const part of header.split(';')) {
    const index = part.indexOf('=');
    if (index < 0) continue;
    const key = part.slice(0, index).trim();
    const value = part.slice(index + 1).trim();
    if (key) {
      try {
        result.set(key, decodeURIComponent(value));
      } catch {
        result.set(key, value);
      }
    }
  }
  return result;
}

function cookieFlags() {
  const secure = process.env.COOKIE_SECURE === '1';
  return [
    'Path=/',
    'HttpOnly',
    'SameSite=Lax',
    `Max-Age=${Math.floor(SESSION_TTL / 1000)}`,
    secure ? 'Secure' : '',
  ].filter(Boolean).join('; ');
}

export async function createSession(response, userId) {
  const token = randomBytes(32).toString('base64url');
  const now = Date.now();
  await createSessionRecord({
    id: hashToken(token),
    userId,
    createdAt: now,
    expiresAt: now + SESSION_TTL,
  });
  response.setHeader('Set-Cookie', `${COOKIE_NAME}=${token}; ${cookieFlags()}`);
  return token;
}

export async function destroySession(request, response) {
  const token = parseCookies(request.headers.cookie).get(COOKIE_NAME);
  if (token) await removeSession(hashToken(token));
  response.setHeader(
    'Set-Cookie',
    `${COOKIE_NAME}=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0`,
  );
}

export async function currentUser(request) {
  const token = parseCookies(request.headers.cookie).get(COOKIE_NAME);
  if (!token) return null;
  const session = await findSession(hashToken(token));
  if (!session) return null;
  if (Number(session.expires_at) <= Date.now()) {
    await removeSession(session.id);
    return null;
  }
  if (Date.now() - Number(session.last_seen_at) > 5 * 60 * 1000) {
    await touchSession(session.id);
  }
  return findUserById(session.user_id);
}

