import { spawn } from 'node:child_process';
import { connect } from 'node:net';
import path from 'node:path';
import { resolveDbDriver } from '../server/db-config.mjs';

const children = new Set();
let shuttingDown = false;

process.env.A3_DB_DRIVER = resolveDbDriver();
console.log(`[dev] database driver: ${process.env.A3_DB_DRIVER}`);


function kill(child) {
  if (!child || child.killed) return;
  if (process.platform === 'win32') {
    spawn('taskkill', ['/pid', String(child.pid), '/T', '/F'], { stdio: 'ignore' });
  } else {
    child.kill('SIGTERM');
  }
}

function shutdown(code) {
  if (shuttingDown) return;
  shuttingDown = true;
  for (const child of children) kill(child);
  setTimeout(() => process.exit(code), 250);
}

function start(label, command, args) {
  const child = spawn(command, args, {
    cwd: process.cwd(),
    stdio: 'inherit',
    env: process.env,
    shell: false,
  });
  children.add(child);
  child.on('exit', (code, signal) => {
    if (shuttingDown) return;
    const suffix = signal ? ` (${signal})` : ` (code ${code ?? 1})`;
    console.error(`[dev] ${label} exited${suffix}`);
    shutdown(code ?? 1);
  });
  child.on('error', (error) => {
    console.error(`[dev] failed to start ${label}: ${error.message}`);
    shutdown(1);
  });
  return child;
}

function portOpen(port) {
  return new Promise((resolve) => {
    const socket = connect({ host: '127.0.0.1', port });
    const done = (open) => {
      socket.destroy();
      resolve(open);
    };
    socket.once('connect', () => done(true));
    socket.once('error', () => done(false));
    socket.setTimeout(600, () => done(false));
  });
}

process.on('SIGINT', () => shutdown(0));
process.on('SIGTERM', () => shutdown(0));

const serverAlreadyRunning = await portOpen(3001);
if (serverAlreadyRunning) {
  let health = null;
  try {
    const response = await fetch('http://127.0.0.1:3001/api/health');
    health = response.ok ? await response.json() : null;
  } catch {
    health = null;
  }
  if (!health?.online || health.version !== 18) {
    console.error('[dev] 3001 端口上有一个旧版或未知服务，请先停止它，再重新运行 npm run dev。');
    process.exit(1);
  }
  console.log('[dev] room server already running on 127.0.0.1:3001');
} else {
  const tsxBin = path.join(process.cwd(), 'node_modules', 'tsx', 'dist', 'cli.mjs');
  start('room server', process.execPath, [tsxBin, 'server/index.mjs']);
}

const passthrough = process.argv.slice(2);
const viteBin = path.join(process.cwd(), 'node_modules', 'vite', 'bin', 'vite.js');
start('vite', process.execPath, [viteBin, ...passthrough]);













