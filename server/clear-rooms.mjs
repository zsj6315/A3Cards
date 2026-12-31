import { clearRoomSnapshots, closeDb, initDb } from './db.mjs';

try {
  await initDb();
  const cleared = await clearRoomSnapshots();
  console.log(`Cleared ${cleared} room snapshot(s).`);
} catch (error) {
  console.error('[db] 清理房间失败：', error instanceof Error ? error.message : error);
  process.exitCode = 1;
} finally {
  await closeDb();
}
