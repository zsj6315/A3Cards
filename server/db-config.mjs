const MYSQL_ENV_KEYS = [
  'A3_DB_HOST',
  'A3_DB_PORT',
  'A3_DB_USER',
  'A3_DB_PASSWORD',
  'A3_DB_NAME',
];

/**
 * 驱动解析顺序：显式 A3_DB_DRIVER > MySQL 连接变量 > SQLite。
 * 生产环境不允许隐式回退到 SQLite，避免误把生产数据写进本地文件。
 */
export function resolveDbDriver(env = process.env) {
  const explicit = String(env.A3_DB_DRIVER ?? '').trim().toLowerCase();
  if (explicit) {
    if (explicit !== 'mysql' && explicit !== 'sqlite') {
      throw new Error(`A3_DB_DRIVER 只能是 mysql 或 sqlite，当前为 "${env.A3_DB_DRIVER}"`);
    }
    return explicit;
  }

  const hasMysqlConfig = MYSQL_ENV_KEYS.some((key) => (
    String(env[key] ?? '').trim() !== ''
  ));
  if (hasMysqlConfig) return 'mysql';

  if (String(env.NODE_ENV ?? '').toLowerCase() === 'production') {
    throw new Error(
      '生产环境必须显式设置 A3_DB_DRIVER=mysql 或 MySQL 连接变量，拒绝隐式使用 SQLite。',
    );
  }

  return 'sqlite';
}
