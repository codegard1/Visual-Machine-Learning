import path from 'node:path';
import { DEFAULT_DB_PATH, SqliteStorageRepository } from '../src/storage/sqliteRepository';
import { getStringFlag, parseCliArgs } from './cliUtils';

const args = parseCliArgs(process.argv.slice(2));
const dbPath = getStringFlag(args, 'db') ?? DEFAULT_DB_PATH;

const repo = new SqliteStorageRepository(dbPath);
try {
  const pragmas = repo.getPragmas();
  const runs = repo.listRuns();
  console.log(
    JSON.stringify(
      {
        status: 'initialized',
        dbPath: path.resolve(dbPath),
        journalMode: pragmas.journalMode,
        foreignKeys: pragmas.foreignKeys,
        runCount: runs.length,
      },
      null,
      2,
    ),
  );
} finally {
  repo.close();
}
