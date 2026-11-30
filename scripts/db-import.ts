import fs from 'node:fs';
import { DEFAULT_DB_PATH, SqliteStorageRepository } from '../src/storage/sqliteRepository';
import { getStringFlag, hasBooleanFlag, parseCliArgs } from './cliUtils';

const args = parseCliArgs(process.argv.slice(2));
const dbPath = getStringFlag(args, 'db') ?? DEFAULT_DB_PATH;
const inPath = getStringFlag(args, 'in') ?? args.positional[0];

if (!inPath) {
  console.error('Usage: npm run db:import -- --in <file.json> [--overwrite] [--new-id <id>] [--new-name <name>] [--db <path>]');
  process.exit(1);
}

const rawJson = fs.readFileSync(inPath, 'utf8');
const repo = new SqliteStorageRepository(dbPath);
try {
  const imported = repo.importRunFromJson(rawJson, {
    overwrite: hasBooleanFlag(args, 'overwrite'),
    newRunId: getStringFlag(args, 'new-id'),
    newName: getStringFlag(args, 'new-name'),
  });
  const checkpoints = repo.listCheckpoints(imported.id);
  const predictions = repo.listPredictions(imported.id);
  console.log(
    JSON.stringify(
      {
        status: 'imported',
        dbPath,
        runId: imported.id,
        name: imported.name,
        checkpoints: checkpoints.length,
        savedPredictions: predictions.length,
      },
      null,
      2,
    ),
  );
} finally {
  repo.close();
}
