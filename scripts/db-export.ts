import fs from 'node:fs';
import path from 'node:path';
import { DEFAULT_DB_PATH, SqliteStorageRepository } from '../src/storage/sqliteRepository';
import { getStringFlag, hasBooleanFlag, parseCliArgs } from './cliUtils';

const args = parseCliArgs(process.argv.slice(2));
const dbPath = getStringFlag(args, 'db') ?? DEFAULT_DB_PATH;
const outPath = getStringFlag(args, 'out');
const requestedRunId = getStringFlag(args, 'run') ?? args.positional[0];
const useLatest = hasBooleanFlag(args, 'latest');

const repo = new SqliteStorageRepository(dbPath);
try {
  const runs = repo.listRuns();
  const runId = requestedRunId ?? (runs.length > 0 && (useLatest || !requestedRunId) ? runs[0].id : undefined);
  if (!runId) {
    console.error('No training runs found to export. Specify --run <id> after creating a run.');
    process.exitCode = 1;
  } else {
    const payload = repo.exportRunToJson(runId);
    const json = `${JSON.stringify(payload, null, 2)}\n`;
    if (outPath) {
      fs.mkdirSync(path.dirname(path.resolve(outPath)), { recursive: true });
      fs.writeFileSync(outPath, json, 'utf8');
      console.log(
        `Exported run "${runId}" (${payload.checkpoints.length} checkpoints, ${payload.savedPredictions.length} predictions) to ${outPath}`,
      );
    } else {
      process.stdout.write(json);
    }
  }
} finally {
  repo.close();
}
