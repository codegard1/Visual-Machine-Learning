export interface ParsedCliArgs {
  readonly flags: ReadonlyMap<string, string | boolean>;
  readonly positional: readonly string[];
}

export function parseCliArgs(argv: readonly string[]): ParsedCliArgs {
  const flags = new Map<string, string | boolean>();
  const positional: string[] = [];

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg.startsWith('--')) {
      const eq = arg.indexOf('=');
      if (eq !== -1) {
        flags.set(arg.slice(2, eq), arg.slice(eq + 1));
        continue;
      }
      const key = arg.slice(2);
      const next = argv[i + 1];
      if (next !== undefined && !next.startsWith('--')) {
        flags.set(key, next);
        i++;
      } else {
        flags.set(key, true);
      }
    } else {
      positional.push(arg);
    }
  }

  return { flags, positional };
}

export function getStringFlag(args: ParsedCliArgs, name: string): string | undefined {
  const val = args.flags.get(name);
  return typeof val === 'string' ? val : undefined;
}

export function hasBooleanFlag(args: ParsedCliArgs, name: string): boolean {
  return args.flags.get(name) === true;
}
