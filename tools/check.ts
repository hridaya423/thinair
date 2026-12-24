import { checks } from './checks/base';

const groups = ['state', 'race', 'ride', 'snow', 'screen'];
const wanted = process.argv.slice(2);
for (const group of groups) if (!wanted.length || wanted.includes(group)) await import(`./checks/${group}`);

let failed = 0;
for (const [name, run] of checks) {
  try {
    await run();
    console.log(`ok    ${name}`);
  } catch (e) {
    failed++;
    console.log(`FAIL  ${name}\n      ${(e as Error).message}`);
  }
}
process.exit(failed ? 1 : 0);
