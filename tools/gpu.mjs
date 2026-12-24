import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, readdirSync, readFileSync, renameSync, rmSync, statSync, utimesSync, writeFileSync } from 'node:fs';
import { uptime } from 'node:os';

const script = `
Add-Type -TypeDefinition @'
using System; using System.Runtime.InteropServices;
public static class Dx {
  [StructLayout(LayoutKind.Sequential, CharSet=CharSet.Unicode)] public struct Desc {
    [MarshalAs(UnmanagedType.ByValTStr, SizeConst=128)] public string Name; public uint Vendor, Device, Sub, Rev;
    public UIntPtr Vram, Sys, Shared; public uint Lo; public int Hi; public uint Flags; }
  [ComImport, Guid("29038f61-3839-4626-91fd-086879011a05"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)] public interface IAdapter {
    void a(); void b(); void c(); void d(); void e(); void f(); void g(); void GetDesc1(out Desc d); }
  [ComImport, Guid("770aae78-f26f-4dba-a829-253c83d1b387"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)] public interface IFactory {
    void a(); void b(); void c(); void d(); void e(); void f(); void g(); void h(); void i();
    [PreserveSig] int EnumAdapters1(uint i, out IAdapter a); }
  [DllImport("dxgi.dll")] static extern int CreateDXGIFactory1(ref Guid id, out IFactory f);
  public static string List() { var id = new Guid("770aae78-f26f-4dba-a829-253c83d1b387"); IFactory f; CreateDXGIFactory1(ref id, out f);
    var s = ""; IAdapter a; for (uint i = 0; f.EnumAdapters1(i, out a) == 0; i++) { Desc d; a.GetDesc1(out d); s += d.Hi + "," + d.Lo + "|" + (d.Vram.ToUInt64() >> 20) + "|" + d.Name + "\\n"; } return s; } }
'@
[Dx]::List()`;

function adapters() {
  if (process.platform !== 'win32') return [];
  const out = execFileSync('powershell', ['-NoProfile', '-Command', script], { encoding: 'utf8' });
  return out.trim().split(/\r?\n/).filter(Boolean).map((l) => {
    const [luid, mb, name] = l.split('|');
    return { luid, mb: Number(mb), name };
  });
}

const KNOWN = '.cache/adapters.json';

function known() {
  const boot = Date.now() - uptime() * 1000;
  if (existsSync(KNOWN) && statSync(KNOWN).mtimeMs > boot) return JSON.parse(readFileSync(KNOWN, 'utf8'));
  const list = adapters();
  writeFileSync(KNOWN, JSON.stringify(list));
  return list;
}

export function gpuArgs() {
  const best = known().sort((a, b) => b.mb - a.mb)[0];
  return best && best.mb > 1024 ? [`--use-adapter-luid=${best.luid}`] : [];
}

export async function settled(root = 'public') {
  const busy = () => readdirSync(root, { recursive: true }).filter((f) => {
    if (f.startsWith('audio')) return false;
    const s = statSync(`${root}/${f}`, { throwIfNoEntry: false });
    return s?.isFile() && (s.size === 0 || Date.now() - s.mtimeMs < 1500);
  });
  for (let i = 0; i < 50 && busy().length; i++) await new Promise((r) => setTimeout(r, 1000));
}

const SLOTS = 3;
mkdirSync('.cache', { recursive: true });

const QUEUE = '.cache/queue';
mkdirSync(QUEUE, { recursive: true });

function living(pid) {
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
}

const age = (path) => Date.now() - (statSync(path, { throwIfNoEntry: false })?.mtimeMs ?? 0);

function abandoned(dir) {
  if (!existsSync(`${dir}/pid`)) return age(dir) > 5000;
  if (age(`${dir}/pid`) > 15 * 60000) return true;
  return !living(Number(readFileSync(`${dir}/pid`, 'utf8')));
}

function first(ticket) {
  for (const other of readdirSync(QUEUE).sort()) {
    if (other === ticket) return true;
    if (living(Number(other.split('_')[1])) && age(`${QUEUE}/${other}`) < 60000) return false;
    try {
      rmSync(`${QUEUE}/${other}`, { force: true });
    } catch {}
  }
  return true;
}

const LEAKED = 14e6;

function roomy() {
  if (process.platform !== 'win32') return;
  const held = Number(execFileSync('powershell', ['-NoProfile', '-Command', '(Get-Process -Id 4).HandleCount'], { encoding: 'utf8' }));
  if (held > LEAKED) throw new Error(`The Windows System process holds ${held} handles (limit 16.7 million). Restart the PC before more captures.`);
}

function take() {
  for (let i = 0; i < SLOTS; i++) {
    const dir = `.cache/slot_${i}`;
    try {
      if (existsSync(dir) && abandoned(dir)) rmSync(dir, { recursive: true, force: true });
      mkdirSync(dir);
      writeFileSync(`${dir}/pid`, String(process.pid));
      return dir;
    } catch {}
  }
}

export async function slot(count = 1) {
  roomy();
  const name = `${Math.round(performance.timeOrigin) - (process.env.MAIN ? 3600000 : process.env.FIRST ? 300000 : 0)}_${process.pid}_${Math.random()}`;
  let ticket = name;
  const held = [];
  writeFileSync(`${QUEUE}/${ticket}`, '');
  const free = () => {
    clearInterval(beat);
    for (const path of [`${QUEUE}/${ticket}`, ...held]) rmSync(path, { recursive: true, force: true });
  };
  process.once('exit', free);
  const beat = setInterval(() => {
    const now = new Date();
    for (const path of [`${QUEUE}/${ticket}`, ...held.map((dir) => `${dir}/pid`)]) if (existsSync(path)) utimesSync(path, now, now);
  }, 5000);
  beat.unref();
  while (held.length < count) {
    const dir = first(ticket) && take();
    if (!dir) {
      await new Promise((r) => setTimeout(r, 300));
      continue;
    }
    held.push(dir);
    if (ticket !== name) continue;
    renameSync(`${QUEUE}/${name}`, `${QUEUE}/0_${process.pid}`);
    ticket = `0_${process.pid}`;
  }
  rmSync(`${QUEUE}/${ticket}`, { force: true });
  return () => {
    process.off('exit', free);
    free();
  };
}
