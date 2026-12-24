import { readFileSync } from 'node:fs';
for (const f of process.argv.slice(2)) {
  const b = readFileSync(f);
  const j = JSON.parse(b.subarray(20, 20 + b.readUInt32LE(12)));
  console.log(f, (b.length / 1e6).toFixed(2) + 'MB', 'images', (j.images ?? []).map((i) => i.name + ':' + i.mimeType).join(' '), 'ext', (j.extensionsUsed ?? []).join());
  console.log('materials', (j.materials ?? []).map((m) => m.name).join(' '));
  for (const n of j.nodes) {
    if (n.mesh === undefined) { console.log('  -', n.name, n.translation?.map((v) => +v.toFixed(2)) ?? ''); continue; }
    const m = j.meshes[n.mesh];
    const s = m.primitives.map((p) => `${(j.accessors[p.indices]?.count ?? 0) / 3}t/${j.materials?.[p.material]?.name}`).join(' ');
    const a = j.accessors[m.primitives[0].attributes.POSITION];
    console.log('  *', n.name, s, Object.keys(m.primitives[0].attributes).join(), a.min.map((v) => +v.toFixed(2)).join(), '..', a.max.map((v) => +v.toFixed(2)).join());
  }
  if (j.animations) console.log('animations', j.animations.map((x) => x.name).join());
}
