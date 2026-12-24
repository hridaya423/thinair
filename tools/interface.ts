import { readFileSync, writeFileSync } from 'node:fs';

const SHEETS = [['Terrain and textures', 'terrain'], ['Village', 'village'], ['Trees', 'trees'], ['Start hut', 'start'], ['Rider', 'rider'], ['Type', 'fonts'], ['Music', 'music'], ['Sound', 'sfx', 'race-audio']];
const LINK = /https?:\/\/[^\s,|)]+/;

export function credits() {
  return SHEETS.map(([title, ...files]) => {
    const text = files.map((file) => readFileSync(`docs/credits/${file}.md`, 'utf8').replace(/\r/g, '')).join('\n');
    const rows = text.split('\n').filter((l) => l.startsWith('|')).map((l) => l.split('|').slice(1, -1).map((c) => c.trim().replaceAll('`', '')));
    const items = rows.flatMap((r, i) => {
      if (r[0].startsWith('---') || rows[i + 1]?.[0].startsWith('---')) return [];
      if (r.length === 5) return [{ text: `${r[1]}, ${r[2]}`, url: r[3], licence: r[4] }];
      return r.length === 3 && r[2] ? [{ text: r[1], url: r[1].match(LINK)?.[0] ?? '', licence: r[2] }] : [];
    });
    const clean = items.map(({ text, url, licence }) => [text.replace(LINK, '').replace(/, ,|,\s*$/g, ',').replace(/,\s*$/, '').trim(), url.match(LINK)?.[0] ?? '', licence]);
    return { title, items: [...new Map(clean.map((c) => [c.join(), c])).values()] };
  }).filter((s) => s.items.length);
}

if (import.meta.main) writeFileSync('public/credits.json', JSON.stringify(credits()));
