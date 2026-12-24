const ride = (type, value = 1, label = '') => ({ type: 'ride', event: { type, value, label, side: 1 } });
const air = { mode: 'air', speed: 42 };
const snow = { mode: 'snow', speed: 31, hard: 0.58 };
const track = (name, frame) => ({ name, frame });
export const reel = [
  { tap: 'ui_move' }, { tap: 'ui_select' }, { type: 'doors' }, { type: 'count', n: 3 }, { type: 'count', n: 0 },
  { type: 'launch', grade: 'perfect' },
  track('packed', snow), track('powder', { ...snow, hard: 0.1 }), track('ice', { ...snow, hard: 1 }),
  track('edge', { ...snow, steer: 1, slip: 0.05 }), track('skid', { ...snow, steer: 0.21, slip: 0.85 }), ride('carve'), ride('pop'), { name: 'takeoff', frame: snow, transition: air },
  ...[40, 80, 100, 120, 160, 180, 200].map(v => track('air' + v, { ...air, speed: v / 3.6 })),
  ride('trick'), ride('trickDone'), ride('touch', 2), ride('land', 7), ride('heavy', 14), ride('land', 5, 'roof'),
  { type: 'near', label: 'flex', gap: 1.5, side: -1 }, { type: 'near', label: 'flex', gap: 0.1, side: 1 },
  { type: 'clip', vx: 36, vz: 0 }, { type: 'burst' }, ride('brush'), ride('glance', 7),
  ride('wallOn'), track('wall', { ...air, mode: 'wall', gap: 0.3, side: -1 }), { name: 'wallOff', frame: { ...air, mode: 'wall' }, transition: air },
  ride('cableOn'), track('cable', { ...air, mode: 'cable' }), { name: 'cableOff', frame: { ...air, mode: 'cable' }, transition: air },
  track('tunnel', { ...air, tube: true }), track('chair', { s: 2200 }),
  ...['t02', 't04', 't05'].map(id => ({ type: 'landmark', mark: { id, x: 1, y: 0, z: -3 } })),
  { type: 'wake', x: 1, y: 2, z: -2, order: 0 }, { type: 'bell', x: 1, y: 0, z: -2 }, { type: 'empty' }, { type: 'full' },
  { type: 'call', light: 1 }, { type: 'leap' }, { name: 'rival snow', frame: air, rival: 'snow' }, { name: 'rival wing', frame: air, rival: 'air' }, { type: 'pass', bib: 1, x: 2, y: 0, z: 1 },
  { type: 'lost', bib: 1, x: -2, y: 0, z: 1 }, { type: 'flock' }, ride('crash', 22), { type: 'respawn' },
  track('tear', { ...snow, tear: 1 }), track('slab', { fear: 0.1, s: 3520 }),
  track('avalanche', { fear: 1, s: 3800 }), { type: 'caught' }, { name: 'finish' },
];
