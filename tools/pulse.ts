import { START } from '../src/game/course';
import { type Habits, Pilot } from '../src/game/pilot';
import { type LampField, Ride } from '../src/game/ride';
import { Flight } from '../src/rider/flight';
import { headless } from './headless';

export const dark: LampField = { forNear: () => {}, light: () => false, isLit: () => true, seeds: [] };
const DT = 1 / 120;

if (import.meta.main) {
  const { ground, course } = headless();
  const riders: Partial<Habits>[] = [{ bold: 0.15, drift: 0.6, height: 2.6, burn: 0.95 }, {}, { bold: 0.8, drift: 0.2, height: 1.1, burn: 0.4 }];
  for (const habits of riders) {
    const ride = new Ride(new Flight(ground.field, ground.obstacles), course, dark, []);
    const f = ride.flight;
    const pilot = new Pilot(course, habits);
    ride.start(START, 8);
    const log: string[] = [];
    const count: Record<string, number> = {};
    const time: Record<string, number> = {};
    let quiet = 0;
    let longest = [0, 0];
    let turns = 0;
    let before = 0;
    let changes = 0;
    let was = f.mode;
    let mark = START;
    while (ride.time < 160 && !course.finished(f.pos)) {
      const c = pilot.update(f, ride.s, DT, ride.light);
      ride.step(DT, c, ride.time);
      if (pilot.calling && ride.call(ride.time)) log.push(`[${ride.time.toFixed(1)} BURN ${(ride.burning).toFixed(1)}]`);
      time[f.mode] = (time[f.mode] ?? 0) + DT;
      quiet += DT;
      if (f.mode !== was) {
        changes++;
        was = f.mode;
      }
      if (Math.abs(c.steer) > 0.45 && Math.sign(c.steer) !== before) {
        before = Math.sign(c.steer);
        turns++;
        quiet = 0;
      }
      for (const cue of ride.cues) {
        if (cue.type !== 'ride') continue;
        const { type, label, value } = cue.event;
        const name = label && !/^-?\d+$/.test(label) ? `${type}:${label}` : type;
        count[name] = (count[name] ?? 0) + 1;
        log.push(`${ride.time.toFixed(1)} s${Math.round(ride.s)} ${name} ${value.toFixed(1)}`);
        quiet = 0;
      }
      ride.cues.length = 0;
      if (quiet > longest[0]) longest = [quiet, ride.s];
      if (ride.s >= mark) {
        log.push(`\n--- s${mark} ${ride.time.toFixed(1)}s v${f.speed.toFixed(0)} h${f.altitude.toFixed(1)} side${f.sideGap.toFixed(1)} light${ride.light.toFixed(2)}`);
        mark += 100;
      }
    }
    const events = Object.values(count).reduce((a, b) => a + b, 0) + turns;
    if (process.argv.includes('log')) console.log(log.join(' | '));
    console.log(JSON.stringify(habits), `time ${ride.time.toFixed(1)} top ${ride.topSpeed.toFixed(0)} m/s | event every ${(ride.time / events).toFixed(2)} s, longest hole ${longest[0].toFixed(1)} s at s${Math.round(longest[1])} | gap<5m ${Math.round((ride.close / ride.time) * 100)}% | changes ${changes} air ${Math.round(((time.air ?? 0) / ride.time) * 100)}% | crashes ${ride.crashes} calls ${ride.calls}`);
    console.log('  ', JSON.stringify(count), 'turns', turns);
  }
}
