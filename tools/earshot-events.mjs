export function migrateTrace(frames) {
  for (const frame of frames) {
    const events = frame.events;
    const old = events.find(c => c.type === 'ride' && c.event.type === 'near');
    if (!old) continue;
    const labels = events.filter(c => c.type === 'ride' && c.event.type === 'near');
    for (const cue of events) {
      if (cue.type === 'near') cue.label ??= labels.shift()?.event.label ?? '';
    }
    frame.events = events.filter(c => c.type !== 'ride' || c.event.type !== 'near');
  }
  return frames;
}
