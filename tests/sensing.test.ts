import { describe, expect, it } from 'vitest';
import { DEFAULT_BASELINE, TRIGGERS } from '../src/config';
import { Calibrator, normalize } from '../src/sensing/calibrator';
import { eyeAspectRatio, eulerFromMatrix, type Pt } from '../src/sensing/features';
import { SensingEngine } from '../src/sensing/SensingEngine';
import { SignalEngine } from '../src/sensing/signals';
import { OverrideFeatureSource, resolveModelPath } from '../src/sensing/sources';
import { TriggerPolicy } from '../src/sensing/triggerPolicy';
import type { FaceFeatureSource, RawFeatures } from '../src/types';

const B = DEFAULT_BASELINE;
const rest = (o: Partial<RawFeatures> = {}): RawFeatures => ({
  facePresent: true,
  ...B.median,
  ...o,
});
const DT = 1000 / 15;

function run(engine: SignalEngine, ms: number, f: (t: number) => RawFeatures, t0 = 0) {
  let out = engine.update(f(t0), t0);
  for (let t = t0 + DT; t <= t0 + ms; t += DT) out = engine.update(f(t), t);
  return out;
}

describe('features', () => {
  it('computes EAR per Soukupová & Čech', () => {
    const lm: Pt[] = [];
    // p1..p6 at indices 0..5: width 4, vertical gaps 1 and 1 => EAR = (1+1)/(2*4) = 0.25
    lm[0] = { x: 0, y: 0 }; lm[1] = { x: 1, y: -0.5 }; lm[2] = { x: 3, y: -0.5 };
    lm[3] = { x: 4, y: 0 }; lm[4] = { x: 3, y: 0.5 }; lm[5] = { x: 1, y: 0.5 };
    expect(eyeAspectRatio(lm, [0, 1, 2, 3, 4, 5])).toBeCloseTo(0.25);
  });

  it('extracts zero angles from identity matrix', () => {
    const e = eulerFromMatrix([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    expect(Math.abs(e.yaw)).toBeLessThan(1e-9);
    expect(Math.abs(e.pitch)).toBeLessThan(1e-9);
  });
});

describe('calibration', () => {
  it('uses medians, drops blinks and posture outliers', () => {
    const c = new Calibrator(5000);
    c.start(0);
    let t = 0;
    for (let i = 0; i < 75; i++, t += DT) {
      const blink = i % 15 === 0;
      const shift = i === 40;
      c.add(rest({ browDown: 0.1 + (i % 3) * 0.01, eyeBlink: blink ? 0.9 : 0.05, headYaw: shift ? 40 : 2 }), t);
    }
    expect(c.isDone(t)).toBe(true);
    const b = c.finalize();
    expect(b.source).toBe('calibrated');
    expect(b.median.headYaw).toBeCloseTo(2);
    expect(b.median.browDown).toBeCloseTo(0.11, 2);
    expect(b.framesUsed).toBeLessThan(75);
    expect(b.quality).toBe('good');
    // Natural facial structure: a user whose resting brow is low scores ~0 at rest.
    expect(normalize(rest({ browDown: 0.11 }), b).browDown).toBeCloseTo(0, 0);
  });

  it('falls back to defaults with no face', () => {
    const c = new Calibrator(1000);
    c.start(0);
    for (let i = 0; i < 20; i++) c.add({ ...rest(), facePresent: false }, i * DT);
    expect(c.finalize().source).toBe('default');
  });
});

describe('confusionScore', () => {
  const frown = (_t: number) => rest({ browDown: B.median.browDown + 4 * B.sigma.browDown, eyeSquint: B.median.eyeSquint + 3 * B.sigma.eyeSquint });

  it('stays low at rest', () => {
    const e = new SignalEngine(B);
    expect(run(e, 10_000, () => rest()).confusionScore).toBeLessThan(0.1);
  });

  it('rises with sustained AU4+AU7 while attending', () => {
    const e = new SignalEngine(B);
    run(e, 2000, () => rest());
    expect(run(e, 10_000, frown, 2000).confusionScore).toBeGreaterThan(0.75);
  });

  it('ignores a momentary twitch', () => {
    const e = new SignalEngine(B);
    run(e, 3000, () => rest());
    const out = run(e, 300, frown, 3000);
    expect(out.confusionScore).toBeLessThan(0.15);
  });

  it('is suppressed by the attention gate', () => {
    const e = new SignalEngine(B);
    const away = (t: number) => ({ ...frown(t), headYaw: 40 });
    expect(run(e, 10_000, away).confusionScore).toBeLessThan(0.05);
  });

  it('is suppressed by smiling', () => {
    const e = new SignalEngine(B);
    const s = (t: number) => ({ ...frown(t), smile: B.median.smile + 6 * B.sigma.smile });
    expect(run(e, 10_000, s).confusionScore).toBeLessThan(0.3);
  });
});

describe('driftScore', () => {
  it('ignores brief note-taking glances', () => {
    const e = new SignalEngine(B);
    // 1.2 s down-glance every 5 s
    const f = (t: number) => (t % 5000 < 1200 ? rest({ headPitch: B.median.headPitch - 30 }) : rest());
    expect(run(e, 30_000, f).driftScore).toBeLessThan(0.15);
  });

  it('rises with sustained head aversion', () => {
    const e = new SignalEngine(B);
    run(e, 5000, () => rest());
    expect(run(e, 10_000, () => rest({ headYaw: 45 }), 5000).driftScore).toBeGreaterThan(0.6);
  });

  it('rises when face leaves the frame', () => {
    const e = new SignalEngine(B);
    run(e, 5000, () => rest());
    expect(run(e, 10_000, () => ({ ...rest(), facePresent: false }), 5000).driftScore).toBeGreaterThan(0.6);
  });

  it('does not count normal blinks toward PERCLOS', () => {
    const e = new SignalEngine(B);
    // 200 ms blink every 3 s
    const f = (t: number) => (t % 3000 < 200 ? rest({ ear: 0.02, eyeBlink: 0.95 }) : rest());
    const out = run(e, 60_000, f);
    expect(out.channels.perclos).toBe(0);
    expect(out.driftScore).toBeLessThan(0.05);
  });

  it('fires on a long eye closure (dozing)', () => {
    const e = new SignalEngine(B);
    run(e, 10_000, () => rest());
    const out = run(e, 4000, () => rest({ ear: 0.02, eyeBlink: 0.95 }), 10_000);
    expect(out.channels.longClosure).toBe(1);
    expect(out.driftScore).toBeGreaterThan(0.6);
  });
});

describe('trigger policy', () => {
  const step = (p: TriggerPolicy, t: number, c: number, d: number, att = true, words = 100) =>
    p.step({ t, confusion: c, drift: d, attending: att, clarifyWords: words });

  it('fires CLARIFY only after sustained confusion, then cools down', () => {
    const p = new TriggerPolicy();
    p.activate();
    let fired: number[] = [];
    for (let t = 0; t < 20_000; t += DT) if (step(p, t, 0.7, 0)?.type === 'CLARIFY') fired.push(t);
    expect(fired.length).toBe(1);
    expect(fired[0]).toBeGreaterThanOrEqual(TRIGGERS.clarifySustainMs * 0.95);
    expect(p.state).toBe('COOLDOWN');
  });

  it('does not fire CLARIFY without transcript context', () => {
    const p = new TriggerPolicy();
    p.activate();
    for (let t = 0; t < 20_000; t += DT) expect(step(p, t, 0.9, 0, true, 3)).toBeNull();
  });

  it('fires RECAP when the user returns after a confirmed drift', () => {
    const p = new TriggerPolicy();
    p.activate();
    let t = 0;
    for (; t < 2000; t += DT) step(p, t, 0, 0);
    for (; t < 22_000; t += DT) expect(step(p, t, 0, 0.8, false)).toBeNull();
    let d = null;
    for (; t < 26_000 && !d; t += DT) d = step(p, t, 0, 0.2, true);
    expect(d?.type).toBe('RECAP');
    expect(d!.windowStart).toBeLessThan(2000);
    expect(d!.driftDurationMs).toBeGreaterThan(19_000);
  });

  it('ignores short drifts', () => {
    const p = new TriggerPolicy();
    p.activate();
    let t = 0;
    for (; t < 4000; t += DT) step(p, t, 0, 0.8, false);
    for (; t < 10_000; t += DT) expect(step(p, t, 0, 0.1, true)).toBeNull();
  });

  it('generates an early held RECAP during a long drift', () => {
    const p = new TriggerPolicy();
    p.activate();
    let early = null;
    for (let t = 0; t < 50_000 && !early; t += DT) early = step(p, t, 0, 0.9, false);
    expect(early?.holdUntilReturn).toBe(true);
  });

  it('rate-limits manual requests', () => {
    const p = new TriggerPolicy();
    p.activate();
    expect(p.manual('CLARIFY', 0, { confusion: 0, drift: 0 })?.manual).toBe(true);
    expect(p.manual('CLARIFY', 1000, { confusion: 0, drift: 0 })).toBeNull();
    expect(p.manual('CLARIFY', 6000, { confusion: 0, drift: 0 })).not.toBeNull();
  });
});

describe('model path resolution', () => {
  const local = '/models/face_landmarker.task';
  const remote = 'https://example.test/face_landmarker.task';

  it('falls back to remote when dev server serves SPA HTML with 200 OK', async () => {
    const fakeFetch = (async () =>
      new Response('<!doctype html><html><body>Toffee</body></html>', {
        status: 200,
        headers: { 'content-type': 'text/html; charset=utf-8' },
      })) as unknown as typeof fetch;
    expect(await resolveModelPath(fakeFetch, local, remote)).toBe(remote);
  });

  it('falls back to remote when local response is 200 OK non-ZIP binary', async () => {
    const fakeFetch = (async () =>
      new Response(new Uint8Array([0x3c, 0x21, 0x64, 0x6f]), {
        status: 200,
        headers: { 'content-type': 'application/octet-stream' },
      })) as unknown as typeof fetch;
    expect(await resolveModelPath(fakeFetch, local, remote)).toBe(remote);
  });

  it('falls back to remote on 404', async () => {
    const fakeFetch = (async () => new Response('not found', { status: 404 })) as unknown as typeof fetch;
    expect(await resolveModelPath(fakeFetch, local, remote)).toBe(remote);
  });

  it('uses local model when response starts with ZIP magic bytes', async () => {
    const fakeFetch = (async () =>
      new Response(new Uint8Array([0x50, 0x4b, 0x03, 0x04, 0x14, 0x00]), {
        status: 206,
        headers: { 'content-type': 'application/octet-stream' },
      })) as unknown as typeof fetch;
    expect(await resolveModelPath(fakeFetch, local, remote)).toBe(local);
  });
});

describe('SensingEngine calibration guards', () => {
  it('refuses to calibrate when using synthetic override source', () => {
    let calCalls = 0;
    const engine = new SensingEngine(new OverrideFeatureSource(), {
      clarifyWords: () => 0,
      onCalibration: () => calCalls++,
    });
    expect(engine.calibrate(5000)).toBe(false);
    expect(calCalls).toBe(0);
  });

  it('stops a failing camera source and cancels calibration on source switch', async () => {
    let stopped = false;
    const failingCamera: FaceFeatureSource = {
      kind: 'camera',
      start: async () => {
        throw new Error('model failed');
      },
      stop: () => {
        stopped = true;
      },
      sample: () => null,
    };
    const okCamera: FaceFeatureSource = {
      kind: 'camera',
      start: async () => {},
      stop: () => {},
      sample: () => rest(),
    };
    const engine = new SensingEngine(okCamera, { clarifyWords: () => 0 });
    expect(engine.calibrate(5000)).toBe(true);
    expect(engine.policy.state).toBe('CALIBRATING');

    await engine.setSource(new OverrideFeatureSource());
    expect(engine.policy.state).toBe('ACTIVE');

    await expect(engine.setSource(failingCamera)).rejects.toThrow('model failed');
    expect(stopped).toBe(true);
  });
});
