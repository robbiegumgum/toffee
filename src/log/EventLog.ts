// Structured in-memory session log, kept ready for a future export feature (no export UI now).
import type { LogEvent } from '../types';

export class EventLog {
  readonly events: LogEvent[] = [];
  private listeners = new Set<(e: LogEvent) => void>();

  push(e: LogEvent): void {
    this.events.push(e);
    this.listeners.forEach((l) => l(e));
  }

  onEvent(l: (e: LogEvent) => void): () => void {
    this.listeners.add(l);
    return () => this.listeners.delete(l);
  }

  ofKind<K extends LogEvent['kind']>(kind: K): Extract<LogEvent, { kind: K }>[] {
    return this.events.filter((e): e is Extract<LogEvent, { kind: K }> => e.kind === kind);
  }

  /** JSON snapshot (for console inspection / a future export feature). */
  toJSON(): string {
    return JSON.stringify(this.events);
  }
}
