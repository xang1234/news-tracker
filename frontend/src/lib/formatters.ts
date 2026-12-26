import { format, formatDistanceToNow, parseISO } from 'date-fns';

// The ISO 8601 shapes the API emits. Anything else, and anything outside the
// two-month window below, goes through date-fns exactly as before.
const ISO_RE = /^[1-9]\d{3}-\d\d-\d\d(?:[T ]\d\d:\d\d(?::\d\d(?:\.\d+)?)?(?:Z|[+-]\d\d:\d\d)?)?$/;
const DAYS_IN_MONTH = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
const MINUTES_IN_DAY = 1440;
const MINUTES_IN_MONTH = 43200;

/** Two ASCII digits at `i`, already validated by ISO_RE. */
function digits2(s: string, i: number): number {
  return (s.charCodeAt(i) - 48) * 10 + s.charCodeAt(i + 1) - 48;
}

/** Same result as `+parseISO(s)` for strings matching ISO_RE; `null` means "ask date-fns". */
function parseIsoMs(s: string): number | null {
  if (!ISO_RE.test(s)) return null;
  const year = digits2(s, 0) * 100 + digits2(s, 2);
  const month = digits2(s, 5) - 1;
  const day = digits2(s, 8);
  let end = s.length;
  let offsetMs: number | null = null;
  if (s[end - 1] === 'Z') {
    offsetMs = 0;
    end -= 1;
  } else if (end - 6 > 10 && (s[end - 6] === '+' || s[end - 6] === '-')) {
    const offsetMinutes = digits2(s, end - 2);
    if (offsetMinutes > 59) return null;
    offsetMs = (s[end - 6] === '+' ? -1 : 1) * (digits2(s, end - 5) * 3_600_000 + offsetMinutes * 60_000);
    end -= 6;
  }
  const hours = end > 10 ? digits2(s, 11) : 0;
  const minutes = end > 10 ? digits2(s, 14) : 0;
  const seconds = end > 16 ? parseFloat(s.slice(17, end)) : 0;
  const leap = year % 4 === 0 && (year % 100 !== 0 || year % 400 === 0);
  const maxDay = month === 1 && leap ? 29 : DAYS_IN_MONTH[month];
  if (month > 11 || day < 1 || day > maxDay || hours > 23 || minutes > 59 || seconds >= 60) {
    return null;
  }
  // Mirrors parseISO's float arithmetic so fractional seconds truncate identically.
  const time = hours * 3_600_000 + minutes * 60_000 + seconds * 1000;
  const utc = Date.UTC(year, month, day) + time;
  if (offsetMs != null) return Math.trunc(utc + offsetMs);
  const wall = new Date(utc);
  const local = new Date(0);
  local.setFullYear(wall.getUTCFullYear(), wall.getUTCMonth(), wall.getUTCDate());
  local.setHours(wall.getUTCHours(), wall.getUTCMinutes(), wall.getUTCSeconds(), wall.getUTCMilliseconds());
  return local.getTime();
}

function plural(count: number, one: string, other: string): string {
  return count === 1 ? one : other.replace('{{count}}', String(count));
}

/**
 * date-fns `formatDistance` (en-US, no includeSeconds) for distances under two
 * months; `null` beyond that, where date-fns needs calendar-month math.
 */
function shortDistance(ms: number, now: number): string | null {
  const later = Math.max(ms, now);
  const earlier = Math.min(ms, now);
  const seconds = Math.trunc((later - earlier) / 1000);
  const offsetSeconds =
    (new Date(later).getTimezoneOffset() - new Date(earlier).getTimezoneOffset()) * 60;
  const minutes = Math.round((seconds - offsetSeconds) / 60);
  if (minutes < 45) {
    return minutes === 0 ? 'less than a minute' : plural(minutes, '1 minute', '{{count}} minutes');
  }
  if (minutes < 90) return 'about 1 hour';
  if (minutes < MINUTES_IN_DAY) {
    return plural(Math.round(minutes / 60), 'about 1 hour', 'about {{count}} hours');
  }
  if (minutes < 2520) return '1 day';
  if (minutes < MINUTES_IN_MONTH) {
    return plural(Math.round(minutes / MINUTES_IN_DAY), '1 day', '{{count}} days');
  }
  if (minutes < MINUTES_IN_MONTH * 2) {
    return plural(Math.round(minutes / MINUTES_IN_MONTH), 'about 1 month', 'about {{count}} months');
  }
  return null;
}

/** Relative time: "3 minutes ago". Output is identical to date-fns `formatDistanceToNow`. */
export function timeAgo(isoDate: string | null | undefined): string {
  if (!isoDate) return '—';
  const ms = parseIsoMs(isoDate);
  if (ms != null) {
    const now = Date.now();
    const label = shortDistance(ms, now);
    if (label != null) return ms > now ? `in ${label}` : `${label} ago`;
  }
  try {
    return formatDistanceToNow(parseISO(isoDate), { addSuffix: true });
  } catch {
    return isoDate;
  }
}

function pad2(n: number): string {
  return n < 10 ? `0${n}` : `${n}`;
}

/** Absolute date: "2026-02-10 14:30". Output is identical to date-fns `format`. */
export function formatDate(isoDate: string | null | undefined): string {
  if (!isoDate) return '—';
  const ms = parseIsoMs(isoDate);
  if (ms != null) {
    const d = new Date(ms);
    return `${d.getFullYear()}-${pad2(d.getMonth() + 1)}-${pad2(d.getDate())} ${pad2(d.getHours())}:${pad2(d.getMinutes())}`;
  }
  try {
    return format(parseISO(isoDate), 'yyyy-MM-dd HH:mm');
  } catch {
    return isoDate;
  }
}

/** Format a float as percentage: 0.873 → "87.3%" */
export function pct(value: number | null | undefined, decimals = 1): string {
  if (value == null) return '—';
  return `${(value * 100).toFixed(decimals)}%`;
}

/** Format milliseconds as latency: 123.4 → "123ms" */
export function latency(ms: number | null | undefined): string {
  if (ms == null) return '—';
  if (ms < 1) return '<1ms';
  return `${Math.round(ms)}ms`;
}

/** Truncate text with ellipsis */
export function truncate(text: string, maxLength: number): string {
  if (text.length <= maxLength) return text;
  return text.slice(0, maxLength) + '...';
}

/** Humanize a snake_case string: "adverse_drift" → "Adverse Drift" */
export function humanize(snakeCase: string): string {
  return snakeCase
    .split('_')
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
    .join(' ');
}

/**
 * Derive a human-readable trust verdict + badge styling from an assertion's
 * reconciliation state. Contradiction dominates; otherwise corroboration is
 * graded by support count and source diversity.
 */
export interface AssertionVerdict {
  label: string;
  className: string;
}

export function assertionVerdict(a: {
  status: string;
  support_count: number;
  contradiction_count: number;
  source_diversity: number;
}): AssertionVerdict {
  if (a.status === 'disputed') {
    return { label: 'Disputed', className: 'bg-red-500/20 text-red-400' };
  }
  if (a.contradiction_count > 0) {
    return { label: 'Contested', className: 'bg-amber-500/20 text-amber-400' };
  }
  if (a.support_count >= 2 && a.source_diversity >= 2) {
    return {
      label: `Corroborated · ${a.source_diversity} sources`,
      className: 'bg-emerald-500/20 text-emerald-400',
    };
  }
  if (a.support_count >= 2) {
    return { label: 'Supported', className: 'bg-emerald-500/20 text-emerald-300' };
  }
  return { label: 'Unverified', className: 'bg-slate-500/20 text-slate-400' };
}

/** Badge for how a briefing/answer was produced: LLM-synthesized vs templated fallback. */
export function generatedByBadge(method: 'llm' | 'template'): AssertionVerdict {
  return method === 'llm'
    ? { label: 'AI-generated', className: 'bg-violet-500/20 text-violet-300' }
    : { label: 'Templated', className: 'bg-cyan-500/20 text-cyan-300' };
}
