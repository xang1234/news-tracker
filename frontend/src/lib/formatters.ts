const DATE_ONLY_RE = /^(\d{4})-(\d{2})-(\d{2})$/;

function parseTimestampMs(isoDate: string): number {
  const dateOnly = DATE_ONLY_RE.exec(isoDate);
  if (dateOnly) {
    return new Date(Number(dateOnly[1]), Number(dateOnly[2]) - 1, Number(dateOnly[3])).getTime();
  }
  return Date.parse(isoDate);
}

/** Fast relative time matching date-fns phrasing: "3 minutes ago", "about 1 hour ago" */
export function timeAgo(isoDate: string | null | undefined): string {
  if (!isoDate) return '—';
  const ms = parseTimestampMs(isoDate);
  if (Number.isNaN(ms)) return isoDate;

  const diffSec = Math.round((Date.now() - ms) / 1000);
  const isFuture = diffSec < 0;
  const absSec = Math.abs(diffSec);

  let label: string;
  if (absSec < 30) {
    label = 'less than a minute';
  } else if (absSec < 90) {
    label = '1 minute';
  } else if (absSec < 2700) {
    label = `${Math.round(absSec / 60)} minutes`;
  } else if (absSec < 5400) {
    label = 'about 1 hour';
  } else if (absSec < 86400) {
    label = `about ${Math.round(absSec / 3600)} hours`;
  } else if (absSec < 151200) {
    label = '1 day';
  } else if (absSec < 2592000) {
    label = `${Math.round(absSec / 86400)} days`;
  } else if (absSec < 3888000) {
    label = 'about 1 month';
  } else if (absSec < 5184000) {
    label = 'about 2 months';
  } else if (absSec < 31536000) {
    label = `${Math.max(1, Math.round(absSec / 2592000))} months`;
  } else if (absSec < 47088000) {
    label = 'about 1 year';
  } else {
    label = `about ${Math.round(absSec / 31536000)} years`;
  }

  return isFuture ? `in ${label}` : `${label} ago`;
}

function pad2(n: number): string {
  return n < 10 ? `0${n}` : `${n}`;
}

/** Absolute date: "2026-02-10 14:30" */
export function formatDate(isoDate: string | null | undefined): string {
  if (!isoDate) return '—';
  const ms = parseTimestampMs(isoDate);
  if (Number.isNaN(ms)) return isoDate;
  const d = new Date(ms);
  return `${d.getFullYear()}-${pad2(d.getMonth() + 1)}-${pad2(d.getDate())} ${pad2(d.getHours())}:${pad2(d.getMinutes())}`;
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
