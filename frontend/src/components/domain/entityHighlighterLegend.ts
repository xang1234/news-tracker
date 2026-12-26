export const ENTITY_COLORS: Record<string, string> = {
  TICKER: 'bg-sky-500/20 text-sky-300 border-sky-500/30',
  COMPANY: 'bg-emerald-500/20 text-emerald-300 border-emerald-500/30',
  PRODUCT: 'bg-violet-500/20 text-violet-300 border-violet-500/30',
  TECHNOLOGY: 'bg-amber-500/20 text-amber-300 border-amber-500/30',
  METRIC: 'bg-cyan-500/20 text-cyan-300 border-cyan-500/30',
};

export const ENTITY_LEGEND = [
  { type: 'TICKER', label: 'Ticker', color: ENTITY_COLORS.TICKER },
  { type: 'COMPANY', label: 'Company', color: ENTITY_COLORS.COMPANY },
  { type: 'PRODUCT', label: 'Product', color: ENTITY_COLORS.PRODUCT },
  { type: 'TECHNOLOGY', label: 'Technology', color: ENTITY_COLORS.TECHNOLOGY },
  { type: 'METRIC', label: 'Metric', color: ENTITY_COLORS.METRIC },
];
