import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import { api } from '@/api/http';
import { queryKeys } from '@/api/queryKeys';

// ── Filter params sent to GET /alerts ──

export interface AlertFilters {
  severity?: string;
  trigger_type?: string;
  theme_id?: string;
  subject_type?: string;
  acknowledged?: boolean;
  limit?: number;
  offset?: number;
}

// ── Alert item ──

// One document that contributed to the metric that fired the alert (o59.2).
export interface AlertEvidenceDocument {
  document_id: string;
  timestamp: string;
  platform: string | null;
  sentiment_contribution: number;
  volume_contribution: number;
}

// The "receipt": docs that caused a theme-metric alert. Optional + loosely
// shaped so the UI degrades gracefully when the field is absent or empty.
export interface AlertSupportingEvidence {
  source?: string;
  window_days?: number;
  documents?: AlertEvidenceDocument[];
}

export interface AlertItem {
  alert_id: string;
  theme_id: string;
  subject_type: string;
  subject_id: string;
  trigger_type: string;
  severity: string;
  conviction_score: number | null;
  title: string;
  message: string;
  trigger_data: Record<string, unknown>;
  supporting_evidence?: AlertSupportingEvidence;
  acknowledged: boolean;
  created_at: string;
}

export interface AlertsResponse {
  alerts: AlertItem[];
  total: number;
  latency_ms: number;
}

export interface AlertAcknowledgeResponse {
  alert_id: string;
  acknowledged: boolean;
  latency_ms: number;
}

// ── Hooks ──

export function useAlerts(filters?: AlertFilters) {
  return useQuery({
    queryKey: queryKeys.alerts(filters as Record<string, unknown>),
    queryFn: async ({ signal }): Promise<AlertsResponse> => {
      const params: Record<string, unknown> = {};
      if (filters) {
        if (filters.severity) params.severity = filters.severity;
        if (filters.trigger_type) params.trigger_type = filters.trigger_type;
        if (filters.theme_id) params.theme_id = filters.theme_id;
        if (filters.subject_type) params.subject_type = filters.subject_type;
        if (filters.acknowledged != null) params.acknowledged = filters.acknowledged;
        if (filters.limit != null) params.limit = filters.limit;
        if (filters.offset != null) params.offset = filters.offset;
      }
      const { data } = await api.get<AlertsResponse>('/alerts', { params, signal });
      return data;
    },
    staleTime: 15_000,
    retry: 1,
  });
}

export function useAcknowledgeAlert() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: async (alertId: string): Promise<AlertAcknowledgeResponse> => {
      const { data } = await api.patch<AlertAcknowledgeResponse>(
        `/alerts/${alertId}/acknowledge`,
      );
      return data;
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['alerts'] });
    },
  });
}
