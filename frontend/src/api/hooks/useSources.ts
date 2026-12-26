import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import { api } from '@/api/http';
import { queryKeys } from '@/api/queryKeys';

// ── Types ──

export interface SourceFilters {
  platform?: string;
  search?: string;
  active_only?: boolean;
  limit?: number;
  offset?: number;
}

export interface SourceItem {
  platform: string;
  identifier: string;
  display_name: string;
  description: string;
  is_active: boolean;
  metadata: Record<string, unknown>;
  created_at: string | null;
  updated_at: string | null;
}

export interface SourcesListResponse {
  sources: SourceItem[];
  total: number;
  has_more: boolean;
  latency_ms: number;
}

export interface RssSourceHealthItem {
  slug: string;
  name: string;
  url: string;
  category: string;
  is_active: boolean;
  status: string;
  is_producing: boolean;
  recent_document_count: number;
  last_fetch_at: string | null;
  last_success_at: string | null;
  last_error_at: string | null;
  last_error: string;
  health_status: string;
}

export interface RssSourceHealthResponse {
  feeds: RssSourceHealthItem[];
  total: number;
  latency_ms: number;
}

export interface CreateSourcePayload {
  platform: string;
  identifier: string;
  display_name?: string;
  description?: string;
  metadata?: Record<string, unknown>;
}

export interface UpdateSourcePayload {
  platform: string;
  identifier: string;
  display_name?: string;
  description?: string;
  is_active?: boolean;
  metadata?: Record<string, unknown>;
}

export interface BulkCreateSourcesPayload {
  platform: string;
  identifiers: string[];
}

export interface BulkCreateSourcesResponse {
  created: number;
  skipped: number;
  total: number;
  latency_ms: number;
}

// ── Hooks ──

export function useSources(filters?: SourceFilters, enabled = true) {
  return useQuery({
    queryKey: queryKeys.sources(filters as Record<string, unknown>),
    enabled,
    queryFn: async ({ signal }): Promise<SourcesListResponse> => {
      const params: Record<string, unknown> = {};
      if (filters) {
        if (filters.platform) params.platform = filters.platform;
        if (filters.search) params.search = filters.search;
        if (filters.active_only) params.active_only = filters.active_only;
        if (filters.limit != null) params.limit = filters.limit;
        if (filters.offset != null) params.offset = filters.offset;
      }
      const { data } = await api.get<SourcesListResponse>('/sources', { params, signal });
      return data;
    },
    staleTime: 15_000,
    retry: 1,
  });
}

export function useRssSourceHealth(enabled = true) {
  return useQuery({
    queryKey: queryKeys.rssSourceHealth(),
    queryFn: async ({ signal }): Promise<RssSourceHealthResponse> => {
      const { data } = await api.get<RssSourceHealthResponse>('/sources/rss/health', { signal });
      return data;
    },
    enabled,
    staleTime: 15_000,
    retry: 1,
  });
}

export function useCreateSource() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: async (payload: CreateSourcePayload): Promise<SourceItem> => {
      const { data } = await api.post<SourceItem>('/sources', payload);
      return data;
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['sources'] });
      queryClient.invalidateQueries({ queryKey: queryKeys.rssSourceHealth() });
    },
  });
}

export function useUpdateSource() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: async (payload: UpdateSourcePayload): Promise<SourceItem> => {
      const { platform, identifier, ...body } = payload;
      const { data } = await api.put<SourceItem>(
        `/sources/${encodeURIComponent(platform)}/${encodeURIComponent(identifier)}`,
        body,
      );
      return data;
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['sources'] });
      queryClient.invalidateQueries({ queryKey: queryKeys.rssSourceHealth() });
    },
  });
}

export function useBulkCreateSources() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: async (payload: BulkCreateSourcesPayload): Promise<BulkCreateSourcesResponse> => {
      const { data } = await api.post<BulkCreateSourcesResponse>('/sources/bulk', payload);
      return data;
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['sources'] });
      queryClient.invalidateQueries({ queryKey: queryKeys.rssSourceHealth() });
    },
  });
}

export interface TriggerIngestionResponse {
  status: string;
  message: string;
}

export function useTriggerIngestion() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: async (): Promise<TriggerIngestionResponse> => {
      const { data } = await api.post<TriggerIngestionResponse>('/sources/trigger-ingestion');
      return data;
    },
    onSuccess: () => {
      // Invalidate documents/stats so the dashboard refreshes after ingestion
      queryClient.invalidateQueries({ queryKey: ['documents'] });
      queryClient.invalidateQueries({ queryKey: ['stats'] });
      queryClient.invalidateQueries({ queryKey: queryKeys.rssSourceHealth() });
    },
  });
}

export function useDeactivateSource() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: async ({ platform, identifier }: { platform: string; identifier: string }) => {
      await api.delete(
        `/sources/${encodeURIComponent(platform)}/${encodeURIComponent(identifier)}`,
      );
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['sources'] });
      queryClient.invalidateQueries({ queryKey: queryKeys.rssSourceHealth() });
    },
  });
}
