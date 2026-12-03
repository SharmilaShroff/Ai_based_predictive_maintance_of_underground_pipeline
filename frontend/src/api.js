/* ── API helpers for pipeline diagnostic web app ── */
import { API_BASE } from './config';

export async function fetchFeatures(pipelineType) {
  const res = await fetch(`${API_BASE}/api/features/${pipelineType}`);
  if (!res.ok) throw new Error(`Failed to fetch features: ${res.statusText}`);
  return res.json();
}

export async function postPredict(pipelineType, payload) {
  const res = await fetch(`${API_BASE}/predict/${pipelineType}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    let errText = res.statusText;
    try {
      const errJson = await res.json();
      errText = errJson.detail || JSON.stringify(errJson);
    } catch {
      errText = await res.text();
    }
    throw new Error(`Diagnostic prediction failed: ${errText}`);
  }
  return res.json();
}

export async function fetchHistory(pipelineType = null, limit = 50) {
  const params = new URLSearchParams();
  if (pipelineType) params.set('pipeline_type', pipelineType);
  params.set('limit', limit);
  const res = await fetch(`${API_BASE}/api/history?${params}`);
  if (!res.ok) throw new Error('Failed to fetch historical pipeline runs');
  return res.json();
}

export async function fetchHistoryDetail(runId) {
  const res = await fetch(`${API_BASE}/api/history/${runId}`);
  if (!res.ok) throw new Error(`Failed to fetch diagnostic run #${runId}`);
  return res.json();
}

export async function deleteHistory(pipelineType = null) {
  const params = new URLSearchParams();
  if (pipelineType) params.set('pipeline_type', pipelineType);
  const res = await fetch(`${API_BASE}/api/history?${params}`, {
    method: 'DELETE',
  });
  if (!res.ok) throw new Error('Failed to delete pipeline history');
  return res.json();
}

