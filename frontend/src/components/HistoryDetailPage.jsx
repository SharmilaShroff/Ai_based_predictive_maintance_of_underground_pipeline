import { useEffect, useState } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import { PIPELINES, STATUS_CONFIG } from '../config';
import { fetchHistoryDetail } from '../api';
import PipeVisualizer from './PipeVisualizer';
import PipeWiseLogo from './PipeWiseLogo';
import './HistoryDetailPage.css';

function formatPercent(val) {
  if (val === undefined || val === null || isNaN(val)) return '0.00%';
  const num = Number(val);
  const pct = num <= 1.0 && num > 0 ? num * 100 : num;
  return `${pct.toFixed(2)}%`;
}

function toPercentNumber(val) {
  if (val === undefined || val === null || isNaN(val)) return 0;
  const num = Number(val);
  const pct = num <= 1.0 && num > 0 ? num * 100 : num;
  return Math.min(100, Math.max(0, Number(pct.toFixed(2))));
}

export default function HistoryDetailPage() {
  const { runId } = useParams();
  const navigate = useNavigate();

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [runData, setRunData] = useState(null);

  useEffect(() => {
    if (!runId) return;
    setLoading(true);
    fetchHistoryDetail(runId)
      .then((data) => {
        setRunData(data);
        setLoading(false);
      })
      .catch((err) => {
        setError(err.message);
        setLoading(false);
      });
  }, [runId]);

  if (loading) {
    return (
      <div className="hist-detail-container">
        <header className="pipewise-nav">
          <div className="nav-brand" onClick={() => navigate('/')} style={{ cursor: 'pointer' }}>
            <PipeWiseLogo />
          </div>
        </header>
        <div className="hist-loader-box">
          <div className="figma-spinner"></div>
          <p>Loading archived pipeline diagnostic record...</p>
        </div>
      </div>
    );
  }

  if (error || !runData) {
    return (
      <div className="hist-detail-container">
        <header className="pipewise-nav">
          <div className="nav-brand" onClick={() => navigate('/')} style={{ cursor: 'pointer' }}>
            <PipeWiseLogo />
          </div>
        </header>
        <div className="hist-error-box">
          <h3>Record Not Found</h3>
          <p>{error || 'The requested diagnostic report could not be located in database storage.'}</p>
          <button className="btn-hist-back" onClick={() => navigate(-1)}>
            Return to Previous View
          </button>
        </div>
      </div>
    );
  }

  const pipelineType = runData.pipeline_type || 'water';
  const cfg = PIPELINES[pipelineType] || PIPELINES.water;

  // Merge results with sections so faults, probabilities and parameters are all available
  const rawResults = runData.results || [];
  const rawSections = runData.sections || [];
  const sections = (rawResults.length > 0 ? rawResults : rawSections).map((item, idx) => {
    const secParams = rawSections[idx]?.parameters || {};
    const resParams = rawResults[idx]?.parameters || {};
    return {
      ...(rawSections[idx] || {}),
      ...(rawResults[idx] || {}),
      parameters: { ...secParams, ...resParams }
    };
  });
  const { location: loc, pipe_run_id, timestamp } = runData;

  const abnormalSections = sections.filter((s) => {
    if (s.requires_intervention !== undefined) return s.requires_intervention;
    const faults = s.active_faults || (s.status_label && s.status_label !== 'Normal' && !s.status_label.includes('Monitor') ? s.status_label.split(' + ') : []);
    return faults.length > 0;
  });
  const abnormalCount = abnormalSections.length;
  const totalCount = sections.length;

  const distinctFaultsSet = new Set();
  sections.forEach((s) => {
    (s.active_faults || []).forEach((f) => distinctFaultsSet.add(f));
  });
  const distinctFaultsList = Array.from(distinctFaultsSet);

  let overallLabel = 'Normal';
  let overallColor = '#10B981';
  if (distinctFaultsList.length > 0) {
    overallLabel = distinctFaultsList.join(' + ');
    if (distinctFaultsList.includes('Leakage')) overallColor = '#EF4444';
    else if (distinctFaultsList.includes('Blockage')) overallColor = '#F59E0B';
    else if (distinctFaultsList.includes('Corrosion')) overallColor = '#B45309';
  }

  return (
    <div className={`hist-detail-container theme-${pipelineType}`}>
      {/* ── Top Navigation Bar ── */}
      <header className="pipewise-nav">
        <div className="nav-brand" onClick={() => navigate('/')} style={{ cursor: 'pointer' }}>
          <PipeWiseLogo />
        </div>

        <div className="nav-controls">
          <button className="back-link-btn" onClick={() => navigate(-1)}>
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
              <line x1="19" y1="12" x2="5" y2="12"></line>
              <polyline points="12 19 5 12 12 5"></polyline>
            </svg>
            <span>Back</span>
          </button>
          <button className="back-link-btn" onClick={() => navigate(`/${pipelineType}`)}>
            <span>New Analysis</span>
          </button>
        </div>
      </header>

      {/* ── Archived Run Header ── */}
      <div className="hist-hero">
        <div className="hist-hero-badges">
          <span className={`index-box index-${pipelineType}`}>{cfg.number}</span>
          <span className={`category-tag tag-${pipelineType}`}>{cfg.label} Pipeline</span>
          <span className="hist-archive-badge">ARCHIVED DIAGNOSTIC</span>
          <span className="res-run-id-pill">RUN ID: {pipe_run_id}</span>
          {timestamp && <span className="res-timestamp">{new Date(timestamp).toLocaleString()}</span>}
        </div>

        <div className="res-title-row">
          <div>
            <h1 className="res-title">Historical Inspection Report</h1>
            <p className="res-subtitle">
              Exact section-wise state captured on {new Date(timestamp).toLocaleDateString()} at{' '}
              {new Date(timestamp).toLocaleTimeString()}.
            </p>
          </div>
          <div
            className="res-overall-status-card"
            style={{ borderColor: overallColor, background: `${overallColor}15` }}
          >
            <span className="res-overall-label">RECORDED STATUS</span>
            <div className="res-overall-val" style={{ color: overallColor }}>
              <span className="res-pulse-dot" style={{ backgroundColor: overallColor }}></span>
              {overallLabel}
            </div>
            <span className="res-overall-sub">
              {abnormalCount > 0
                ? `${abnormalCount} of ${totalCount} sections required intervention (${distinctFaultsList.join(', ')})`
                : 'All sections nominal at inspection time'}
            </span>
          </div>
        </div>

        {/* Location banner */}
        {loc && (loc.road || loc.area || loc.pipeline_id) && (
          <div className="res-location-banner">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#0284C7" strokeWidth="2">
              <path d="M21 10c0 7-9 13-9 13s-9-6-9-13a9 9 0 0 1 18 0z"></path>
              <circle cx="12" cy="10" r="3"></circle>
            </svg>
            <span>
              <strong>Target Segment:</strong> {loc.pipeline_id ? `[${loc.pipeline_id}] ` : ''}
              {[loc.road, loc.area, loc.city].filter(Boolean).join(', ')}
            </span>
          </div>
        )}
      </div>

      {/* ── Pipe Visualisation (identical layout) ── */}
      <section className="res-section-block">
        <div className="res-block-header">
          <div>
            <h2 className="res-block-title">Continuous Pipe Multi-Section Visualisation</h2>
            <p className="res-block-caption">
              Visual condition of each continuous pipe segment recorded during this diagnostic run.
            </p>
          </div>
        </div>
        <PipeVisualizer sections={sections} pipelineType={pipelineType} />
      </section>

      {/* ── Section Diagnostic Breakdown Cards ── */}
      <section className="res-section-block">
        <div className="res-block-header">
          <div>
            <h2 className="res-block-title">Section-by-Section Engineering Diagnostics</h2>
            <p className="res-block-caption">
              Full recorded multi-label confidence distribution and maintenance action directives.
            </p>
          </div>
        </div>

        <div className="res-sections-grid">
          {sections.map((sec) => {
            const activeFaults = sec.active_faults || (sec.status_label && sec.status_label !== 'Normal' ? sec.status_label.split(' + ') : []);
            const isNormal = activeFaults.length === 0;
            const isLeakage = activeFaults.includes('Leakage') || Boolean(sec.is_leakage);
            const isBlockage = activeFaults.includes('Blockage') || Boolean(sec.is_blockage);
            const isCorrosion = activeFaults.includes('Corrosion') || Boolean(sec.is_corrosion);
            const badgeLabel = isNormal ? 'Normal' : activeFaults.join(' + ');

            let badgeColor = '#10B981';
            let badgeBg = '#ECFDF5';
            if (activeFaults.includes('Leakage')) {
              badgeColor = '#EF4444';
              badgeBg = '#FEF2F2';
            } else if (activeFaults.includes('Blockage')) {
              badgeColor = '#F59E0B';
              badgeBg = '#FFFBEB';
            } else if (activeFaults.includes('Corrosion')) {
              badgeColor = '#B45309';
              badgeBg = '#FFF7ED';
            }

            const probs = sec.probabilities || {};
            const pLeak = probs.leakage ?? 0;
            const pBlock = probs.blockage ?? 0;
            const pCorr = probs.corrosion ?? 0;
            const pNorm = probs.normal ?? 0;

            const phys = sec.physical_extents || {};
            const blockPct = phys.blockage_pct ?? (isBlockage ? 50 : 0);
            const leakPct = phys.leakage_pct ?? (isLeakage ? 35 : 0);
            const corrPct = phys.corrosion_pct ?? (isCorrosion ? (sec.deltas?.wall_loss_pct ?? 20) : 0);
            const blockLabel = phys.blockage_label ?? `${Number(blockPct).toFixed(2)}% internal area obstructed`;
            const leakLabel = phys.leakage_label ?? `${Number(leakPct).toFixed(2)}% physical discharge loss`;
            const corrLabel = phys.corrosion_label ?? `${Number(corrPct).toFixed(2)}% wall thickness loss`;
            const modelConf = sec.model_confidence_pct != null
              ? `${Number(sec.model_confidence_pct).toFixed(2)}%`
              : (sec.confidence != null ? `${(Number(sec.confidence) * 100).toFixed(2)}%` : '—');

            const recommendationsList = [];
            if (activeFaults.includes('Corrosion')) {
              recommendationsList.push('Schedule wall-thickness inspection, check coating and cathodic protection, plan repair or replacement.');
            }
            if (activeFaults.includes('Leakage')) {
              recommendationsList.push('Isolate the section, locate the leak, repair immediately.');
            }
            if (activeFaults.includes('Blockage')) {
              recommendationsList.push('Inspect for debris or sediment, flush or clear the line.');
            }
            if (isNormal) {
              recommendationsList.push('Standard operational monitoring.');
            }

            return (
              <div
                key={sec.section_number}
                className="res-diag-card"
                style={{ borderTop: `4px solid ${badgeColor}` }}
              >
                <div className="res-card-top">
                  <div className="res-sec-badge">
                    <span className="res-sec-num">Section {sec.section_number}</span>
                    <span className="res-sensor-id">{sec.sensor_id}</span>
                  </div>
                  <div
                    className="res-status-chip"
                    style={{
                      backgroundColor: badgeBg,
                      color: badgeColor,
                      border: `1.5px solid ${badgeColor}`,
                    }}
                  >
                    <span className="res-chip-dot" style={{ backgroundColor: badgeColor }}></span>
                    {badgeLabel}
                  </div>
                </div>

                {/* ── Physical Fault Extent ── */}
                <div className="res-prob-section">
                  <div className="res-prob-header">
                    <span>Physical Fault Extent</span>
                  </div>

                  <div className="res-prob-bars">
                    {/* Blockage Extent */}
                    <div className="res-prob-row">
                      <div className="prob-label-wrap">
                        <span className="prob-name">Blockage Extent</span>
                        <span className="prob-val" style={{ fontWeight: 600 }}>{blockLabel}</span>
                      </div>
                      <div className="prob-bar-track">
                        <div
                          className="prob-bar-fill"
                          style={{
                            width: `${Math.min(100, Math.max(0, blockPct))}%`,
                            backgroundColor: STATUS_CONFIG.blockage.color,
                          }}
                        ></div>
                      </div>
                    </div>

                    {/* Leakage Extent */}
                    <div className="res-prob-row">
                      <div className="prob-label-wrap">
                        <span className="prob-name">Leakage Extent</span>
                        <span className="prob-val" style={{ fontWeight: 600 }}>{leakLabel}</span>
                      </div>
                      <div className="prob-bar-track">
                        <div
                          className="prob-bar-fill"
                          style={{
                            width: `${Math.min(100, Math.max(0, leakPct))}%`,
                            backgroundColor: STATUS_CONFIG.leakage.color,
                          }}
                        ></div>
                      </div>
                    </div>

                    {/* Corrosion Extent */}
                    <div className="res-prob-row">
                      <div className="prob-label-wrap">
                        <span className="prob-name">Corrosion Extent</span>
                        <span className="prob-val" style={{ fontWeight: 600 }}>{corrLabel}</span>
                      </div>
                      <div className="prob-bar-track">
                        <div
                          className="prob-bar-fill"
                          style={{
                            width: `${Math.min(100, Math.max(0, corrPct))}%`,
                            backgroundColor: STATUS_CONFIG.corrosion.color,
                          }}
                        ></div>
                      </div>
                    </div>
                  </div>

                  {/* Clearly labelled Model Classification Confidence */}
                  <div style={{
                    marginTop: '0.75rem',
                    paddingTop: '0.5rem',
                    borderTop: '1px solid rgba(255,255,255,0.08)',
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                    fontSize: '0.8rem',
                    color: 'var(--text-muted, #94a3b8)'
                  }}>
                    <span>Model Confidence:</span>
                    <strong style={{ color: 'var(--text-primary, #f1f5f9)' }}>{modelConf}</strong>
                  </div>
                </div>

                {/* Action Recommendations Combined */}
                <div className="res-recommendation-box">
                  <span className="rec-title">Action Recommendation:</span>
                  <div className="rec-text">
                    {recommendationsList.map((r, rIdx) => (
                      <p key={rIdx} style={{ margin: '0.2rem 0' }}>• {r}</p>
                    ))}
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
}
