import { useEffect, useState } from 'react';
import { useLocation, useNavigate, useParams, Link } from 'react-router-dom';
import { PIPELINES, STATUS_CONFIG } from '../config';
import { fetchHistory } from '../api';
import PipeVisualizer from './PipeVisualizer';
import PipeWiseLogo from './PipeWiseLogo';
import './ResultsPage.css';

/**
 * Format any probability value (fraction 0-1 or 0-100) into a guaranteed 2-decimal percentage string.
 * Example: 0.9928 -> "99.28%", 0.05 -> "5.00%", 1.0 -> "100.00%".
 */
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

export default function ResultsPage() {
  const { pipelineType } = useParams();
  const location = useLocation();
  const navigate = useNavigate();
  const cfg = PIPELINES[pipelineType];

  const [runData, setRunData] = useState(location.state?.runData || null);
  const [historyList, setHistoryList] = useState([]);
  const [historyLoading, setHistoryLoading] = useState(false);
  // Requirement 7: Collapsed by default
  const [historyOpen, setHistoryOpen] = useState(false);

  // Fetch previous diagnostics for this pipeline type
  useEffect(() => {
    setHistoryLoading(true);
    fetchHistory(pipelineType)
      .then((data) => {
        const allRuns = data.runs || data.history || [];
        // Requirement 7: The current analysis must NOT appear in this log while the user is viewing it.
        const currentId = runData?.pipe_run_id;
        const filtered = currentId ? allRuns.filter((r) => r.pipe_run_id !== currentId) : allRuns;
        setHistoryList(filtered);
        setHistoryLoading(false);
      })
      .catch((err) => {
        console.error('Failed to load history:', err);
        setHistoryLoading(false);
      });
  }, [pipelineType, runData?.pipe_run_id]);

  if (!cfg) {
    return (
      <div className="res-error-page">
        <h2>Unrecognized Pipeline Type</h2>
        <button onClick={() => navigate('/')} className="res-btn-back">
          Return to Dashboard
        </button>
      </div>
    );
  }

  if (!runData) {
    return (
      <div className="res-empty-container">
        <header className="pipewise-nav">
          <div className="nav-brand" onClick={() => navigate('/')} style={{ cursor: 'pointer' }}>
            <PipeWiseLogo />
          </div>
        </header>
        <div className="res-empty-box">
          <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="#64748B" strokeWidth="1.5">
            <circle cx="12" cy="12" r="10"></circle>
            <line x1="12" y1="8" x2="12" y2="12"></line>
            <line x1="12" y1="16" x2="12.01" y2="16"></line>
          </svg>
          <h3>No Active Diagnostic Result</h3>
          <p>Please configure and execute an analysis run to view real-time diagnostics.</p>
          <button className="res-btn-primary" onClick={() => navigate(`/${pipelineType}`)}>
            Go to Input Configuration
          </button>
        </div>
      </div>
    );
  }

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

  // Compute overall status & intervention count
  // Requirement 3: Counts only sections with an active fault above its action threshold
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
    <div className={`results-page-container theme-${pipelineType}`}>
      {/* ── Top Navigation Bar ── */}
      <header className="pipewise-nav">
        <div className="nav-brand" onClick={() => navigate('/')} style={{ cursor: 'pointer' }}>
          <PipeWiseLogo />
        </div>

        {/* ── Requirement 8: Only one backward arrow icon ── */}
        <div className="nav-controls">
          <button className="back-link-btn" onClick={() => navigate(`/${pipelineType}`)}>
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
              <line x1="19" y1="12" x2="5" y2="12"></line>
              <polyline points="12 19 5 12 12 5"></polyline>
            </svg>
            <span>Reconfigure Inputs</span>
          </button>
        </div>
      </header>

      {/* ── Results Header / Hero ── */}
      <div className="res-hero">
        <div className="res-hero-badges">
          <span className={`index-box index-${pipelineType}`}>{cfg.number}</span>
          <span className={`category-tag tag-${pipelineType}`}>{cfg.label} Pipeline</span>
          <span className="res-run-id-pill">RUN ID: {pipe_run_id || 'LOCAL-SIM'}</span>
          {timestamp && <span className="res-timestamp">{new Date(timestamp).toLocaleString()}</span>}
        </div>

        <div className="res-title-row">
          <div>
            <h1 className="res-title">Predictive Diagnostic Results</h1>
            <p className="res-subtitle">
              Multi-label sequence-aware anomaly classification for underground pipeline infrastructure.
            </p>
          </div>
          <div
            className="res-overall-status-card"
            style={{ borderColor: overallColor, background: `${overallColor}15` }}
          >
            <span className="res-overall-label">OVERALL STATUS</span>
            <div className="res-overall-val" style={{ color: overallColor }}>
              <span className="res-pulse-dot" style={{ backgroundColor: overallColor }}></span>
              {overallLabel}
            </div>
            {/* Requirement 6: Overall banner */}
            <span className="res-overall-sub">
              {abnormalCount > 0
                ? `${abnormalCount} of ${totalCount} sections require intervention (${distinctFaultsList.join(', ')})`
                : 'All sections operating within nominal parameters'}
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

      {/* ── Requirement 4 & 5: Pipe Visualisation ── */}
      <section className="res-section-block">
        <div className="res-block-header">
          <div>
            <h2 className="res-block-title">Continuous Pipe Multi-Section Visualisation</h2>
            <p className="res-block-caption">
              Multi-fault physical simulation: Blockage halts downstream flow, Leakage reduces flow, and Corrosion oxidizes pipe walls.
            </p>
          </div>
        </div>
        <PipeVisualizer sections={sections} pipelineType={pipelineType} />
      </section>

      {/* ── Requirement 6: Section Diagnostic Breakdown Cards ── */}
      <section className="res-section-block">
        <div className="res-block-header">
          <div>
            <h2 className="res-block-title">Section-by-Section Engineering Diagnostics</h2>
            <p className="res-block-caption">
              Independent fault probabilities (0–100%) and actionable combined maintenance recommendations.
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

            // Determine badge color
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

            // Requirement 6: Combine recommendations according to active faults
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
                {/* ── Section badge reads predicted fault set ── */}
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

                {/* ── Requirement 6: Action Recommendations Combined ── */}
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

      {/* ── Requirement 7: Previous Diagnostics Log (Collapsed by default, excludes current run) ── */}
      <section className="res-section-block res-history-section">
        <div
          className="res-history-header"
          onClick={() => setHistoryOpen(!historyOpen)}
          role="button"
          tabIndex={0}
        >
          <div className="res-history-title-wrap">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <circle cx="12" cy="12" r="10"></circle>
              <polyline points="12 6 12 12 16 14"></polyline>
            </svg>
            <h2 className="res-block-title">Previous Diagnostics Log</h2>
            <span className="history-count-badge">({historyList.length})</span>
          </div>
          <button type="button" className="history-toggle-btn">
            {historyOpen ? 'Collapse ▲' : 'Expand ▼'}
          </button>
        </div>

        {historyOpen && (
          <div className="res-history-content">
            {historyLoading ? (
              <div className="history-loading-msg">Loading past diagnostic records...</div>
            ) : historyList.length === 0 ? (
              <div className="no-history-msg">No historical pipeline runs recorded yet for {cfg.label}.</div>
            ) : (
              <div className="res-history-table-wrap">
                <table className="res-history-table">
                  <thead>
                    <tr>
                      <th>Date & Time</th>
                      <th>Pipe / Run ID</th>
                      <th>Location</th>
                      <th>Sections</th>
                      <th>Overall Status</th>
                      <th>Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {historyList.map((item) => {
                      const stLabel = item.overall_status || 'Normal';
                      let stColor = '#10B981';
                      if (stLabel.includes('LEAKAGE') || stLabel.includes('Leakage')) stColor = '#EF4444';
                      else if (stLabel.includes('BLOCKAGE') || stLabel.includes('Blockage')) stColor = '#F59E0B';
                      else if (stLabel.includes('CORROSION') || stLabel.includes('Corrosion')) stColor = '#B45309';

                      return (
                        <tr key={item.pipe_run_id} className="history-tr">
                          <td className="hist-td-time">
                            {new Date(item.timestamp).toLocaleString()}
                          </td>
                          <td className="hist-td-id">
                            <code>{item.pipe_run_id}</code>
                          </td>
                          <td className="hist-td-loc">
                            {[item.location?.road, item.location?.area, item.location?.city].filter(Boolean).join(', ') || '—'}
                          </td>
                          <td className="hist-td-secs">{item.section_count} Sections</td>
                          <td>
                            <span
                              className="hist-status-pill"
                              style={{
                                color: stColor,
                                background: `${stColor}18`,
                                border: `1px solid ${stColor}40`,
                              }}
                            >
                              <span className="hist-status-dot" style={{ background: stColor }}></span>
                              {stLabel}
                            </span>
                          </td>
                          <td>
                            <Link
                              to={`/history/${item.pipe_run_id}`}
                              className="btn-view-hist-detail"
                            >
                              View Full Diagnostic &rarr;
                            </Link>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </section>
    </div>
  );
}
