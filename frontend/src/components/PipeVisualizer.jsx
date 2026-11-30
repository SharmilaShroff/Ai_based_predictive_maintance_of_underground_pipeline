import React, { useState } from 'react';
import { STATUS_CONFIG } from '../config';
import './PipeVisualizer.css';

/**
 * Requirement 4 & 5:
 * - Flexible section labels without rectangle clipping or overlapping the pipe.
 * - Liquid inside the pipe matching the dashboard page: smooth, flowing, animated wave.
 * - Leaks (crack + spilling fluid), Blockage (internal debris + stopped downstream flow),
 *   Corrosion (rust red-brown wall patches).
 * - Combined faults draw all effects simultaneously.
 */
export default function PipeVisualizer({ sections = [], results = [], pipelineType = 'water', onSelectSection }) {
  const [hoveredSec, setHoveredSec] = useState(null);
  const [tooltipPos, setTooltipPos] = useState({ x: 0, y: 0 });

  const rawData = results.length > 0 ? results : sections;
  const numSecs = Math.max(rawData.length, 1);
  const totalW = 900;
  const h = 140;
  const padX = 40;
  const pipeW = totalW - 2 * padX;
  const secW = pipeW / numSecs;

  // Determine flow propagation state along the connected pipe
  let isBlockedUpstream = false;
  let isLeakingUpstream = false;

  const sectionStates = [];
  for (let i = 0; i < numSecs; i++) {
    const res = rawData[i] || {};
    const activeFaults = res.active_faults || (res.status_label && res.status_label !== 'Normal' ? res.status_label.split(' + ') : []);
    const isLeak = activeFaults.includes('Leakage') || res.is_leakage || res.status === 'leakage';
    const isBlock = activeFaults.includes('Blockage') || res.is_blockage || res.status === 'blockage';
    const isCorr = activeFaults.includes('Corrosion') || res.is_corrosion || res.status === 'corrosion';
    const isNormal = activeFaults.length === 0 && !isLeak && !isBlock && !isCorr;

    let flowLevel = 'normal'; // 'normal', 'reduced', 'stopped'
    if (isBlockedUpstream) {
      flowLevel = 'stopped';
    } else if (isLeakingUpstream) {
      flowLevel = 'reduced';
    }

    if (isBlock) {
      isBlockedUpstream = true;
    }
    if (isLeak) {
      isLeakingUpstream = true;
    }

    // Determine primary color
    let primaryColor = '#10B981';
    let primaryBg = '#ECFDF5';
    if (isLeak) {
      primaryColor = '#EF4444';
      primaryBg = '#FEF2F2';
    } else if (isBlock) {
      primaryColor = '#F59E0B';
      primaryBg = '#FFFBEB';
    } else if (isCorr) {
      primaryColor = '#B45309';
      primaryBg = '#FFF7ED';
    }

    const labelText = isNormal ? 'NORMAL' : activeFaults.join(' + ').toUpperCase();

    sectionStates.push({
      index: i,
      res,
      activeFaults,
      isNormal,
      isLeak,
      isBlock,
      isCorr,
      flowLevel,
      primaryColor,
      primaryBg,
      labelText,
    });
  }

  const handleMouseMove = (e, idx) => {
    const rect = e.currentTarget.getBoundingClientRect();
    setTooltipPos({
      x: e.clientX,
      y: rect.top - 12,
    });
    setHoveredSec(idx);
  };

  const handleMouseLeave = () => {
    setHoveredSec(null);
  };

  return (
    <div className="pipe-visualizer-card">
      <div className="pv-header">
        <div className="pv-title-row">
          <span className="pv-live-pill">Connected Multi-Section Pipe Visualisation</span>
          <span className="pv-subtext">Continuous fluid dynamics and structural integrity simulation</span>
        </div>
      </div>

      {/* ── Requirement 4: Flexible Non-Overlapping Section Labels (HTML Flexbox) ── */}
      <div className="pv-section-labels-row">
        {sectionStates.map((st, i) => (
          <div
            key={`sec-badge-${i}`}
            className="pv-sec-badge-pill"
            style={{
              color: st.primaryColor,
              borderColor: st.primaryColor,
              backgroundColor: st.primaryBg,
            }}
          >
            <span className="pv-badge-dot" style={{ backgroundColor: st.primaryColor }}></span>
            <span className="pv-badge-text">
              SEC {i + 1}: {st.labelText}
            </span>
          </div>
        ))}
      </div>

      <div className="pv-canvas-wrap">
        <svg
          viewBox={`0 0 ${totalW} ${h}`}
          className="pv-svg"
          aria-label="Horizontal pipe integrity and flow simulation"
        >
          <defs>
            {/* Smooth flowing fluid gradient matching Dashboard */}
            <linearGradient id="pv-water-flow-grad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#38BDF8" />
              <stop offset="50%" stopColor="#0284C7" />
              <stop offset="100%" stopColor="#0369A1" />
            </linearGradient>

            <linearGradient id="pv-reduced-fluid-grad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#7DD3FC" stopOpacity="0.45" />
              <stop offset="100%" stopColor="#0284C7" stopOpacity="0.3" />
            </linearGradient>

            {/* Pipe Glass Outer Sheen */}
            <linearGradient id="pv-glass-top" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#FFFFFF" stopOpacity="0.75" />
              <stop offset="30%" stopColor="#F8FAFC" stopOpacity="0.2" />
              <stop offset="70%" stopColor="#E2E8F0" stopOpacity="0.1" />
              <stop offset="100%" stopColor="#94A3B8" stopOpacity="0.6" />
            </linearGradient>

            {/* Flange Metal */}
            <linearGradient id="pv-metal-flange" x1="0" y1="0" x2="1" y2="0">
              <stop offset="0%" stopColor="#475569" />
              <stop offset="35%" stopColor="#CBD5E1" />
              <stop offset="70%" stopColor="#E2E8F0" />
              <stop offset="100%" stopColor="#475569" />
            </linearGradient>

            {/* Corrosion Rust Texture Radial Gradient */}
            <radialGradient id="rust-patch" cx="50%" cy="50%" r="50%">
              <stop offset="0%" stopColor="#78350F" stopOpacity="0.95" />
              <stop offset="45%" stopColor="#9A3412" stopOpacity="0.85" />
              <stop offset="85%" stopColor="#B45309" stopOpacity="0.7" />
              <stop offset="100%" stopColor="#D97706" stopOpacity="0.0" />
            </radialGradient>

            {/* Water Leak Splashing Gradient */}
            <linearGradient id="leak-spray-grad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#0284C7" stopOpacity="0.9" />
              <stop offset="100%" stopColor="#38BDF8" stopOpacity="0.15" />
            </linearGradient>

            {/* Lumen clipping for fluid */}
            <clipPath id="lumen-clip">
              <rect x={padX} y="32" width={pipeW} height="56" rx="10" />
            </clipPath>
          </defs>

          {/* ── Background Trench Bedding ── */}
          <rect x={padX - 10} y="24" width={pipeW + 20} height="72" rx="14" fill="#F8FAFC" stroke="#E2E8F0" strokeWidth="1" />

          {/* ── Internal Lumen & Fluid Simulation ── */}
          <g clipPath="url(#lumen-clip)">
            {sectionStates.map((st, i) => {
              const xStart = padX + i * secW;
              const isDry = st.flowLevel === 'stopped';
              const isReduced = st.flowLevel === 'reduced';
              const isFlowing = st.flowLevel === 'normal';

              return (
                <g key={`lumen-sec-${i}`}>
                  {/* Fluid Base inside Section */}
                  {!isDry ? (
                    <g>
                      {/* Fluid wave base rect */}
                      <rect
                        x={xStart}
                        y={isReduced ? '48' : '34'}
                        width={secW}
                        height={isReduced ? '40' : '54'}
                        fill={isReduced ? 'url(#pv-reduced-fluid-grad)' : 'url(#pv-water-flow-grad)'}
                      />

                      {/* Smooth flowing fluid wave (matching Landing Page animation) */}
                      <path
                        className={isReduced ? 'pv-fluid-wave-reduced' : 'pv-fluid-wave-normal'}
                        d={`M ${xStart - 216} 50 Q ${xStart - 162} 40, ${xStart - 108} 50 T ${xStart} 50 T ${xStart + 108} 50 T ${xStart + 216} 50 T ${xStart + 324} 50 T ${xStart + 432} 50 L ${xStart + 432} 90 L ${xStart - 216} 90 Z`}
                        fill={isReduced ? 'url(#pv-reduced-fluid-grad)' : 'url(#pv-water-flow-grad)'}
                        opacity={isReduced ? 0.6 : 0.9}
                      />

                      {/* Rising fluid bubbles in flowing sections */}
                      {isFlowing && (
                        <g className="pv-flowing-bubbles">
                          <circle className="pv-bubble pb1" cx={xStart + secW * 0.25} cy="62" r="2.5" fill="#FFFFFF" opacity="0.75" />
                          <circle className="pv-bubble pb2" cx={xStart + secW * 0.55} cy="68" r="3" fill="#FFFFFF" opacity="0.65" />
                          <circle className="pv-bubble pb3" cx={xStart + secW * 0.8} cy="58" r="2" fill="#FFFFFF" opacity="0.7" />
                        </g>
                      )}
                    </g>
                  ) : (
                    /* Dry pipe downstream of blockage */
                    <rect x={xStart} y="32" width={secW} height="56" fill="#F1F5F9" fillOpacity="0.7" />
                  )}

                  {/* ── Blockage Visuals: Debris Cluster inside pipe ── */}
                  {st.isBlock && (
                    <g className="debris-cluster">
                      {/* Dense sludge/debris mass */}
                      <path
                        d={`M ${xStart + secW * 0.28} 36 Q ${xStart + secW * 0.55} 32, ${xStart + secW * 0.72} 40 Q ${xStart + secW * 0.82} 62, ${xStart + secW * 0.7} 82 Q ${xStart + secW * 0.4} 84, ${xStart + secW * 0.26} 74 Q ${xStart + secW * 0.18} 55, ${xStart + secW * 0.28} 36 Z`}
                        fill="#593E2B"
                        stroke="#3A281C"
                        strokeWidth="1.5"
                      />
                      {/* Sediment deposits & rocks */}
                      <ellipse cx={xStart + secW * 0.42} cy="48" rx="8" ry="6" fill="#78350F" />
                      <ellipse cx={xStart + secW * 0.58} cy="66" rx="10" ry="7" fill="#451A03" />
                      <ellipse cx={xStart + secW * 0.36} cy="68" rx="7" ry="5" fill="#713F12" />
                      <circle cx={xStart + secW * 0.52} cy="42" r="4" fill="#854D0E" />
                      <circle cx={xStart + secW * 0.66} cy="52" r="5" fill="#292524" />
                    </g>
                  )}

                  {/* ── Corrosion Visuals: Rust patches on pipe wall ── */}
                  {st.isCorr && (
                    <g className="corrosion-layer">
                      {/* Top wall rust patch */}
                      <ellipse cx={xStart + secW * 0.45} cy="35" rx={secW * 0.3} ry="10" fill="url(#rust-patch)" />
                      {/* Bottom wall rust patch */}
                      <ellipse cx={xStart + secW * 0.55} cy="83" rx={secW * 0.32} ry="11" fill="url(#rust-patch)" />
                      {/* Pitting marks */}
                      <ellipse cx={xStart + secW * 0.32} cy="38" rx="5" ry="3" fill="#B45309" />
                      <ellipse cx={xStart + secW * 0.62} cy="36" rx="7" ry="3.5" fill="#78350F" />
                      <ellipse cx={xStart + secW * 0.48} cy="82" rx="9" ry="4" fill="#9A3412" />
                      <ellipse cx={xStart + secW * 0.72} cy="80" rx="6" ry="3" fill="#B45309" />
                    </g>
                  )}
                </g>
              );
            })}
          </g>

          {/* ── Pipe Outer Walls & Glass Specular Highlight ── */}
          <rect
            x={padX}
            y="30"
            width={pipeW}
            height="60"
            rx="12"
            fill="url(#pv-glass-top)"
            stroke="#64748B"
            strokeWidth="2"
          />

          {/* Specular glass reflection bar */}
          <rect x={padX + 8} y="34" width={pipeW - 16} height="5" rx="2.5" fill="#FFFFFF" fillOpacity="0.8" />

          {/* ── Section Dividers & Interactive Zones ── */}
          {sectionStates.map((st, i) => {
            const xStart = padX + i * secW;
            const isHovered = hoveredSec === i;

            return (
              <g
                key={`pipe-sec-zone-${i}`}
                className="pv-sec-hitbox"
                onMouseMove={(e) => handleMouseMove(e, i)}
                onMouseLeave={handleMouseLeave}
                onClick={() => onSelectSection && onSelectSection(i)}
                style={{ cursor: 'pointer' }}
              >
                {/* Joint Seam Flange */}
                {i > 0 && (
                  <g>
                    <rect x={xStart - 3} y="27" width="6" height="66" rx="2" fill="url(#pv-metal-flange)" stroke="#475569" strokeWidth="1" />
                    <circle cx={xStart} cy="34" r="1.5" fill="#1E293B" />
                    <circle cx={xStart} cy="86" r="1.5" fill="#1E293B" />
                  </g>
                )}

                {/* ── Leakage Visual: Pipe Crack + Spilling Water Spray ── */}
                {st.isLeak && (
                  <g className="leak-fracture-overlay">
                    {/* Jagged crack line on pipe wall */}
                    <path
                      d={`M ${xStart + secW * 0.45} 88 L ${xStart + secW * 0.48} 76 L ${xStart + secW * 0.46} 66 L ${xStart + secW * 0.52} 54 L ${xStart + secW * 0.5} 44 L ${xStart + secW * 0.54} 32`}
                      stroke="#DC2626"
                      strokeWidth="2.5"
                      fill="none"
                      strokeLinecap="round"
                    />
                    {/* Water spilling out from bottom fissure */}
                    <path
                      className="leak-splash-spray"
                      d={`M ${xStart + secW * 0.44} 88 Q ${xStart + secW * 0.35} 120, ${xStart + secW * 0.48} 128 Q ${xStart + secW * 0.62} 120, ${xStart + secW * 0.54} 88 Z`}
                      fill="url(#leak-spray-grad)"
                    />
                    {/* Leaking droplets */}
                    <circle className="leak-drop ld1" cx={xStart + secW * 0.42} cy="112" r="2.5" fill="#0284C7" />
                    <circle className="leak-drop ld2" cx={xStart + secW * 0.54} cy="120" r="3" fill="#38BDF8" />
                    <circle className="leak-drop ld3" cx={xStart + secW * 0.49} cy="125" r="2" fill="#0284C7" />
                  </g>
                )}

                {/* Section Hover Outline */}
                {isHovered && (
                  <rect
                    x={xStart + 2}
                    y="28"
                    width={secW - 4}
                    height="64"
                    rx="8"
                    fill="none"
                    stroke={st.primaryColor}
                    strokeWidth="2.5"
                    strokeDasharray="4 2"
                  />
                )}
              </g>
            );
          })}

          {/* Left Flange */}
          <rect x={padX - 16} y="22" width="16" height="76" rx="4" fill="url(#pv-metal-flange)" stroke="#334155" strokeWidth="1.5" />
          <circle cx={padX - 8} cy="32" r="2.5" fill="#1E293B" />
          <circle cx={padX - 8} cy="88" r="2.5" fill="#1E293B" />

          {/* Right Flange */}
          <rect x={padX + pipeW} y="22" width="16" height="76" rx="4" fill="url(#pv-metal-flange)" stroke="#334155" strokeWidth="1.5" />
          <circle cx={padX + pipeW + 8} cy="32" r="2.5" fill="#1E293B" />
          <circle cx={padX + pipeW + 8} cy="88" r="2.5" fill="#1E293B" />
        </svg>
      </div>

      {/* ── Hover Tooltip with Section Details ── */}
      {hoveredSec !== null && rawData[hoveredSec] && (
        <div
          className="pv-tooltip-card"
          style={{
            left: `${tooltipPos.x}px`,
            top: `${tooltipPos.y}px`,
          }}
        >
          <div className="pv-tt-header">
            <span className="pv-tt-sec">Section {hoveredSec + 1}</span>
            <span
              className="pv-tt-status-badge"
              style={{
                color: sectionStates[hoveredSec]?.primaryColor,
                backgroundColor: sectionStates[hoveredSec]?.primaryBg,
              }}
            >
              {sectionStates[hoveredSec]?.labelText}
            </span>
          </div>

          <div className="pv-tt-body">
            <div className="pv-tt-row">
              <span>Pressure:</span>
              <strong>{rawData[hoveredSec]?.parameters?.pressure ?? '—'} bar</strong>
            </div>
            <div className="pv-tt-row">
              <span>Flow Rate:</span>
              <strong>{rawData[hoveredSec]?.parameters?.flow_rate ?? '—'} m³/h</strong>
            </div>
            <div className="pv-tt-row">
              <span>pH Level:</span>
              <strong>{rawData[hoveredSec]?.parameters?.pH ?? '—'}</strong>
            </div>
            <div className="pv-tt-row">
              <span>Wall Loss:</span>
              <strong>{rawData[hoveredSec]?.parameters?.wall_thickness_loss ?? '—'} mm</strong>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
