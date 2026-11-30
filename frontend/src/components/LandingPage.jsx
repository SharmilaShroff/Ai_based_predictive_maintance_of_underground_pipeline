import { useNavigate } from 'react-router-dom';
import {
  STATUS_TEXT,
  BADGE_TEXT,
  APP_TITLE_PART1,
  APP_TITLE_PART2,
  APP_TITLE_PART3,
  HERO_SUBTITLE,
  FOOTER_TAGLINE,
  PIPELINES,
} from '../config';
import PipeWiseLogo from './PipeWiseLogo';
import './LandingPage.css';

/* ── Figma-Identical 3D Glass Pipeline SVG ── */
function FigmaGlassPipe({ type }) {
  const w = 480;
  const h = 100;

  return (
    <div className={`pipe-graphic-wrap pipe-type-${type}`}>
      <svg
        viewBox={`0 0 ${w} ${h}`}
        className="figma-glass-pipe"
        aria-hidden="true"
      >
        <defs>
          {/* Glass tube specular reflection */}
          <linearGradient id={`glass-body-${type}`} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#FFFFFF" stopOpacity="0.85" />
            <stop offset="18%" stopColor="#FFFFFF" stopOpacity="0.4" />
            <stop offset="60%" stopColor="#F1F5F9" stopOpacity="0.25" />
            <stop offset="100%" stopColor="#E2E8F0" stopOpacity="0.6" />
          </linearGradient>

          {/* Metal flange gradient */}
          <linearGradient id="metal-flange" x1="0" y1="0" x2="1" y2="0">
            <stop offset="0%" stopColor="#94A3B8" />
            <stop offset="35%" stopColor="#CBD5E1" />
            <stop offset="70%" stopColor="#E2E8F0" />
            <stop offset="100%" stopColor="#94A3B8" />
          </linearGradient>

          {/* Clip path for fluid inside the glass tube */}
          <clipPath id={`tube-clip-${type}`}>
            <rect x="24" y="24" width="432" height="52" rx="14" />
          </clipPath>

          {/* Water Fluid Gradients */}
          <linearGradient id="water-grad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#38BDF8" />
            <stop offset="100%" stopColor="#0284C7" />
          </linearGradient>

          {/* Oil Fluid Gradients */}
          <linearGradient id="oil-grad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#F59E0B" />
            <stop offset="100%" stopColor="#B45309" />
          </linearGradient>

          {/* Gas Fluid Gradients (Intertwining translucent ribbons) */}
          <linearGradient id="gas-grad-pink" x1="0" y1="0" x2="1" y2="0">
            <stop offset="0%" stopColor="#FB7185" stopOpacity="0.55" />
            <stop offset="50%" stopColor="#F43F5E" stopOpacity="0.75" />
            <stop offset="100%" stopColor="#FB7185" stopOpacity="0.55" />
          </linearGradient>
          <linearGradient id="gas-grad-purple" x1="0" y1="0" x2="1" y2="0">
            <stop offset="0%" stopColor="#C084FC" stopOpacity="0.45" />
            <stop offset="50%" stopColor="#A855F7" stopOpacity="0.65" />
            <stop offset="100%" stopColor="#C084FC" stopOpacity="0.45" />
          </linearGradient>
        </defs>

        {/* ── Internal Flowing Fluid ── */}
        <g clipPath={`url(#tube-clip-${type})`}>
          {type === 'water' && (
            <g className="flow-track-water">
              {/* Seamless repeating wave path */}
              <path
                className="fluid-wave-water"
                d="M-432,54 Q-378,36 -324,54 T-216,54 T-108,54 T0,54 T108,54 T216,54 T324,54 T432,54 T540,54 T648,54 T756,54 T864,54 L864,80 L-432,80 Z"
                fill="url(#water-grad)"
              />
              {/* Rising water bubbles */}
              <circle className="w-bubble wb1" cx="80" cy="62" r="3" fill="#FFFFFF" opacity="0.75" />
              <circle className="w-bubble wb2" cx="190" cy="58" r="4" fill="#FFFFFF" opacity="0.65" />
              <circle className="w-bubble wb3" cx="290" cy="64" r="3.5" fill="#FFFFFF" opacity="0.7" />
              <circle className="w-bubble wb4" cx="370" cy="60" r="2.5" fill="#FFFFFF" opacity="0.6" />
            </g>
          )}

          {type === 'oil' && (
            <g className="flow-track-oil">
              {/* Viscous heavy oil wave */}
              <path
                className="fluid-wave-oil"
                d="M-432,54 Q-378,40 -324,54 T-216,54 T-108,54 T0,54 T108,54 T216,54 T324,54 T432,54 T540,54 T648,54 T756,54 T864,54 L864,80 L-432,80 Z"
                fill="url(#oil-grad)"
              />
              {/* Floating viscous oil droplets/shimmers */}
              <ellipse className="oil-blob ob1" cx="120" cy="60" rx="16" ry="6" fill="#92400E" opacity="0.35" />
              <ellipse className="oil-blob ob2" cx="260" cy="62" rx="20" ry="7" fill="#78350F" opacity="0.3" />
              <ellipse className="oil-blob ob3" cx="380" cy="59" rx="14" ry="5" fill="#92400E" opacity="0.35" />
            </g>
          )}

          {type === 'gas' && (
            <g className="flow-track-gas">
              {/* Ribbon 1: Pink gas wave */}
              <path
                className="gas-ribbon ribbon-1"
                d="M-432,50 Q-378,28 -324,50 T-216,50 T-108,50 T0,50 T108,50 T216,50 T324,50 T432,50 T540,50 T648,50 T756,50 T864,50 L864,66 Q756,82 648,66 T432,66 T216,66 T0,66 T-216,66 T-432,66 Z"
                fill="url(#gas-grad-pink)"
              />
              {/* Ribbon 2: Purple crossing wave */}
              <path
                className="gas-ribbon ribbon-2"
                d="M-432,50 Q-378,72 -324,50 T-216,50 T-108,50 T0,50 T108,50 T216,50 T324,50 T432,50 T540,50 T648,50 T756,50 T864,50 L864,36 Q756,18 648,36 T432,36 T216,36 T0,36 T-216,36 T-432,36 Z"
                fill="url(#gas-grad-purple)"
              />
            </g>
          )}
        </g>

        {/* ── Outer Glass Tube ── */}
        <rect
          x="22"
          y="22"
          width="436"
          height="56"
          rx="16"
          fill={`url(#glass-body-${type})`}
          stroke="#94A3B8"
          strokeWidth="1.5"
          strokeOpacity="0.85"
        />

        {/* Specular glass highlight bar across top */}
        <rect
          x="30"
          y="26"
          width="420"
          height="7"
          rx="3.5"
          fill="#FFFFFF"
          fillOpacity="0.75"
        />

        {/* Left Flange (metal collar with bolts) */}
        <rect
          x="14"
          y="15"
          width="16"
          height="70"
          rx="5"
          fill="url(#metal-flange)"
          stroke="#64748B"
          strokeWidth="1.5"
        />
        <circle cx="22" cy="27" r="2.5" fill="#475569" />
        <circle cx="22" cy="73" r="2.5" fill="#475569" />

        {/* Right Flange (metal collar with bolts) */}
        <rect
          x="450"
          y="15"
          width="16"
          height="70"
          rx="5"
          fill="url(#metal-flange)"
          stroke="#64748B"
          strokeWidth="1.5"
        />
        <circle cx="458" cy="27" r="2.5" fill="#475569" />
        <circle cx="458" cy="73" r="2.5" fill="#475569" />
      </svg>
    </div>
  );
}

export default function LandingPage() {
  const navigate = useNavigate();
  const pipeKeys = ['water', 'oil', 'gas'];

  return (
    <div className="landing-wrap">
      {/* ── Top Navigation Bar ── */}
      <header className="pipewise-nav">
        <div className="nav-brand">
          <PipeWiseLogo />
        </div>

        <div className="status-pill">
          <span className="status-dot"></span>
          <span className="status-text">{STATUS_TEXT}</span>
        </div>
      </header>

      {/* ── Hero Section ── */}
      <section className="hero-section">
        <div className="badge-capsule">
          <span className="badge-sparkle">✦</span>
          <span className="badge-label">{BADGE_TEXT}</span>
        </div>

        <h1 className="hero-title">
          <span className="title-row">{APP_TITLE_PART1}</span>
          <span className="title-row">{APP_TITLE_PART2}</span>
          <span className="title-row title-highlight">{APP_TITLE_PART3}</span>
        </h1>

        <p className="hero-subtitle">{HERO_SUBTITLE}</p>
      </section>

      {/* ── Pipeline Selectors (Stacked Cards matching Figma) ── */}
      <main className="pipeline-cards-list">
        {pipeKeys.map((key) => {
          const cfg = PIPELINES[key];
          return (
            <div
              key={key}
              className={`pipeline-card card-${key}`}
              onClick={() => navigate(`/${key}`)}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  navigate(`/${key}`);
                }
              }}
              aria-label={`Select ${cfg.label} Pipeline analysis`}
            >
              {/* Soft decorative background blob inside card */}
              <div className={`card-blob blob-${key}`}></div>

              {/* Left Column: Metadata */}
              <div className="card-info">
                <div className="meta-tag-row">
                  <span className={`index-box index-${key}`}>{cfg.number}</span>
                  <span className={`category-tag tag-${key}`}>{cfg.tag}</span>
                </div>
                <h2 className="pipeline-title">{cfg.label}</h2>
                <p className="pipeline-desc">{cfg.caption}</p>
              </div>

              {/* Center: Figma Glass Tube Graphic */}
              <div className="card-graphic">
                <FigmaGlassPipe type={key} />
              </div>

              {/* Right: Circular Arrow Action Button */}
              <div className="card-action">
                <button
                  className={`arrow-btn btn-${key}`}
                  tabIndex={-1}
                  aria-hidden="true"
                >
                  <svg
                    width="18"
                    height="18"
                    viewBox="0 0 24 24"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="2.5"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  >
                    <line x1="5" y1="12" x2="19" y2="12"></line>
                    <polyline points="12 5 19 12 12 19"></polyline>
                  </svg>
                </button>
              </div>
            </div>
          );
        })}
      </main>

      {/* ── Footer Tagline ── */}
      <footer className="landing-footer">
        <p className="footer-tagline">{FOOTER_TAGLINE}</p>
      </footer>
    </div>
  );
}
