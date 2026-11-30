/* ── Config: all text, labels, colours in one place ── */

export const APP_BRAND = 'PIPEWISE';
export const APP_SUB_BRAND = 'AI';
export const STATUS_TEXT = 'Predictive monitoring online';
export const BADGE_TEXT = 'INFRASTRUCTURE INTELLIGENCE, REIMAGINED';

export const APP_TITLE_PART1 = 'AI–Based Predictive';
export const APP_TITLE_PART2 = 'Maintenance of';
export const APP_TITLE_PART3 = 'Underground Pipelines';

export const HERO_SUBTITLE =
  'Choose a pipeline to analyse. Our predictive model turns field parameters into clear, actionable maintenance insights.';

export const FOOTER_TAGLINE = 'PREDICT SMARTER  •  MAINTAIN SOONER  •  KEEP COMMUNITIES MOVING';

export const PIPELINES = {
  water: {
    key: 'water',
    number: '01',
    tag: 'CLEAN FLOW INTELLIGENCE',
    label: 'Water',
    caption: 'Detect leaks, pressure changes and corrosion before they interrupt supply.',
    primary: '#0284C7',
    primaryDark: '#0369A1',
    light: '#E0F2FE',
    lightBorder: 'rgba(2, 132, 199, 0.25)',
    arrowBg: '#E0F2FE',
    arrowColor: '#0284C7',
    fluidColor: '#38BDF8',
    fluidDark: '#0284C7',
  },
  oil: {
    key: 'oil',
    number: '02',
    tag: 'ASSET INTEGRITY INSIGHTS',
    label: 'Oil',
    caption: 'Track wall health and flow anomalies across high-value pipeline networks.',
    primary: '#D97706',
    primaryDark: '#B45309',
    light: '#FEF3C7',
    lightBorder: 'rgba(217, 119, 6, 0.25)',
    arrowBg: '#FEF3C7',
    arrowColor: '#D97706',
    fluidColor: '#F59E0B',
    fluidDark: '#B45309',
  },
  gas: {
    key: 'gas',
    number: '03',
    tag: 'CONTINUOUS SAFETY SIGNALS',
    label: 'Gas',
    caption: 'Spot subtle pressure and vibration patterns with predictive monitoring.',
    primary: '#E11D48',
    primaryDark: '#BE123C',
    light: '#FFE4E6',
    lightBorder: 'rgba(225, 29, 72, 0.25)',
    arrowBg: '#FFE4E6',
    arrowColor: '#E11D48',
    fluidColor: '#FB7185',
    fluidDark: '#C084FC',
  },
};

/* ── Strict, Unified Status Configuration matching Requirement 6 ── */
export const STATUS_CONFIG = {
  normal: {
    label: 'Normal',
    color: '#10B981',         // Green
    bgColor: '#ECFDF5',
    borderColor: '#A7F3D0',
    description: 'Nominal baseline hydraulic operation. No anomalies detected.',
  },
  leakage: {
    label: 'Leakage',
    color: '#EF4444',         // Red
    bgColor: '#FEF2F2',
    borderColor: '#FECACA',
    description: 'Active fluid loss with steep downstream pressure drop and flow deficit.',
  },
  blockage: {
    label: 'Blockage',
    color: '#F59E0B',         // Orange / Amber
    bgColor: '#FFFBEB',
    borderColor: '#FDE68A',
    description: 'Severe hydraulic restriction, upstream pressure surge, and choked throughput.',
  },
  corrosion: {
    label: 'Corrosion',
    color: '#B45309',         // Copper / Rust red-brown
    bgColor: '#FFF7ED',
    borderColor: '#FED7AA',
    description: 'Severe wall loss, aggressive electrolyte (low pH / high moisture & chlorides).',
  },
  uncertain: {
    label: 'Uncertain',
    color: '#6B7280',         // Grey
    bgColor: '#F3F4F6',
    borderColor: '#E5E7EB',
    description: 'Transient telemetry signals below classification confidence threshold.',
  },
};

export const API_BASE = ''; // proxied via vite in dev
