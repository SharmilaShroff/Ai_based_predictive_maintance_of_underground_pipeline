import React from 'react';
import './PipeWiseLogo.css';

export default function PipeWiseLogo() {
  return (
    <div className="pw-logo-container">
      <div className="pw-logo-icon-wrap">
        {/* Floating AI Micro-Badge at the top */}
        <span className="pw-ai-badge">AI</span>

        {/* Clean Industrial Pipe Conduit SVG Icon */}
        <svg
          className="pw-pipe-svg"
          width="36"
          height="24"
          viewBox="0 0 36 24"
          fill="none"
          xmlns="http://www.w3.org/2000/svg"
        >
          {/* Main Horizontal Pipe Lumen */}
          <rect x="4" y="8" width="28" height="10" rx="3" fill="#0284C7" />
          
          {/* Fluid Wave Stripe inside Pipe */}
          <path
            d="M 6 13 Q 12 10, 18 13 T 30 13"
            stroke="#7DD3FC"
            strokeWidth="1.8"
            strokeLinecap="round"
          />

          {/* Left Flange Ring */}
          <rect x="2" y="6" width="3.5" height="14" rx="1.5" fill="#0369A1" />

          {/* Right Flange Ring */}
          <rect x="30.5" y="6" width="3.5" height="14" rx="1.5" fill="#0369A1" />

          {/* Central Coupling Joint Ring */}
          <rect x="16.5" y="7" width="3" height="12" rx="1" fill="#38BDF8" />

          {/* Bolt Rivets */}
          <circle cx="3.75" cy="8.5" r="0.75" fill="#BAE6FD" />
          <circle cx="3.75" cy="17.5" r="0.75" fill="#BAE6FD" />
          <circle cx="32.25" cy="8.5" r="0.75" fill="#BAE6FD" />
          <circle cx="32.25" cy="17.5" r="0.75" fill="#BAE6FD" />
        </svg>
      </div>
      <span className="brand-name">
        PipeWise <span className="brand-ai">AI</span>
      </span>
    </div>
  );
}
