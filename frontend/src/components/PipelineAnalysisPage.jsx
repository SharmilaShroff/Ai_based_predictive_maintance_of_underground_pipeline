import React, { useState, useEffect, useCallback } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import {
  STATUS_TEXT,
  PIPELINES,
} from '../config';
import { fetchFeatures, postPredict } from '../api';
import PipeWiseLogo from './PipeWiseLogo';
import './PipelineAnalysisPage.css';

/* ── Section Parameter Configuration Card ── */
function SectionConfigPanel({
  idx,
  compulsoryList,
  optionalList,
  params,
  onChange,
  onAddOptional,
  onRemoveOptional,
  validationErrors = {},
}) {
  // Find which optional features are currently added to this section
  const addedOptionalKeys = Object.keys(params).filter(
    (key) => !compulsoryList.some((c) => c.key === key)
  );

  const availableToAdd = optionalList.filter(
    (opt) => !(opt.key in params)
  );

  return (
    <div className="section-config-card">
      <div className="sec-card-header">
        <div className="sec-badge-row">
          <span className="sec-pill">Section {idx + 1}</span>
          <span className="sec-sensor-lbl">Telemetry Node S{idx + 1}</span>
        </div>
        <span className="sec-param-count">
          {compulsoryList.length} Compulsory + {addedOptionalKeys.length} Optional
        </span>
      </div>

      {/* ── Compulsory Parameters Section ── */}
      <div className="param-group-container">
        <div className="group-header">
          <span className="group-title">Compulsory Parameters</span>
          <span className="group-caption">Required for physical & multi-section gradient analysis (Permanent)</span>
        </div>

        <div className="params-fields-grid">
          {compulsoryList.map((meta) => {
            const hasError = validationErrors[`${idx}_${meta.key}`];
            const val = params[meta.key] ?? '';

            return (
              <div key={meta.key} className={`param-input-box ${hasError ? 'field-error' : ''}`}>
                <div className="p-label-row">
                  <span className="p-label">{meta.label}</span>
                  {meta.unit !== '—' && <span className="p-unit">({meta.unit})</span>}
                  <span className="p-badge-required">Required</span>
                </div>

                {meta.type === 'categorical' ? (
                  <select
                    value={val}
                    onChange={(e) => onChange(idx, meta.key, e.target.value)}
                    className="p-input-control p-select-control"
                    aria-label={meta.label}
                  >
                    <option value="">Select...</option>
                    {meta.options.map((opt) => (
                      <option key={opt} value={opt}>
                        {opt}
                      </option>
                    ))}
                  </select>
                ) : (
                  <input
                    type="number"
                    step="any"
                    value={val}
                    onChange={(e) => onChange(idx, meta.key, e.target.value)}
                    placeholder={meta.placeholder || 'Enter value...'}
                    className="p-input-control"
                    aria-label={meta.label}
                  />
                )}
                {hasError && <span className="field-err-text">Field is required</span>}
              </div>
            );
          })}
        </div>
      </div>

      {/* ── Optional Parameters Section ── */}
      <div className="param-group-container optional-group-container">
        <div className="group-header">
          <span className="group-title">Optional Parameters</span>
          <span className="group-caption">User-added parameters (can be removed anytime)</span>
        </div>

        {addedOptionalKeys.length === 0 ? (
          <p className="no-optional-msg">No optional telemetry parameters added yet. Use the dropdown below to include extras.</p>
        ) : (
          <div className="params-fields-grid">
            {addedOptionalKeys.map((key) => {
              const meta = optionalList.find((opt) => opt.key === key);
              if (!meta) return null;
              const val = params[key] ?? '';

              return (
                <div key={key} className="param-input-box optional-input-box">
                  <div className="p-label-row">
                    <span className="p-label">{meta.label}</span>
                    {meta.unit !== '—' && <span className="p-unit">({meta.unit})</span>}
                    <button
                      type="button"
                      className="btn-delete-optional"
                      onClick={() => onRemoveOptional(idx, key)}
                      title={`Remove optional ${meta.label}`}
                      aria-label={`Remove optional ${meta.label}`}
                    >
                      &times;
                    </button>
                  </div>

                  {meta.type === 'categorical' ? (
                    <select
                      value={val}
                      onChange={(e) => onChange(idx, meta.key, e.target.value)}
                      className="p-input-control p-select-control"
                      aria-label={meta.label}
                    >
                      <option value="">Select...</option>
                      {meta.options.map((opt) => (
                        <option key={opt} value={opt}>
                          {opt}
                        </option>
                      ))}
                    </select>
                  ) : (
                    <input
                      type="number"
                      step="any"
                      value={val}
                      onChange={(e) => onChange(idx, meta.key, e.target.value)}
                      placeholder={meta.placeholder || 'Enter value...'}
                      className="p-input-control"
                      aria-label={meta.label}
                    />
                  )}
                </div>
              );
            })}
          </div>
        )}

        {/* Add optional parameter dropdown */}
        {availableToAdd.length > 0 && (
          <div className="add-opt-dropdown-wrap">
            <select
              className="p-add-dropdown"
              defaultValue=""
              onChange={(e) => {
                if (e.target.value) {
                  onAddOptional(idx, e.target.value);
                  e.target.value = '';
                }
              }}
            >
              <option value="" disabled>
                + Add optional parameter...
              </option>
              {availableToAdd.map((opt) => (
                <option key={opt.key} value={opt.key}>
                  {opt.label} {opt.unit !== '—' ? `(${opt.unit})` : ''}
                </option>
              ))}
            </select>
          </div>
        )}
      </div>
    </div>
  );
}

/* ═════════════════════════════════════════════════════════════════════════
   MAIN PIPELINE ANALYSIS PAGE
   ═════════════════════════════════════════════════════════════════════════ */
export default function PipelineAnalysisPage() {
  const { pipelineType } = useParams();
  const navigate = useNavigate();
  const cfg = PIPELINES[pipelineType];

  const [compulsoryList, setCompulsoryList] = useState([]);
  const [optionalList, setOptionalList] = useState([]);
  const [loading, setLoading] = useState(true);
  const [predicting, setPredicting] = useState(false);
  const [validationMsg, setValidationMsg] = useState(null);
  const [fieldErrors, setFieldErrors] = useState({});

  // Requirement 1: On first load, ALL road and area input fields must be empty.
  // Do NOT auto-fill any default or sample values. Show placeholders only.
  const [road, setRoad] = useState('');
  const [area, setArea] = useState('');
  const [city, setCity] = useState('');
  const [pipelineId, setPipelineId] = useState('');

  // Sections configuration
  const [sectionCount, setSectionCount] = useState(3);
  const [sections, setSections] = useState([]);

  // Load feature schema from backend
  useEffect(() => {
    if (!cfg) return;
    setLoading(true);
    fetchFeatures(pipelineType)
      .then((data) => {
        const comp = data.compulsory || [];
        const opt = data.optional || [];
        setCompulsoryList(comp);
        setOptionalList(opt);

        // Initialize section inputs with empty compulsory parameters
        const initialParams = {};
        comp.forEach((c) => {
          initialParams[c.key] = '';
        });

        setSections(
          Array.from({ length: sectionCount }, () => ({
            params: { ...initialParams },
          }))
        );
        setLoading(false);
      })
      .catch((err) => {
        setValidationMsg(err.message);
        setLoading(false);
      });
  }, [pipelineType]);

  // Adjust section array when sectionCount changes
  useEffect(() => {
    if (compulsoryList.length === 0) return;
    setSections((prev) => {
      const template = prev[0]?.params || {};
      const next = [];
      for (let i = 0; i < sectionCount; i++) {
        next.push(prev[i] || { params: { ...template } });
      }
      return next;
    });
  }, [sectionCount, compulsoryList]);

  const handleParamChange = useCallback((secIdx, key, val) => {
    setSections((prev) =>
      prev.map((s, i) => (i === secIdx ? { ...s, params: { ...s.params, [key]: val } } : s))
    );
    // Clear field error on change
    setFieldErrors((prev) => {
      const copy = { ...prev };
      delete copy[`${secIdx}_${key}`];
      return copy;
    });
  }, []);

  const handleAddOptional = useCallback((secIdx, key) => {
    setSections((prev) =>
      prev.map((s, i) => (i === secIdx ? { ...s, params: { ...s.params, [key]: '' } } : s))
    );
  }, []);

  const handleRemoveOptional = useCallback((secIdx, key) => {
    setSections((prev) =>
      prev.map((s, i) => {
        if (i !== secIdx) return s;
        const p = { ...s.params };
        delete p[key];
        return { ...s, params: p };
      })
    );
  }, []);

  const handleCopySec1ToAll = useCallback(() => {
    if (sections.length === 0) return;
    const src = sections[0].params;
    setSections((prev) => prev.map(() => ({ params: { ...src } })));
    setFieldErrors({});
  }, [sections]);

  const handleCsvUpload = useCallback((e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (ev) => {
      try {
        const text = ev.target.result;
        const lines = text.trim().split('\n');
        if (lines.length < 2) return;
        const headers = lines[0].split(',').map((h) => h.trim());
        const newSecs = lines.slice(1).map((line) => {
          const vals = line.split(',');
          const params = {};
          headers.forEach((h, i) => {
            if (vals[i] !== undefined) params[h] = vals[i].trim();
          });
          return { params };
        });
        if (newSecs.length > 0) {
          setSectionCount(newSecs.length);
          setSections(newSecs);
          setFieldErrors({});
          setValidationMsg(null);
        }
      } catch {
        setValidationMsg('Failed to parse uploaded CSV telemetry data.');
      }
    };
    reader.readAsText(file);
  }, []);

  // Validate Target Segment format: segment ID (e.g. SEG-11) or number with unit (e.g. 250 m)
  const isTargetSegmentValid = (val) => {
    if (!val || !val.trim()) return true; // Optional if blank
    const trimmed = val.trim();
    const segmentIdPattern = /^[A-Za-z]+[A-Za-z0-9\-_.]*$/;
    const numberUnitPattern = /^\d+(\.\d+)?\s*(m|km|ft|mi|meters|miles)$/i;
    return segmentIdPattern.test(trimmed) || numberUnitPattern.test(trimmed);
  };

  // Validate compulsory fields before submission
  const validateForm = () => {
    const errors = {};
    const missingLabels = [];

    // Location validation
    if (!road.trim()) {
      missingLabels.push('Road / Street (Location)');
    }
    if (!area.trim()) {
      missingLabels.push('Area / Locality (Location)');
    }

    // Requirement 5: Target Segment Validation
    if (pipelineId.trim() && !isTargetSegmentValid(pipelineId)) {
      errors['pipeline_id'] = true;
      missingLabels.push("Target Segment (must be a segment ID like 'SEG-11' or a distance like '250 m')");
    }

    // Section compulsory validation
    for (let i = 0; i < sections.length; i++) {
      const p = sections[i].params;
      for (const comp of compulsoryList) {
        const val = p[comp.key];
        if (val === undefined || val === null || String(val).trim() === '') {
          errors[`${i}_${comp.key}`] = true;
          missingLabels.push(`Section ${i + 1}: ${comp.label}`);
        }
      }
    }

    return { isValid: Object.keys(errors).length === 0 && missingLabels.length === 0, errors, missingLabels };
  };

  const handleRunPrediction = async () => {
    const { isValid, errors, missingLabels } = validateForm();
    if (!isValid) {
      setFieldErrors(errors);
      setValidationMsg(
        `Submission blocked. Please fill all required compulsory fields:\n• ${missingLabels.slice(0, 5).join('\n• ')}${
          missingLabels.length > 5 ? `\n...and ${missingLabels.length - 5} more.` : ''
        }`
      );
      return;
    }

    setValidationMsg(null);
    setPredicting(true);

    try {
      const payload = {
        location: {
          road: road.trim(),
          area: area.trim(),
          city: city.trim(),
          pipeline_id: pipelineId.trim(),
        },
        sections: sections.map((s, i) => {
          const formattedParams = {};
          for (const [k, v] of Object.entries(s.params)) {
            const isOpt = optionalList.find((opt) => opt.key === k);
            const isComp = compulsoryList.find((c) => c.key === k);
            const meta = isComp || isOpt;
            if (meta && meta.type === 'numeric') {
              formattedParams[k] = parseFloat(v) || 0;
            } else {
              formattedParams[k] = v;
            }
          }
          return {
            section_number: i + 1,
            sensor_id: `Sensor ${i + 1}`,
            parameters: formattedParams,
          };
        }),
      };

      const resultData = await postPredict(pipelineType, payload);

      // Requirement 4: Clicking "Run Predictive Diagnostic Analysis" must open a NEW PAGE for the output,
      // not show results on the input page.
      navigate(`/${pipelineType}/results`, {
        state: {
          runData: resultData,
          pipelineType: pipelineType,
        },
      });
    } catch (err) {
      setValidationMsg(err.message);
      setPredicting(false);
    }
  };

  if (!cfg) {
    return (
      <div className="unknown-type-page">
        <h2>Unrecognized Pipeline Type</h2>
        <button onClick={() => navigate('/')} className="btn-return">
          Return to Dashboard
        </button>
      </div>
    );
  }

  return (
    <div className={`analysis-container theme-${pipelineType}`}>
      {/* ── Top Navigation Bar ── */}
      <header className="pipewise-nav">
        <div className="nav-brand" onClick={() => navigate('/')} style={{ cursor: 'pointer' }}>
          <PipeWiseLogo />
        </div>

        <div className="nav-controls">
          <button className="back-link-btn" onClick={() => navigate('/')}>
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
              <line x1="19" y1="12" x2="5" y2="12"></line>
              <polyline points="12 19 5 12 12 5"></polyline>
            </svg>
            <span>All Pipelines</span>
          </button>
          <div className="status-pill">
            <span className="status-dot"></span>
            <span className="status-text">{STATUS_TEXT}</span>
          </div>
        </div>
      </header>

      {/* ── Page Header ── */}
      <div className="analysis-hero">
        <div className="hero-meta-row">
          <span className={`index-box index-${pipelineType}`}>{cfg.number}</span>
          <span className={`category-tag tag-${pipelineType}`}>{cfg.tag}</span>
        </div>
        <h1 className="analysis-title">{cfg.label} Pipeline Analysis</h1>
        <p className="analysis-subtitle">
          Configure connected pipeline sections with compulsory hydraulic & corrosion parameters.
        </p>
      </div>

      {loading ? (
        <div className="loader-box">
          <div className="figma-spinner"></div>
          <p>Loading calibrated ML parameters...</p>
        </div>
      ) : (
        <main className="analysis-content-grid">
          {/* ── Location Identification Card ── */}
          <div className="config-card">
            <h2 className="card-heading">1. Location & Pipeline Identification</h2>
            <p className="card-subtext">All fields load empty without sample defaults. Fill in the field location.</p>

            <div className="location-inputs-grid">
              <div className="input-group">
                <label>Road / Street Name *</label>
                <input
                  type="text"
                  value={road}
                  onChange={(e) => setRoad(e.target.value)}
                  placeholder="e.g. 13th Main Road"
                  className="figma-input"
                  required
                />
              </div>

              <div className="input-group">
                <label>Area / Locality *</label>
                <input
                  type="text"
                  value={area}
                  onChange={(e) => setArea(e.target.value)}
                  placeholder="e.g. Sector 4, Indiranagar"
                  className="figma-input"
                  required
                />
              </div>

              <div className="input-group">
                <label>City (Optional)</label>
                <input
                  type="text"
                  value={city}
                  onChange={(e) => setCity(e.target.value)}
                  placeholder="e.g. Bangalore"
                  className="figma-input"
                />
              </div>

              <div className="input-group">
                <label>Target Segment / Asset ID (Optional)</label>
                <input
                  type="text"
                  value={pipelineId}
                  onChange={(e) => {
                    const val = e.target.value;
                    setPipelineId(val);
                    if (val.trim() && !isTargetSegmentValid(val)) {
                      setFieldErrors((prev) => ({ ...prev, pipeline_id: true }));
                    } else {
                      setFieldErrors((prev) => {
                        const copy = { ...prev };
                        delete copy.pipeline_id;
                        return copy;
                      });
                    }
                  }}
                  placeholder="e.g. SEG-11 or 250 m"
                  className={`figma-input ${fieldErrors.pipeline_id ? 'field-error' : ''}`}
                />
                {fieldErrors.pipeline_id && (
                  <span className="field-err-text">Invalid format. Accept only a segment ID (e.g. 'SEG-11') or a number with a unit (e.g. '250 m').</span>
                )}
              </div>
            </div>

            {/* ── Section Segmentation Toolbar ── */}
            <div className="segmentation-toolbar">
              <div className="sec-count-control">
                <label>Number of Connected Sections:</label>
                <input
                  type="number"
                  min="1"
                  max="12"
                  value={sectionCount}
                  onChange={(e) => setSectionCount(Math.max(1, parseInt(e.target.value) || 1))}
                  className="sec-count-input"
                />
              </div>

              <button type="button" className="action-pill-btn" onClick={handleCopySec1ToAll}>
                Copy Section 1 to All
              </button>

              <label className="action-pill-btn file-upload-pill">
                <input type="file" accept=".csv" onChange={handleCsvUpload} hidden />
                Bulk-Fill via CSV
              </label>
            </div>

            {/* ── Connected Sections Parameters Stack ── */}
            <div className="section-panels-stack">
              {sections.map((sec, i) => (
                <SectionConfigPanel
                  key={i}
                  idx={i}
                  compulsoryList={compulsoryList}
                  optionalList={optionalList}
                  params={sec.params}
                  onChange={handleParamChange}
                  onAddOptional={handleAddOptional}
                  onRemoveOptional={handleRemoveOptional}
                  validationErrors={fieldErrors}
                />
              ))}
            </div>

            {/* Validation Message Box */}
            {validationMsg && (
              <div className="validation-error-box" role="alert">
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <circle cx="12" cy="12" r="10"></circle>
                  <line x1="12" y1="8" x2="12" y2="12"></line>
                  <line x1="12" y1="16" x2="12.01" y2="16"></line>
                </svg>
                <div style={{ whiteSpace: 'pre-line' }}>{validationMsg}</div>
              </div>
            )}

            {/* Run Diagnostic Button */}
            <button
              type="button"
              className={`btn-run-prediction btn-run-${pipelineType}`}
              onClick={handleRunPrediction}
              disabled={predicting || !isTargetSegmentValid(pipelineId)}
            >
              {predicting ? (
                <>
                  <span className="btn-spinner"></span>
                  <span>Executing Connected Pipeline Diagnostic...</span>
                </>
              ) : (
                <span>Run Predictive Diagnostic Analysis &rarr;</span>
              )}
            </button>
          </div>
        </main>
      )}
    </div>
  );
}
