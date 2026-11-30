import { BrowserRouter, Routes, Route } from 'react-router-dom';
import LandingPage from './components/LandingPage';
import PipelineAnalysisPage from './components/PipelineAnalysisPage';
import ResultsPage from './components/ResultsPage';
import HistoryDetailPage from './components/HistoryDetailPage';
import './App.css';

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<LandingPage />} />
        <Route path="/:pipelineType" element={<PipelineAnalysisPage />} />
        <Route path="/:pipelineType/results" element={<ResultsPage />} />
        <Route path="/history/:runId" element={<HistoryDetailPage />} />
      </Routes>
    </BrowserRouter>
  );
}
