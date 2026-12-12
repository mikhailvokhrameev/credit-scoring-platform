import { BrowserRouter, Routes, Route, Navigate, Outlet, useLocation } from 'react-router-dom';
import { useState, useEffect } from 'react';
import Dashboard from './pages/Dashboard';
import Models from './pages/Models';
import Navbar from './components/Navbar';
import Home from './pages/Home';

function Workspace() {
  const location = useLocation();
  const [visitedSandbox, setVisitedSandbox] = useState(false);
  const isSandbox = location.pathname === '/sandbox';
  useEffect(() => { if (isSandbox) setVisitedSandbox(true); }, [isSandbox]);
  return <>
    <Navbar />
    <main className="main-content">
      {(visitedSandbox || isSandbox) && <div hidden={!isSandbox}><Dashboard /></div>}
      <Outlet />
    </main>
  </>;
}

export default function App() {
  return (
    <BrowserRouter>
      <div className="app-container">
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/dashboard" element={<Navigate to="/sandbox" replace />} />
          <Route element={<Workspace />}>
            <Route path="/sandbox" element={null} />
            <Route path="/models" element={<Models />} />
          </Route>
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </div>
    </BrowserRouter>
  );
}
