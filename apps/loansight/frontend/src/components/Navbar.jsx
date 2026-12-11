import { Link } from 'react-router-dom';
import { SunIcon, MoonIcon } from './Icons';

export default function Navbar({ theme, toggleTheme }) {
  return (
    <nav className="bg-header border-b border-border px-4 sm:px-8 min-h-16 flex flex-wrap items-center justify-between gap-3 sticky top-0 z-[100]">
      <Link to="/" className="font-bold text-sm sm:text-lg tracking-tight text-main">Credit Risk Sandbox</Link>
      <div className="flex items-center gap-3 sm:gap-6">
        <Link to="/sandbox" className="text-sm text-muted hover:text-main">Experiments</Link>
        <Link to="/models" className="text-sm text-muted hover:text-main">Models</Link>
        <button onClick={toggleTheme} aria-label="Toggle theme" className="text-main">
          {theme === 'light' ? <MoonIcon /> : <SunIcon />}
        </button>
      </div>
    </nav>
  );
}
