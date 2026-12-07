import { Link } from 'react-router-dom';
import { SunIcon, MoonIcon } from './Icons';

export default function Navbar({ theme, toggleTheme }) {
  return (
    <nav className="bg-header border-b border-border px-8 h-16 flex items-center justify-between sticky top-0 z-[100]">
      <Link to="/" className="font-bold text-lg tracking-tight text-main">LoanSight</Link>
      <div className="flex items-center gap-6">
        <Link to="/" className="text-sm text-muted hover:text-main">Experiments</Link>
        <Link to="/models" className="text-sm text-muted hover:text-main">Models</Link>
        <button onClick={toggleTheme} aria-label="Toggle theme" className="text-main">
          {theme === 'light' ? <MoonIcon /> : <SunIcon />}
        </button>
      </div>
    </nav>
  );
}
