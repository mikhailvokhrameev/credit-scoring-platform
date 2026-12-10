import { Fragment, useEffect, useRef } from 'react';
import { Link } from 'react-router-dom';
import { gsap } from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';
import './Home.css';

const github = 'https://github.com/mikhailvokhrameev/credit-scoring-platform';

export default function Home() {
  const page = useRef(null);

  useEffect(() => {
    const root = page.current;
    const select = gsap.utils.selector(root);
    gsap.registerPlugin(ScrollTrigger);
    const media = gsap.matchMedia(root);
    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
    const updateHeader = () => {
      root.classList.toggle('scrolled', window.scrollY > 24);
      if (reducedMotion.matches) {
        const scrollable = document.documentElement.scrollHeight - window.innerHeight;
        select('.reading-progress')[0].style.transform = `scaleX(${scrollable > 0 ? window.scrollY / scrollable : 0})`;
      }
    };

    updateHeader();
    window.addEventListener('scroll', updateHeader, { passive: true });
    reducedMotion.addEventListener('change', updateHeader);
    media.add({ motion: '(prefers-reduced-motion: no-preference)', wide: '(min-width: 900px)' }, ({ conditions }) => {
      if (!conditions.motion) return;
      const wide = conditions.wide;
      const intro = gsap.timeline({ defaults: { ease: 'power4.out' } });
      intro
        .from(select('.hero-word'), { yPercent: 118, rotate: 3, duration: 1.15, stagger: 0.055 })
        .from(select('.hero-fade'), { y: 18, opacity: 0, duration: 0.9, stagger: 0.08 }, '-=0.8')
        .from(select('.preview-wrap'), { y: 140, opacity: 0, duration: 1.3 }, '-=0.75');

      gsap.fromTo(select('.reading-progress'), { scaleX: 0 }, {
        scaleX: 1, ease: 'none',
        scrollTrigger: { trigger: root, start: 'top top', end: 'bottom bottom', scrub: 0.3 },
      });
      gsap.fromTo(select('.demo-frame'), { rotateX: wide ? 24 : 12, scale: wide ? 0.9 : 0.96 }, {
        rotateX: 0, scale: 1, ease: 'none',
        scrollTrigger: { trigger: select('.preview-wrap')[0], start: 'top 96%', end: wide ? 'top 18%' : 'top 40%', scrub: 0.7 },
      });
      gsap.fromTo(select('.how-word'), { opacity: 0.65 }, {
        opacity: 1, stagger: 0.05, ease: 'none',
        scrollTrigger: { trigger: select('.how h2')[0], start: 'top 82%', end: 'bottom 48%', scrub: true },
      });
      ScrollTrigger.batch(select('.steps article'), {
        start: 'top 90%', once: true,
        onEnter: (elements) => gsap.from(elements, { y: 34, opacity: 0, duration: 0.95, stagger: 0.07, ease: 'power3.out' }),
      });
      gsap.fromTo(select('.closing'), { scale: 0.9 }, {
        scale: 1, ease: 'none',
        scrollTrigger: { trigger: select('.closing')[0], start: 'top 98%', end: 'top 45%', scrub: 0.6 },
      });
    });

    return () => {
      window.removeEventListener('scroll', updateHeader);
      reducedMotion.removeEventListener('change', updateHeader);
      media.revert();
    };
  }, []);

  return (
    <div className="landing" ref={page}>
      <header className="landing-header">
        <div className="landing-nav">
          <Link className="landing-brand" to="/">Credit Risk Sandbox</Link>
          <nav aria-label="Main navigation">
            <a className="landing-nav-secondary" href="#how-it-works">How it works</a>
            <a className="landing-nav-secondary" href={github}>GitHub</a>
            <Link className="landing-nav-cta" to="/sandbox">Open sandbox <span aria-hidden="true">↗</span></Link>
          </nav>
        </div>
        <div className="reading-progress" aria-hidden="true" />
      </header>
      <main>
        <section className="hero">
          <h1 aria-label="Credit risk, made explainable.">
            <span className="hero-line" aria-hidden="true"><span className="hero-word">Credit</span>{' '}<span className="hero-word">risk,</span></span>
            <span className="hero-line hero-accent" aria-hidden="true"><span className="hero-word">made</span>{' '}<span className="hero-word">explainable.</span></span>
          </h1>
          <p className="hero-fade">Explore how model versions assess the same profile, compare their predictions, and understand what drives the difference.</p>
          <div className="hero-actions hero-fade">
            <Link className="landing-button primary" to="/sandbox">Open sandbox <span aria-hidden="true">↗</span></Link>
            <a className="landing-button secondary" href={github}>View GitHub <span aria-hidden="true">↗</span></a>
          </div>
        </section>
        <section className="preview-wrap" aria-label="Demonstration comparison">
          <div className="demo-frame">
            <div className="demo-top"><strong>Credit Risk Sandbox</strong><span>Demo · illustrative data</span></div>
            <div className="demo-content">
              <div className="demo-profile">
                <p className="demo-label">Applicant profile</p>
                <h2>Demonstration profile</h2>
                <p>Synthetic example · no personal data</p>
                <div className="demo-field"><span>Annual income</span><strong>180,000</strong><small>Home Credit units</small></div>
              </div>
              <div className="demo-results">
                <div className="demo-results-heading"><div><p className="demo-label">Comparison</p><h2>One profile, two versions</h2></div><span className="demo-pill">Demo</span></div>
                <div className="demo-table" role="table" aria-label="Illustrative predicted default probabilities">
                  <div className="demo-row demo-table-head" role="row"><span role="columnheader">Model version</span><span role="columnheader">Predicted PD</span></div>
                  <div className="demo-row" role="row"><span role="cell">Model A · v1</span><strong role="cell">8.4%</strong></div>
                  <div className="demo-row" role="row"><span role="cell">Model B · v2</span><strong role="cell">12.1%</strong></div>
                </div>
                <div className="demo-disagreement"><span>Disagreement</span><strong>3.7 pp</strong></div>
                <p className="demo-note">Illustrative values, not predictions. This preview does not save an experiment.</p>
                <Link className="demo-next" to="/sandbox">Open sandbox <span aria-hidden="true">↗</span></Link>
              </div>
            </div>
          </div>
        </section>
        <section className="how section-width" id="how-it-works">
          <h2 aria-label="From a profile to a more understandable prediction.">
            {['From', 'a', 'profile', 'to', 'a', 'more', 'understandable', 'prediction.'].map((word, index) => (
              <Fragment key={`${word}-${index}`}><span className={`how-word${index > 5 ? ' how-accent' : ''}`} aria-hidden="true">{word}</span>{' '}</Fragment>
            ))}
          </h2>
          <div className="steps">
            <article><h3>Choose a profile</h3><p>Start with a prepared profile or find one by ID, then inspect its available features.</p></article>
            <article><h3>Compare versions</h3><p>Run compatible model versions on the same profile and see their predicted default probabilities.</p></article>
            <article><h3>Explore the result</h3><p>Inspect available explanations and change supported inputs to explore a what-if scenario.</p></article>
          </div>
        </section>
        <section className="repro section-width"><h2>Built to be reproduced.</h2><p>Follow the data preparation, model artifacts and release process in the repository. The sandbox connects an experiment to the model version and its result, so you can trace the conditions behind it.</p><a href={github}>Explore the repository <span aria-hidden="true">↗</span></a></section>
        <section className="closing section-width"><h2>Ready to explore the difference?</h2><p>Start an experiment in the sandbox.</p><Link className="landing-button closing-button" to="/sandbox">Open sandbox <span aria-hidden="true">↗</span></Link></section>
      </main>
      <footer className="landing-footer section-width"><strong>Credit Risk Sandbox</strong><p>A research prototype using the Home Credit Default Risk dataset. Not a lending decision tool.</p><div><a href="#how-it-works">How it works</a><a href={github}>GitHub</a><a href="https://www.kaggle.com/competitions/home-credit-default-risk">Home Credit</a><a href="https://kedhar-components.pages.dev/#teal-treasury-landing">Design reference: Treasury</a></div></footer>
    </div>
  );
}
