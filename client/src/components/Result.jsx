import React, { useEffect } from 'react';
import { Link, useLocation } from 'react-router-dom';
import { Target, ExternalLink, AlertTriangle } from 'lucide-react';

const venueNames = {
  acl: 'ACL', emnlp: 'EMNLP', naacl: 'NAACL', eacl: 'EACL', aacl: 'AACL', conll: 'CoNLL',
  coling: 'COLING', tacl: 'TACL', findings: 'ACL Findings', iclr: 'ICLR',
};

const outcomes = {
  accepted: ['Accepted', 'bg-green-500/20 text-green-300 border-green-500/40'],
  rejected: ['Rejected', 'bg-red-500/20 text-red-300 border-red-500/40'],
  'desk rejected': ['Desk rejected', 'bg-red-500/20 text-red-300 border-red-500/40'],
  'workshop invite': ['Workshop invite', 'bg-yellow-500/20 text-yellow-200 border-yellow-500/40'],
};
const unknown = ['Outcome unknown', 'bg-white/10 text-gray-300 border-white/20'];

function PaperCard({ paper }) {
  const [label, style] = outcomes[paper.outcome] ?? unknown;
  return (
    <li className="bg-white/5 backdrop-blur-lg rounded-xl p-6 border border-white/10">
      <div className="flex flex-wrap items-center gap-3 mb-2 text-sm">
        <span className="text-purple-300 font-semibold">{venueNames[paper.venue] ?? paper.venue} {paper.year}</span>
        <span className={`px-2 py-0.5 rounded-full border ${style}`}>{label}</span>
      </div>
      <a
        href={paper.url}
        target="_blank"
        rel="noreferrer"
        className="text-lg font-semibold text-white hover:text-purple-300 transition-colors"
      >
        {paper.title} <ExternalLink className="inline w-4 h-4 text-gray-400" aria-label="opens in a new tab" />
      </a>
      <details className="mt-3 text-gray-300">
        <summary className="cursor-pointer text-sm text-gray-400 hover:text-gray-200">Abstract</summary>
        <p className="mt-2 leading-relaxed">{paper.abstract}</p>
      </details>
    </li>
  );
}

function Result() {
  const { state } = useLocation();

  // The search button sits low on the previous page, and the scroll carries over.
  // Braces matter: newer browsers return a promise here, which React would call as cleanup.
  useEffect(() => {
    window.scrollTo(0, 0);
  }, []);

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900">
      <nav className="container mx-auto px-6 py-6">
        <Link to="/" className="inline-flex items-center space-x-2">
          <Target className="w-8 h-8 text-purple-400" />
          <span className="text-2xl font-bold text-white hover:text-purple-300 transition-colors">ConfScope</span>
        </Link>
      </nav>

      <main className="container mx-auto px-6 py-12 max-w-4xl">
        {!state?.results ? (
          <div className="text-center">
            <p className="text-white text-xl mb-4">No results yet</p>
            <Link to="/predict" className="text-purple-400 hover:text-purple-300">Search with your paper</Link>
          </div>
        ) : (
          <>
            <h1 className="text-4xl font-bold text-white mb-2">Similar papers</h1>
            <p className="text-gray-300 mb-6">Closest matches to “{state.title}”</p>
            {state.weak_match && (
              <div className="flex items-start gap-3 mb-6 p-4 bg-yellow-500/15 border border-yellow-500/40 rounded-lg text-yellow-100">
                <AlertTriangle className="w-5 h-5 mt-0.5 shrink-0" />
                <p>No close match. This draft looks outside the NLP and machine learning papers we search.</p>
              </div>
            )}
            <ul className="space-y-4">
              {state.results.map((p) => <PaperCard key={p.url} paper={p} />)}
            </ul>
            <p className="mt-8 text-sm text-gray-400">
              Outcomes are for the papers listed, not a prediction for yours. We only have rejected papers for ICLR, so
              every paper from the other venues shows as accepted.
            </p>
            <Link to="/predict" className="inline-block mt-6 text-purple-400 hover:text-purple-300">Search again</Link>
          </>
        )}
      </main>
    </div>
  );
}

export default Result;
