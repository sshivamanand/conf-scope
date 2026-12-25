import React, { useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { Target, Upload, Loader2, Search } from 'lucide-react';
import { extractPaper, findSimilar } from '../api';

const inputClass =
  'w-full bg-white/10 border border-white/20 rounded-lg px-4 py-3 text-white placeholder-gray-500 focus:outline-none focus:border-purple-400';

function Predict() {
  const [fileName, setFileName] = useState('');
  const [title, setTitle] = useState('');
  const [abstract, setAbstract] = useState('');
  const [busy, setBusy] = useState(''); // '', 'reading' or 'searching'
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const navigate = useNavigate();

  const handleFile = async (e) => {
    const file = e.target.files[0];
    e.target.value = ''; // lets the same file be chosen again
    if (!file) return;
    setError('');
    setNotice('');
    setFileName(file.name);
    setBusy('reading');
    try {
      const paper = await extractPaper(file);
      setTitle(paper.title);
      setAbstract(paper.abstract);
      const missing = [!paper.title && 'title', !paper.abstract && 'abstract'].filter(Boolean);
      setNotice(
        missing.length
          ? `We couldn't find the ${missing.join(' or ')} in this PDF. Please paste it below.`
          : 'Check that the title and abstract below are right, then search.'
      );
    } catch (err) {
      setFileName('');
      setError(err.message);
    } finally {
      setBusy('');
    }
  };

  const handleSearch = async (e) => {
    e.preventDefault();
    setError('');
    setBusy('searching');
    try {
      const found = await findSimilar(title, abstract);
      navigate('/result', { state: { title, ...found } });
    } catch (err) {
      setError(err.message);
      setBusy('');
    }
  };

  const handleClear = () => {
    setFileName('');
    setTitle('');
    setAbstract('');
    setError('');
    setNotice('');
  };

  const ready = title.trim() && abstract.trim() && !busy;

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900">
      <nav className="container mx-auto px-6 py-6">
        <Link to="/" className="inline-flex items-center space-x-2">
          <Target className="w-8 h-8 text-purple-400" />
          <span className="text-2xl font-bold text-white hover:text-purple-300 transition-colors">ConfScope</span>
        </Link>
      </nav>

      <main className="container mx-auto px-6 py-12 max-w-4xl">
        <h1 className="text-4xl md:text-5xl font-bold text-white mb-4 text-center">Find Similar Papers</h1>
        <p className="text-gray-400 text-center mb-12 max-w-2xl mx-auto">
          Upload your draft or paste its title and abstract. Your PDF is read once and not stored.
        </p>

        <form onSubmit={handleSearch} className="bg-white/5 backdrop-blur-lg rounded-xl p-8 border border-white/10 space-y-6">
          <div>
            <input
              type="file"
              accept=".pdf,application/pdf"
              onChange={handleFile}
              disabled={Boolean(busy)}
              className="peer sr-only"
              id="pdf-upload"
            />
            <label
              htmlFor="pdf-upload"
              className="flex flex-col items-center justify-center space-y-3 bg-white/10 border-2 border-dashed border-purple-400/50 rounded-lg p-8 cursor-pointer hover:bg-white/15 transition-all duration-300 peer-focus-visible:ring-2 peer-focus-visible:ring-purple-400"
            >
              {busy === 'reading' ? (
                <Loader2 className="w-10 h-10 text-purple-400 animate-spin" />
              ) : (
                <Upload className="w-10 h-10 text-purple-400" />
              )}
              <span className="text-gray-300 text-lg text-center break-all">
                {busy === 'reading' ? 'Reading your paper...' : fileName || 'Click to upload your paper'}
              </span>
              <span className="text-gray-400 text-sm">PDF, up to 30 MB</span>
            </label>
          </div>

          <div aria-live="polite">
            {error && (
              <div className="p-4 bg-red-500/20 border border-red-500/50 rounded-lg text-red-300">{error}</div>
            )}
            {!error && notice && (
              <div className="p-4 bg-purple-500/20 border border-purple-400/50 rounded-lg text-purple-100">{notice}</div>
            )}
          </div>

          <div>
            <label htmlFor="title" className="block text-white font-semibold mb-2">Title</label>
            <input id="title" value={title} onChange={(e) => setTitle(e.target.value)} className={inputClass} />
          </div>
          <div>
            <label htmlFor="abstract" className="block text-white font-semibold mb-2">Abstract</label>
            <textarea
              id="abstract"
              rows={9}
              value={abstract}
              onChange={(e) => setAbstract(e.target.value)}
              className={inputClass}
            />
          </div>

          <div className="flex space-x-4">
            <button
              type="submit"
              disabled={!ready}
              className="flex-1 flex items-center justify-center space-x-2 bg-gradient-to-r from-purple-500 to-pink-500 text-white px-6 py-4 rounded-lg font-semibold hover:from-purple-600 hover:to-pink-600 transition-all duration-300 shadow-lg disabled:opacity-50 disabled:cursor-not-allowed"
            >
              {busy === 'searching' ? <Loader2 className="w-5 h-5 animate-spin" /> : <Search className="w-5 h-5" />}
              <span>{busy === 'searching' ? 'Searching...' : 'Find similar papers'}</span>
            </button>
            <button
              type="button"
              onClick={handleClear}
              disabled={Boolean(busy)}
              className="px-6 py-4 bg-white/10 text-white rounded-lg font-semibold hover:bg-white/20 transition-all duration-300 disabled:opacity-50"
            >
              Clear
            </button>
          </div>
        </form>
      </main>
    </div>
  );
}

export default Predict;
