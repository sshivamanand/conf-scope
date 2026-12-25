const BASE = import.meta.env.VITE_API_URL ?? 'http://127.0.0.1:5001';

async function post(path, options) {
  let res;
  try {
    res = await fetch(`${BASE}${path}`, { method: 'POST', ...options });
  } catch {
    throw new Error('Could not reach the server. Check that it is running.');
  }
  const data = await res.json().catch(() => null);
  if (!res.ok || !data) {
    throw new Error(data?.error ?? 'Something went wrong on the server. Please try again.');
  }
  return data;
}

export function extractPaper(file) {
  const body = new FormData();
  body.append('file', file);
  return post('/api/extract', { body });
}

export function findSimilar(title, abstract) {
  return post('/api/similar', {
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ title, abstract }),
  });
}
