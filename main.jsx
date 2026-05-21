import React from 'react';
import { createRoot } from 'react-dom/client';

const sampleResults = [
  {
    title: 'The Grand Adventure',
    category_name: 'Action',
    price: 19.99,
    stock: 'In stock',
    reason: 'Matches your recent interest in fast-paced adventure titles.',
    tags: ['Action', 'Adventure', 'Popular'],
  },
  {
    title: 'Soft Stories',
    category_name: 'Drama',
    price: 14.5,
    stock: 'Limited',
    reason: 'Similar to items customers with your history often choose.',
    tags: ['Drama', 'Similar users'],
  },
];

function normalize(item) {
  return {
    title: item.title ?? item.product_name ?? 'Untitled item',
    category_name: item.category_name ?? item.category ?? 'Unknown',
    price: Number(item.price ?? 0),
    stock: item.stock ?? item.availability ?? 'Unknown',
    reason: item.reason ?? item.explanation ?? 'Recommended by the system.',
    tags: item.tags ?? [],
  };
}

function cleanExplanation(text) {
  return String(text || '')
    .replace(/\*\*/g, '')
    .replace(/#+\s*/g, '')
    .replace(/\r\n/g, '\n')
    .trim();
}

function splitExplanation(text) {
  const cleaned = cleanExplanation(text);
  if (!cleaned) return [];

  // Normalize to readable paragraph structure even when the model returns one line.
  const normalized = cleaned
    .replace(/\s*(Key Insights:)\s*/gi, '\n\n$1\n')
    .replace(/\s*(Potential Trends:)\s*/gi, '\n\n$1\n')
    .replace(/\s*(By analyzing data like this,)/gi, '\n\n$1')
    .replace(/\s*(-\s+)/g, '\n$1')
    .replace(/\s*(\d+\.)\s+/g, '\n$1 ')
    // break inline labels into separate lines for cleaner reading
    .replace(/\s*(Location:\s*)/gi, '\n$1')
    .replace(/\s*(Age Range:\s*)/gi, '\n$1')
    .replace(/\s*(Demographic Prevalence:\s*)/gi, '\n$1')
    .replace(/\s*(Potential Market Segment:\s*)/gi, '\n$1');

  return normalized
    .split(/\n\s*\n|\n(?=(?:-\s|\d+\.|Location:|Age Range:|Demographic Prevalence:|Potential Market Segment:))/i)
    .map((block) => block.trim())
    .filter(Boolean);
}

function renderInsightLine(text) {
  const labels = [
    'Location',
    'Age Range',
    'Demographic Prevalence',
    'Potential Market Segment',
    'Price Band',
    'Category',
    'Stock',
  ];

  const escaped = labels.map((l) => l.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
  const pattern = new RegExp(`(${escaped.join('|')})(:\\s*)`, 'gi');
  const parts = text.split(pattern);

  if (parts.length === 1) return text;

  const nodes = [];
  for (let i = 0; i < parts.length; i += 1) {
    const chunk = parts[i];
    if (!chunk) continue;

    const next = parts[i + 1];
    const next2 = parts[i + 2];
    if (next !== undefined && next2 !== undefined) {
      nodes.push(chunk);
      nodes.push(
        <span key={`label-${i}`} style={styles.insightLabel}>
          {next}
        </span>,
      );
      nodes.push(next2);
      i += 2;
    }
  }

  return nodes.length ? nodes : text;
}

function normalizeDataframe(dataframe) {
  const columns = Array.isArray(dataframe?.columns) ? dataframe.columns : [];
  const rows = Array.isArray(dataframe?.rows) ? dataframe.rows : [];
  if (!columns.length && !rows.length) return null;
  const inferredColumns = columns.length ? columns : Object.keys(rows[0] || {});
  const normalizedRows = rows.map((row) => {
    const obj = {};
    inferredColumns.forEach((col) => {
      obj[col] = row?.[col];
    });
    return obj;
  });
  return { columns: inferredColumns, rows: normalizedRows };
}

function ResultCard({ item, theme }) {
  return (
    <article style={{ ...styles.resultCard, ...theme.resultCard }}>
      <div style={styles.resultTitleRow}>
        <div>
          <h3 style={{ ...styles.resultTitle, ...theme.resultTitle }}>{item.title}</h3>
          <p style={{ ...styles.resultMeta, ...theme.resultMeta }}>
            {item.category_name} · {item.stock}
          </p>
        </div>
        <div style={{ ...styles.resultPrice, ...theme.resultPrice }}>${Number(item.price || 0).toFixed(2)}</div>
      </div>
      <p style={{ ...styles.resultReason, ...theme.resultReason }}>{item.reason}</p>
      <div style={styles.tagRow}>
        {[item.stock, ...(item.tags || [])]
          .filter(Boolean)
          .slice(0, 4)
          .map((tag) => (
            <span key={tag} style={{ ...styles.tag, ...theme.tag }}>
              {tag}
            </span>
          ))}
      </div>
    </article>
  );
}

function LoadingSkeleton({ theme }) {
  return (
    <div style={styles.skeletonWrap}>
      {Array.from({ length: 6 }).map((_, i) => (
        <div key={i} style={{ ...styles.skeletonCard, ...theme.skeletonCard }}>
          <div style={{ ...styles.skeletonLine, ...theme.skeletonLine, width: '55%' }} />
          <div style={{ ...styles.skeletonLine, ...theme.skeletonLine, width: '80%' }} />
          <div style={{ ...styles.skeletonLine, ...theme.skeletonLine, width: '65%' }} />
        </div>
      ))}
    </div>
  );
}

function AnalyticTableSkeleton({ theme }) {
  return (
    <div style={{ ...styles.tableWrap, ...theme.tableWrap }}>
      <div style={{ ...styles.tableSkeletonHeader, ...theme.tableSkeletonHeader }}>
        {Array.from({ length: 6 }).map((_, i) => (
          <div key={i} style={{ ...styles.skeletonLine, ...theme.skeletonLine, width: '100%', marginBottom: 0 }} />
        ))}
      </div>
      {Array.from({ length: 6 }).map((_, rowIdx) => (
        <div key={rowIdx} style={{ ...styles.tableSkeletonRow, ...theme.tableSkeletonRow }}>
          {Array.from({ length: 6 }).map((_, colIdx) => (
            <div
              key={colIdx}
              style={{
                ...styles.skeletonLine,
                ...theme.skeletonLine,
                width: `${60 + ((rowIdx + colIdx) % 5) * 8}%`,
                marginBottom: 0,
              }}
            />
          ))}
        </div>
      ))}
    </div>
  );
}

function App() {
  const [query, setQuery] = React.useState('');
  const [results, setResults] = React.useState(sampleResults.map(normalize));
  const [dataframe, setDataframe] = React.useState(null);
  const [answer, setAnswer] = React.useState('Top results are shown directly, with a short explanation below.');
  const [loading, setLoading] = React.useState(false);
  const [error, setError] = React.useState('');
  const [intent, setIntent] = React.useState('SEARCH');
  const [showAnalyticSkeleton, setShowAnalyticSkeleton] = React.useState(false);
  const [darkMode, setDarkMode] = React.useState(false);

  async function runQuery(e) {
    e?.preventDefault();

    setLoading(true);
    setError('');
    setShowAnalyticSkeleton(/\b(count|how many|how much|total|sum|average|avg|min|max|highest|lowest|largest|smallest|revenue|sales|group by|aggregate|breakdown|top\s+\d+)\b/i.test(query));

    // clear previous data immediately
    setResults([]);
    setDataframe(null);
    setAnswer('');
    setIntent('SEARCH');

    try {
      const resp = await fetch('/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query }),
      });
      if (!resp.ok) throw new Error(await resp.text());
      const data = await resp.json();

      setResults((data.results || []).map(normalize));
      setDataframe(normalizeDataframe(data.dataframe));
      setAnswer(data.answer || data.explanation_summary || 'Results updated.');
      setIntent(data.intent || 'SEARCH');
    } catch {
      setError('Could not reach the backend. Showing sample results instead.');
      setResults(sampleResults.map(normalize));
      setAnswer('Start the API server to get live results.');
    } finally {
      setShowAnalyticSkeleton(false);
      setLoading(false);
    }
  }

  const theme = darkMode ? darkStyles : lightStyles;

  return (
    <div style={{ ...styles.page, ...theme.page }}>
      <div style={styles.orbA} />
      <div style={styles.orbB} />

      <main style={styles.shell}>
        <section style={{ ...styles.hero, ...theme.hero }}>
          <div style={styles.heroGlow} />
          <div style={styles.heroTopRow}>
            <div>
              <h1 style={{ ...styles.title, ...theme.title }}>DS2 Recommendation Explorer</h1>
            </div>
            <button
              type="button"
              onClick={() => setDarkMode((v) => !v)}
              style={{ ...styles.toggleButton, ...theme.toggleButton }}
            >
              {darkMode ? 'Light mode' : 'Dark mode'}
            </button>
          </div>

          <form onSubmit={runQuery} style={{ ...styles.searchCard, ...theme.searchCard }}>
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Try: top 5 comedy films under $20"
              style={{ ...styles.input, ...theme.input }}
            />
            <button type="submit" style={styles.button} disabled={loading}>
              {loading ? 'Searching...' : 'Explore'}
            </button>
          </form>
        </section>

        {error ? <div style={{ ...styles.error, ...theme.error }}>{error}</div> : null}

        <section style={styles.section}>
          <div style={styles.sectionHeader}>
            <h2 style={{ ...styles.sectionTitle, ...theme.sectionTitle }}>
              {intent === 'ANALYTIC' ? 'Analysis result' : 'Recommended results'}
            </h2>
            <span style={{ ...styles.sectionCount, ...theme.sectionCount }}>
              {loading ? 'Loading…' : intent === 'ANALYTIC' && dataframe ? `${dataframe.rows.length} rows` : `${results.length} items`}
            </span>
          </div>

          {loading ? (
            showAnalyticSkeleton ? <AnalyticTableSkeleton theme={theme} /> : <LoadingSkeleton theme={theme} />
          ) : intent === 'ANALYTIC' && dataframe ? (
            <div style={{ ...styles.tableWrap, ...theme.tableWrap }}>
              <table style={{ ...styles.table, ...theme.table }}>
                <thead>
                  <tr>
                    {dataframe.columns.map((c) => (
                      <th key={c} style={{ ...styles.th, ...theme.th }}>
                        {c}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {dataframe.rows.map((row, i) => (
                    <tr key={i} style={{ ...styles.tr, ...theme.tr }}>
                      {dataframe.columns.map((c) => (
                        <td key={c} style={{ ...styles.td, ...theme.td }}>
                          {String(row?.[c] ?? '')}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div style={styles.resultsGrid}>
              {results.map((r, i) => (
                <ResultCard key={i} item={r} theme={theme} />
              ))}
            </div>
          )}
        </section>

        <section style={styles.section}>
          <div style={styles.sectionHeader}>
            <h2 style={{ ...styles.sectionTitle, ...theme.sectionTitle }}>Explanation</h2>
          </div>
          <div style={{ ...styles.explanationCard, ...theme.explanationCard }}>
            {loading ? (
              <p style={{ ...styles.explanationParagraphMuted, ...theme.explanationParagraphMuted }}>Generating explanation...</p>
            ) : splitExplanation(answer).length ? (
              splitExplanation(answer).map((s, i) => {
                const isHeader = /^(Key Insights:|Potential Trends:)$/i.test(s.trim());
                const isBullet = /^-\s+/.test(s.trim());
                const isNumbered = /^\d+\./.test(s.trim());

                const paragraphStyle = isHeader
                  ? { ...styles.explanationHeading, ...theme.explanationHeading }
                  : isNumbered
                    ? { ...styles.explanationItem, ...theme.explanationItem }
                    : isBullet
                      ? { ...styles.explanationBullet, ...theme.explanationBullet }
                      : { ...styles.explanationParagraph, ...theme.explanationParagraph };

                return (
                  <p key={i} style={paragraphStyle}>
                    {renderInsightLine(s)}
                  </p>
                );
              })
            ) : (
              <p style={{ ...styles.explanationParagraphMuted, ...theme.explanationParagraphMuted }}>No explanation available.</p>
            )}
          </div>
        </section>
      </main>
    </div>
  );
}

const styles = {
  page: {
    minHeight: '100vh',
    padding: 28,
    background: 'linear-gradient(160deg, #eef6ff 0%, #f8fbff 45%, #f0fdfa 100%)',
    position: 'relative',
    overflow: 'hidden',
  },
  orbA: {
    position: 'absolute',
    width: 300,
    height: 300,
    top: -80,
    left: -90,
    borderRadius: '50%',
    background: 'radial-gradient(circle, rgba(99,102,241,.26), rgba(99,102,241,0))',
    filter: 'blur(2px)',
    pointerEvents: 'none',
  },
  orbB: {
    position: 'absolute',
    width: 360,
    height: 360,
    bottom: -120,
    right: -100,
    borderRadius: '50%',
    background: 'radial-gradient(circle, rgba(16,185,129,.16), rgba(16,185,129,0))',
    filter: 'blur(2px)',
    pointerEvents: 'none',
  },
  shell: { maxWidth: 1180, margin: '0 auto', display: 'grid', gap: 20, position: 'relative', zIndex: 2 },
  hero: {
    position: 'relative',
    overflow: 'hidden',
    display: 'grid',
    gap: 14,
    padding: 24,
    borderRadius: 28,
    background: 'rgba(255,255,255,.85)',
    border: '1px solid rgba(148,163,184,.22)',
    boxShadow: '0 20px 50px rgba(15,23,42,.08)',
    animation: 'fadeUp .45s ease-out',
    backdropFilter: 'blur(6px)',
  },
  heroGlow: {
    position: 'absolute',
    width: 360,
    height: 360,
    right: -140,
    top: -170,
    borderRadius: '50%',
    background: 'radial-gradient(circle, rgba(99,102,241,.2), rgba(99,102,241,0))',
    pointerEvents: 'none',
  },
  heroTopRow: { display: 'flex', justifyContent: 'space-between', alignItems: 'start', gap: 12, flexWrap: 'wrap' },
  kicker: { fontSize: 12, fontWeight: 800, letterSpacing: 1.4, textTransform: 'uppercase', color: '#4f46e5', marginBottom: 8 },
  title: { margin: 0, fontSize: 'clamp(1.8rem, 4vw, 2.8rem)', lineHeight: 1.05, color: '#0f172a' },
  subtitle: { margin: '10px 0 0', color: '#475569', fontSize: 15, lineHeight: 1.65, maxWidth: 760 },
  searchCard: {
    display: 'flex',
    gap: 10,
    padding: 14,
    borderRadius: 18,
    background: '#fff',
    border: '1px solid rgba(148,163,184,.2)',
    boxShadow: '0 10px 22px rgba(15,23,42,.06)',
  },
  input: {
    flex: 1,
    borderRadius: 14,
    border: '1px solid #cbd5e1',
    padding: '13px 14px',
    outline: 'none',
    fontSize: 15,
    transition: 'border-color .2s ease, box-shadow .2s ease',
  },
  button: {
    border: 'none',
    borderRadius: 14,
    padding: '12px 18px',
    background: 'linear-gradient(135deg, #4f46e5, #7c3aed)',
    color: '#fff',
    fontWeight: 700,
    cursor: 'pointer',
    transition: 'transform .15s ease, box-shadow .15s ease',
    boxShadow: '0 8px 20px rgba(79,70,229,.3)',
  },
  toggleButton: {
    border: '1px solid rgba(148,163,184,.4)',
    borderRadius: 12,
    padding: '10px 12px',
    background: '#fff',
    color: '#0f172a',
    fontWeight: 700,
    cursor: 'pointer',
  },
  error: { padding: 12, borderRadius: 14, background: '#fff7ed', color: '#9a3412', border: '1px solid #fed7aa' },
  section: { display: 'grid', gap: 10, animation: 'fadeUp .35s ease-out' },
  sectionHeader: { display: 'flex', justifyContent: 'space-between', alignItems: 'center' },
  sectionTitle: { margin: 0, fontSize: 18, color: '#0f172a' },
  sectionCount: { color: '#64748b', fontWeight: 700, fontSize: 13 },
  resultsGrid: { display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: 14 },
  resultCard: {
    padding: 16,
    borderRadius: 18,
    background: '#fff',
    border: '1px solid rgba(148,163,184,.22)',
    boxShadow: '0 12px 28px rgba(15,23,42,.05)',
    animation: 'fadeUp .28s ease-out',
    transition: 'transform .2s ease, box-shadow .2s ease',
  },
  resultTitleRow: { display: 'flex', justifyContent: 'space-between', gap: 10, alignItems: 'start' },
  resultTitle: { margin: 0, fontSize: 16, fontWeight: 800, color: '#0f172a' },
  resultMeta: { margin: '6px 0 0', fontSize: 12, color: '#64748b' },
  resultPrice: { fontWeight: 800, color: '#111827' },
  resultReason: { margin: '12px 0 0', fontSize: 14, lineHeight: 1.55, color: '#334155' },
  tagRow: { display: 'flex', flexWrap: 'wrap', gap: 6, marginTop: 12 },
  tag: { padding: '6px 9px', borderRadius: 999, background: 'rgba(79,70,229,.1)', color: '#4338ca', fontSize: 11, fontWeight: 700 },
  tableWrap: { overflowX: 'auto', borderRadius: 18, background: '#fff', border: '1px solid rgba(148,163,184,.25)', animation: 'fadeUp .3s ease-out' },
  table: { width: '100%', borderCollapse: 'collapse', minWidth: 900 },
  th: { textAlign: 'left', padding: '12px 14px', fontSize: 12, textTransform: 'uppercase', color: '#64748b', borderBottom: '1px solid #e2e8f0', background: '#f8fafc' },
  tr: { borderBottom: '1px solid #e2e8f0' },
  td: { padding: '12px 14px', fontSize: 14, color: '#334155' },
  explanationCard: { padding: 16, borderRadius: 18, background: '#fff', border: '1px solid rgba(148,163,184,.25)' },
  explanationHeading: { margin: '8px 0 8px', fontSize: 15, lineHeight: 1.5, fontWeight: 800, color: '#0f172a' },
  insightLabel: { fontWeight: 800, color: '#4f46e5' },
  explanationParagraph: { margin: '0 0 10px', fontSize: 14.5, lineHeight: 1.65, color: '#334155' },
  explanationBullet: { margin: '0 0 10px', paddingLeft: 8, fontSize: 14.5, lineHeight: 1.65, color: '#334155' },
  explanationItem: { margin: '0 0 14px', fontSize: 14.5, lineHeight: 1.65, color: '#334155', fontWeight: 600 },
  explanationParagraphMuted: { margin: 0, fontSize: 14.5, lineHeight: 1.65, color: '#64748b', fontStyle: 'italic' },
  skeletonWrap: { display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: 14 },
  skeletonCard: { padding: 16, borderRadius: 18, background: '#fff', border: '1px solid rgba(148,163,184,.2)' },
  skeletonLine: {
    height: 12,
    borderRadius: 8,
    marginBottom: 10,
    background: 'linear-gradient(90deg, rgba(226,232,240,.8) 25%, rgba(241,245,249,.95) 50%, rgba(226,232,240,.8) 75%)',
    backgroundSize: '220% 100%',
    animation: 'pulseShimmer 1.5s ease-in-out infinite',
  },
  tableSkeletonHeader: { display: 'grid', gridTemplateColumns: 'repeat(6,1fr)', gap: 10, padding: '12px 14px', borderBottom: '1px solid #e2e8f0', background: '#f8fafc' },
  tableSkeletonRow: { display: 'grid', gridTemplateColumns: 'repeat(6,1fr)', gap: 10, padding: '12px 14px', borderBottom: '1px solid #e2e8f0' },
};

const lightStyles = {
  page: {},
  hero: {},
  kicker: {},
  title: {},
  subtitle: {},
  searchCard: {},
  input: {},
  toggleButton: {},
  error: {},
  sectionTitle: {},
  sectionCount: {},
  resultCard: {},
  resultTitle: {},
  resultMeta: {},
  resultPrice: {},
  resultReason: {},
  tag: {},
  tableWrap: {},
  table: {},
  th: {},
  tr: {},
  td: {},
  explanationCard: {},
  explanationHeading: {},
  explanationParagraph: {},
  explanationBullet: {},
  explanationItem: {},
  explanationParagraphMuted: {},
  skeletonCard: {},
  skeletonLine: {},
  tableSkeletonHeader: {},
  tableSkeletonRow: {},
};

const darkStyles = {
  page: { background: 'radial-gradient(circle at 10% 20%, #111827 0%, #0b1220 45%, #0a0f1c 100%)' },
  hero: { background: 'rgba(15,23,42,.72)', border: '1px solid rgba(71,85,105,.45)' },
  kicker: { color: '#a5b4fc' },
  title: { color: '#f1f5f9' },
  subtitle: { color: '#94a3b8' },
  searchCard: { background: 'rgba(15,23,42,.85)', border: '1px solid rgba(71,85,105,.45)' },
  input: { background: '#0f172a', color: '#e2e8f0', border: '1px solid #334155' },
  toggleButton: { background: '#111827', color: '#e2e8f0', border: '1px solid #334155' },
  error: { background: '#3b1d16', color: '#fdba74', border: '1px solid #7c2d12' },
  sectionTitle: { color: '#e2e8f0' },
  sectionCount: { color: '#94a3b8' },
  resultCard: { background: '#0f172a', border: '1px solid rgba(71,85,105,.5)', boxShadow: '0 12px 24px rgba(2,6,23,.35)' },
  resultTitle: { color: '#f8fafc' },
  resultMeta: { color: '#94a3b8' },
  resultPrice: { color: '#e2e8f0' },
  resultReason: { color: '#cbd5e1' },
  tag: { background: 'rgba(129,140,248,.22)', color: '#c7d2fe' },
  tableWrap: { background: '#0f172a', border: '1px solid rgba(71,85,105,.45)' },
  table: {},
  th: { color: '#94a3b8', background: '#111827', borderBottom: '1px solid #334155' },
  tr: { borderBottom: '1px solid #334155' },
  td: { color: '#e2e8f0' },
  explanationCard: { background: '#0f172a', border: '1px solid rgba(71,85,105,.45)' },
  explanationHeading: { color: '#f8fafc' },
  explanationParagraph: { color: '#cbd5e1' },
  explanationBullet: { color: '#cbd5e1' },
  explanationItem: { color: '#e2e8f0' },
  explanationParagraphMuted: { color: '#94a3b8' },
  skeletonCard: { background: '#0f172a', border: '1px solid #334155' },
  skeletonLine: { background: 'linear-gradient(90deg, rgba(51,65,85,.7) 25%, rgba(71,85,105,.95) 50%, rgba(51,65,85,.7) 75%)' },
  tableSkeletonHeader: { background: '#111827', borderBottom: '1px solid #334155' },
  tableSkeletonRow: { borderBottom: '1px solid #334155' },
};

createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <style>{`
      @keyframes fadeUp {
        from { opacity: 0; transform: translateY(8px); }
        to { opacity: 1; transform: translateY(0); }
      }
      @keyframes pulseShimmer {
        0% { background-position: 100% 0; }
        100% { background-position: -100% 0; }
      }
      button:hover { transform: translateY(-1px); }
      button:disabled { opacity: .75; cursor: not-allowed; transform: none; }
      input:focus { border-color: #6366f1; box-shadow: 0 0 0 4px rgba(99,102,241,.12); }
      article:hover { transform: translateY(-3px); box-shadow: 0 18px 30px rgba(15,23,42,.08); }
    `}</style>
    <App />
  </React.StrictMode>,
);
