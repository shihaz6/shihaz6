// Generates self-hosted GitHub stats cards (SVG) in the AlchemyX copper theme.
// Runs in GitHub Actions with Node 20+, no dependencies.
// Env: GITHUB_TOKEN, USERNAME, OUT_DIR (default "dist"), EXCLUDE_LANGS (comma list), MOCK=1 for local preview.
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const USER = process.env.USERNAME || "shihaz6";
const OUT = process.env.OUT_DIR || "dist";
const EXCLUDE = (process.env.EXCLUDE_LANGS || "").split(",").map((s) => s.trim().toLowerCase()).filter(Boolean);

const C = {
  bg1: "#15110d", bg2: "#1d1610", border: "#3a2a1c",
  text: "#f0e6da", muted: "#9a8b7b", faint: "#5c4d40",
  copper: "#C87533", copperLight: "#E0A96D", copperDark: "#7a4420",
};
const LANG_COLORS = ["#C87533", "#E0A96D", "#B5532B", "#D9C3A5", "#8C4A1F", "#7d8590"];
const FONT = `'Segoe UI', Ubuntu, 'Helvetica Neue', Helvetica, Arial, sans-serif`;

// ---------- data ----------
async function gql(query, variables) {
  const res = await fetch("https://api.github.com/graphql", {
    method: "POST",
    headers: { Authorization: `bearer ${process.env.GITHUB_TOKEN}`, "Content-Type": "application/json" },
    body: JSON.stringify({ query, variables }),
  });
  const json = await res.json();
  if (!res.ok || json.errors) throw new Error(JSON.stringify(json.errors || json));
  return json.data;
}

async function fetchData() {
  const base = await gql(
    `query($login:String!){ user(login:$login){
      createdAt
      allPublic: repositories(privacy:PUBLIC, ownerAffiliations:OWNER){ totalCount }
      repos: repositories(first:100, privacy:PUBLIC, ownerAffiliations:OWNER, isFork:false){
        nodes{ stargazerCount languages(first:10, orderBy:{field:SIZE, direction:DESC}){ edges{ size node{ name } } } }
      }
    }}`,
    { login: USER }
  );
  const u = base.user;
  const days = new Map();
  let commits = 0, prs = 0, issues = 0;
  const now = new Date();
  let from = new Date(u.createdAt);
  while (from < now) {
    const to = new Date(Math.min(now.getTime(), from.getTime() + 365 * 864e5));
    const d = await gql(
      `query($login:String!,$from:DateTime!,$to:DateTime!){ user(login:$login){ contributionsCollection(from:$from,to:$to){
        totalCommitContributions totalPullRequestContributions totalIssueContributions
        contributionCalendar{ weeks{ contributionDays{ date contributionCount } } }
      }}}`,
      { login: USER, from: from.toISOString(), to: to.toISOString() }
    );
    const cc = d.user.contributionsCollection;
    commits += cc.totalCommitContributions; prs += cc.totalPullRequestContributions; issues += cc.totalIssueContributions;
    for (const w of cc.contributionCalendar.weeks) for (const day of w.contributionDays) days.set(day.date, day.contributionCount);
    from = new Date(to.getTime() + 1000);
  }
  const langs = {};
  let stars = 0;
  let langRepos = 0;
  for (const r of u.repos.nodes) {
    stars += r.stargazerCount;
    // each repo counts equally: its languages split one "vote" by code size,
    // so a few huge files (e.g. notebooks with outputs) can't dominate the card
    const edges = r.languages.edges.filter((e) => !EXCLUDE.includes(e.node.name.toLowerCase()));
    const total = edges.reduce((s, e) => s + e.size, 0);
    if (!total) continue;
    langRepos++;
    for (const e of edges) langs[e.node.name] = (langs[e.node.name] || 0) + e.size / total;
  }
  const createdDay = u.createdAt.slice(0, 10);
  const calendar = [...days.entries()].filter(([d]) => d >= createdDay).sort(([a], [b]) => a.localeCompare(b));
  return { createdAt: u.createdAt, repos: u.allPublic.totalCount, langRepos, stars, commits, prs, issues, calendar, langs };
}

function mockData() {
  const calendar = [];
  const start = new Date("2026-07-02");
  for (let t = start; t <= new Date("2026-12-04"); t = new Date(t.getTime() + 864e5)) {
    const m = t.getMonth();
    const base = m >= 9 ? 18 : m >= 7 ? 3 : 1;
    calendar.push([t.toISOString().slice(0, 10), Math.random() < 0.25 ? 0 : Math.round(Math.random() * base * 2)]);
  }
  return {
    createdAt: "2026-07-02T10:00:00Z", repos: 13, langRepos: 12, stars: 3, commits: 1104, prs: 41, issues: 9, calendar,
    langs: { TypeScript: 520000, Python: 300000, JavaScript: 70000, "Jupyter Notebook": 60000, Java: 40000, CSS: 20000, HTML: 9000 },
  };
}

// ---------- helpers ----------
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (n) => n.toLocaleString("en-US");
const MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const short = (d) => { const x = new Date(d + "T00:00:00Z"); return `${MON[x.getUTCMonth()]} ${x.getUTCDate()}`; };
const plural = (n, w) => `${fmt(n)} ${w}${n === 1 ? "" : "s"}`;
const range = (a, b) => (!a ? "No streak yet" : a === b ? short(a) : `${short(a)} – ${short(b)}`);

function streaks(cal) {
  let longest = { len: 0 }, run = { len: 0 };
  for (const [d, c] of cal) {
    if (c > 0) { run = run.len ? { ...run, len: run.len + 1, end: d } : { len: 1, start: d, end: d }; if (run.len > longest.len) longest = { ...run }; }
    else run = { len: 0 };
  }
  // current: today without contributions yet doesn't break the streak
  let i = cal.length - 1;
  if (i >= 0 && cal[i][1] === 0) i--;
  let cur = { len: 0 };
  for (; i >= 0 && cal[i][1] > 0; i--) cur = { len: cur.len + 1, start: cal[i][0], end: cur.end || cal[i][0] };
  return { cur, longest };
}

function smoothPath(pts) {
  if (pts.length < 2) return "";
  let d = `M${pts[0][0].toFixed(1)},${pts[0][1].toFixed(1)}`;
  for (let i = 0; i < pts.length - 1; i++) {
    const p0 = pts[i - 1] || pts[i], p1 = pts[i], p2 = pts[i + 1], p3 = pts[i + 2] || p2;
    const c1 = [p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6];
    const c2 = [p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6];
    d += ` C${c1[0].toFixed(1)},${c1[1].toFixed(1)} ${c2[0].toFixed(1)},${c2[1].toFixed(1)} ${p2[0].toFixed(1)},${p2[1].toFixed(1)}`;
  }
  return d;
}

const frame = (w, h, body) => `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" font-family="${FONT}">
<defs>
  <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="${C.bg1}"/><stop offset="1" stop-color="${C.bg2}"/></linearGradient>
  <linearGradient id="area" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="${C.copper}" stop-opacity="0.45"/><stop offset="1" stop-color="${C.copper}" stop-opacity="0"/></linearGradient>
  <linearGradient id="ring" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="${C.copperLight}"/><stop offset="1" stop-color="${C.copper}"/></linearGradient>
</defs>
<rect x="0.5" y="0.5" width="${w - 1}" height="${h - 1}" rx="14" fill="url(#bg)" stroke="${C.border}"/>
${body}
</svg>`;

// ---------- cards ----------
function statsCard(d) {
  const W = 820, H = 230;
  const total = d.calendar.reduce((s, [, c]) => s + c, 0);
  const { cur, longest } = streaks(d.calendar);
  const joined = new Date(d.createdAt);
  const updated = new Date().toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: process.env.TZ || "Asia/Colombo" });

  // weekly totals, last 26 weeks
  const weeks = [];
  // rolling 7-day buckets counted back from the latest day, so the last point is always a full week
  for (let end = d.calendar.length; end > 0; end -= 7) {
    const chunk = d.calendar.slice(Math.max(0, end - 7), end);
    weeks.unshift({ start: chunk[0][0], n: chunk.reduce((s, [, c]) => s + c, 0) });
  }
  const recent = weeks.slice(-26);
  const cx = 500, cw = 290, cy = 62, ch = 112;
  const max = Math.max(1, ...recent.map((w) => w.n));
  const pts = recent.map((w, i) => [cx + (recent.length === 1 ? cw : (i / (recent.length - 1)) * cw), cy + ch - (w.n / max) * ch]);
  const line = smoothPath(pts);
  const area = line ? `${line} L${cx + cw},${cy + ch} L${cx},${cy + ch} Z` : "";
  let lastMonth = -1;
  const monthLabels = recent.map((w, i) => {
    const m = new Date(w.start + "T00:00:00Z").getUTCMonth();
    if (m === lastMonth || i > recent.length - 2) return "";
    lastMonth = m;
    return `<text x="${pts[i][0].toFixed(1)}" y="${cy + ch + 18}" font-size="10" fill="${C.muted}" text-anchor="middle">${MON[m]}</text>`;
  }).join("");

  const R = 34, circ = 2 * Math.PI * R;
  const ringFrac = longest.len ? Math.min(1, cur.len / longest.len) : 0;

  const stat = (x, value, label, sub, delay) => `<g>
    <text x="${x}" y="120" font-size="34" font-weight="700" fill="${C.text}" text-anchor="middle">${esc(value)}</text>
    <text x="${x}" y="158" font-size="13" font-weight="600" fill="${C.text}" text-anchor="middle">${esc(label)}</text>
    <text x="${x}" y="176" font-size="11" fill="${C.muted}" text-anchor="middle">${esc(sub)}</text></g>`;

  const body = `
<text x="28" y="36" font-size="12" font-weight="600" letter-spacing="1.5" fill="${C.copper}">GITHUB ACTIVITY</text>
<text x="${W - 28}" y="36" font-size="11" fill="${C.faint}" text-anchor="end">updated ${esc(updated)}</text>
${stat(95, fmt(total), "Contributions", `since ${MON[joined.getUTCMonth()]} ${joined.getUTCFullYear()}`, 0.1)}
<line x1="170" y1="70" x2="170" y2="180" stroke="${C.border}"/>
<g>
  <circle cx="245" cy="108" r="${R}" fill="none" stroke="${C.border}" stroke-width="6"/>
  <circle cx="245" cy="108" r="${R}" fill="none" stroke="url(#ring)" stroke-width="6" stroke-linecap="round"
    stroke-dasharray="${(circ * Math.max(ringFrac, cur.len ? 0.04 : 0)).toFixed(1)} ${circ.toFixed(1)}" transform="rotate(-90 245 108)"/>
  <text x="245" y="119" font-size="30" font-weight="700" fill="${C.text}" text-anchor="middle">${cur.len}</text>
  <text x="245" y="166" font-size="13" font-weight="600" fill="${C.copper}" text-anchor="middle">Current streak</text>
  <text x="245" y="184" font-size="11" fill="${C.muted}" text-anchor="middle">${esc(range(cur.start, cur.end))}</text>
</g>
<line x1="320" y1="70" x2="320" y2="180" stroke="${C.border}"/>
${stat(395, String(longest.len), "Longest streak", range(longest.start, longest.end), 0.4)}
<line x1="470" y1="56" x2="470" y2="194" stroke="${C.border}"/>
<text x="${cx}" y="58" font-size="11" fill="${C.muted}">Contributions per week</text>
<text x="${cx + cw}" y="58" font-size="11" fill="${C.faint}" text-anchor="end">peak ${fmt(max)}</text>
<line x1="${cx}" y1="${cy + ch}" x2="${cx + cw}" y2="${cy + ch}" stroke="${C.border}"/>
<path d="${area}" fill="url(#area)"/>
<path d="${line}" fill="none" stroke="${C.copper}" stroke-width="2.2" stroke-linecap="round"/>
${pts.length ? `<circle cx="${pts.at(-1)[0].toFixed(1)}" cy="${pts.at(-1)[1].toFixed(1)}" r="3.5" fill="${C.copperLight}"/>` : ""}
${monthLabels}
<text x="28" y="${H - 18}" font-size="11" fill="${C.muted}">${plural(d.commits, "commit")}  ·  ${plural(d.prs, "pull request")}  ·  ${plural(d.issues, "issue")}  ·  ${plural(d.repos, "public repo")}  ·  ${plural(d.stars, "star")}</text>`;
  return frame(W, H, body);
}

function languagesCard(d) {
  const W = 820, H = 150;
  const entries = Object.entries(d.langs).sort((a, b) => b[1] - a[1]);
  const sum = entries.reduce((s, [, v]) => s + v, 0) || 1;
  let top = entries.slice(0, 5);
  const rest = entries.slice(5).reduce((s, [, v]) => s + v, 0);
  if (rest > 0) top.push(["Other", rest]);
  const bx = 28, bw = W - 56, by = 54, bh = 10;
  let x = bx;
  const segs = top.map(([, v], i) => {
    const w = (v / sum) * bw;
    const r = `<rect x="${x.toFixed(1)}" y="${by}" width="${Math.max(w - 2, 1).toFixed(1)}" height="${bh}" fill="${LANG_COLORS[i]}"/>`;
    x += w;
    return r;
  }).join("");
  const colW = bw / 3;
  const legend = top.map(([name, v], i) => {
    const lx = bx + (i % 3) * colW, ly = 96 + Math.floor(i / 3) * 26;
    return `<g>
      <circle cx="${lx + 5}" cy="${ly - 4}" r="5" fill="${LANG_COLORS[i]}"/>
      <text x="${lx + 18}" y="${ly}" font-size="13" fill="${C.text}">${esc(name)}</text>
      <text x="${lx + colW - 24}" y="${ly}" font-size="12" fill="${C.muted}" text-anchor="end">${((v / sum) * 100).toFixed(1)}%</text></g>`;
  }).join("");
  const body = `
<text x="28" y="36" font-size="12" font-weight="600" letter-spacing="1.5" fill="${C.copper}">MOST USED LANGUAGES</text>
<text x="${W - 28}" y="36" font-size="11" fill="${C.faint}" text-anchor="end">share of ${d.langRepos} public repos</text>
<clipPath id="bar"><rect x="${bx}" y="${by}" width="${bw}" height="${bh}" rx="5"/></clipPath>
<rect x="${bx}" y="${by}" width="${bw}" height="${bh}" rx="5" fill="${C.border}"/>
<g clip-path="url(#bar)">${segs}</g>
${legend}`;
  return frame(W, H, body);
}

const data = process.env.MOCK ? mockData() : await fetchData();
mkdirSync(OUT, { recursive: true });
writeFileSync(join(OUT, "stats.svg"), statsCard(data));
writeFileSync(join(OUT, "languages.svg"), languagesCard(data));
console.log(`Wrote cards for ${USER}: ${data.calendar.length} days, ${Object.keys(data.langs).length} languages`);
