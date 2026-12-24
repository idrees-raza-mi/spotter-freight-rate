// Builds REPORT.pdf from REPORT.md with headless Microsoft Edge.
//
//   node tools/build_report_pdf.mjs
//
// Needs Node 18+, Microsoft Edge, and the playwright-core package. Point
// PLAYWRIGHT_CORE at its index.mjs if it is not installed next to this file:
//   PLAYWRIGHT_CORE=file:///path/to/node_modules/playwright-core/index.mjs
import { readFileSync, writeFileSync, unlinkSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const { chromium } = await import(process.env.PLAYWRIGHT_CORE ?? 'playwright-core');

const escape = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
const inline = (s) => escape(s)
  .replace(/`([^`]+)`/g, '<code>$1</code>')
  .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
  .replace(/\[([^\]]+)\]\(([^)]+)\)/g, '<a href="$2">$1</a>');

// A small Markdown subset: headings, paragraphs, lists, tables, images.
function toHtml(md) {
  const lines = md.split(/\r?\n/);
  const out = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }
    const img = line.match(/^!\[([^\]]*)\]\(([^)]+)\)\s*$/);
    if (img) { out.push(`<figure><img src="${img[2]}" alt="${escape(img[1])}"></figure>`); i++; continue; }
    const h = line.match(/^(#{1,3})\s+(.*)$/);
    if (h) { out.push(`<h${h[1].length}>${inline(h[2])}</h${h[1].length}>`); i++; continue; }
    if (line.startsWith('|')) {
      const rows = [];
      while (i < lines.length && lines[i].startsWith('|')) rows.push(lines[i++]);
      const cells = (r) => r.trim().replace(/^\||\|$/g, '').split('|').map((c) => inline(c.trim()));
      const head = cells(rows[0]).map((c) => `<th>${c}</th>`).join('');
      const body = rows.slice(2).map((r) => `<tr>${cells(r).map((c) => `<td>${c}</td>`).join('')}</tr>`).join('');
      out.push(`<table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`);
      continue;
    }
    const list = line.match(/^(\s*)(-|\d+\.)\s+/);
    if (list) {
      const tag = list[2] === '-' ? 'ul' : 'ol';
      const items = [];
      while (i < lines.length && /^\s*(-|\d+\.)\s+/.test(lines[i])) {
        let item = lines[i++].replace(/^\s*(-|\d+\.)\s+/, '');
        while (i < lines.length && /^\s{2,}\S/.test(lines[i])) item += ' ' + lines[i++].trim();
        items.push(`<li>${inline(item)}</li>`);
      }
      out.push(`<${tag}>${items.join('')}</${tag}>`);
      continue;
    }
    const para = [];
    while (i < lines.length && lines[i].trim() && !/^(#|\||!\[|-\s|\d+\.\s)/.test(lines[i])) para.push(lines[i++].trim());
    out.push(`<p>${inline(para.join(' '))}</p>`);
  }
  return out.join('\n');
}

const css = `
  @page { size: A4; margin: 16mm 15mm 16mm 15mm; }
  body { font-family: "Segoe UI", system-ui, sans-serif; color: #191919; font-size: 10.2pt; line-height: 1.45; }
  h1 { font-size: 20pt; margin: 0 0 4pt; }
  h2 { font-size: 13.5pt; margin: 18pt 0 6pt; padding-bottom: 3pt; border-bottom: 1px solid #e7e7e7; break-after: avoid; }
  h3 { font-size: 11pt; margin: 12pt 0 4pt; }
  p, li { margin: 0 0 6pt; }
  ul, ol { padding-left: 18pt; margin: 0 0 8pt; }
  table { border-collapse: collapse; width: 100%; margin: 6pt 0 10pt; font-size: 9pt; break-inside: avoid; }
  th, td { border-bottom: 1px solid #e7e7e7; padding: 4pt 6pt; text-align: left; vertical-align: top; }
  th { color: #666; font-weight: 600; border-bottom: 1px solid #c2c2c2; }
  code { font-family: Consolas, monospace; font-size: 9pt; background: #f3f3f3; padding: 0 3px; border-radius: 3px; }
  figure { margin: 8pt 0 12pt; break-inside: avoid; }
  img { width: 100%; }
`;

const md = readFileSync(join(root, 'REPORT.md'), 'utf8');
const html = `<!DOCTYPE html><html><head><meta charset="utf-8"><title>Freight Rate Prediction: Report</title>
<style>${css}</style></head><body>${toHtml(md)}</body></html>`;
const tmp = join(root, 'REPORT.tmp.html');
writeFileSync(tmp, html);
const browser = await chromium.launch({ channel: 'msedge' });
try {
  const page = await browser.newPage();
  await page.goto(pathToFileURL(tmp).href, { waitUntil: 'load' });
  await page.pdf({ path: join(root, 'REPORT.pdf'), format: 'A4', printBackground: true,
    displayHeaderFooter: true, headerTemplate: '<span></span>',
    footerTemplate: '<div style="font-size:8px;color:#888;width:100%;text-align:center"><span class="pageNumber"></span> / <span class="totalPages"></span></div>',
    margin: { top: '16mm', bottom: '18mm', left: '15mm', right: '15mm' } });
  if (process.argv.includes('--screenshot')) {
    await page.setViewportSize({ width: 900, height: 1200 });
    await page.screenshot({ path: join(root, '_scratch', 'report_preview.png'), fullPage: true });
  }
} finally {
  await browser.close();
  unlinkSync(tmp);
}
console.log('Wrote REPORT.pdf');
