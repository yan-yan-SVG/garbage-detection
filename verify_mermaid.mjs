// 校验 README 中所有 mermaid 代码块能否被官方解析器正确解析
import fs from 'fs';
import { JSDOM } from 'jsdom';

// mermaid 的 flowchart 解析器会用 DOMPurify 清洗标签文本，
// Node 环境里没有 DOM 会直接报 "DOMPurify.sanitize is not a function"，
// 这不是语法错误，所以先补一个最小 DOM 环境。
const dom = new JSDOM('<!doctype html><html><body></body></html>');
global.window = dom.window;
global.document = dom.window.document;
try {
  Object.defineProperty(global, 'navigator', {
    value: dom.window.navigator, configurable: true,
  });
} catch { /* Node 22 的 navigator 是只读 getter，忽略 */ }
global.Element = dom.window.Element;
global.SVGElement = dom.window.SVGElement;
global.Node = dom.window.Node;
global.DOMParser = dom.window.DOMParser;

const md = fs.readFileSync(process.argv[2], 'utf-8');
const blocks = [];
const re = /```mermaid\r?\n([\s\S]*?)```/g;
let m;
let i = 0;
while ((m = re.exec(md)) !== null) {
  i += 1;
  blocks.push({ index: i, code: m[1] });
}
console.log('找到 ' + blocks.length + ' 个 mermaid 块');

const mermaid = (await import('mermaid')).default;
mermaid.initialize({ startOnLoad: false, securityLevel: 'loose' });

let failed = 0;
for (const b of blocks) {
  const firstLine = b.code.trim().split('\n')[0];
  try {
    await mermaid.parse(b.code);
    console.log('  [OK]   块 #' + b.index + '  (' + firstLine + ')');
  } catch (e) {
    failed += 1;
    console.log('  [FAIL] 块 #' + b.index + '  (' + firstLine + ')');
    console.log('         ' + String(e.message || e).split('\n').slice(0, 6).join('\n         '));
  }
}
console.log(failed === 0 ? '\n全部通过' : '\n' + failed + ' 个块解析失败');
process.exit(failed === 0 ? 0 : 1);
