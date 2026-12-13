#!/usr/bin/env node
'use strict';

// loadModels renders llama-swap metadata; a hostile model id or port must not
// become markup or inline script. Run: node --test scripts/test-models-ui.cjs
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { test } = require('node:test');

const html = fs.readFileSync(path.join(__dirname, '../src/escalation/templates/main_dashboard.html'), 'utf8');

function slice(from, to) {
  const start = html.indexOf(from);
  const end = html.indexOf(to, start);
  assert.ok(start >= 0 && end > start, `missing ${from}`);
  return html.slice(start, end);
}

test('a hostile model id and port are escaped', async () => {
  const list = { innerHTML: '' };
  const hostile = 'x"><img src=x onerror=alert(1)>';
  const sandbox = {
    document: { getElementById: () => list },
    fetch: async url => ({
      json: async () => (url.includes('engines')
        ? { models: [] }
        : { data: [{ id: hostile, port: '1<b>' }] }),
    }),
  };
  vm.createContext(sandbox);
  vm.runInContext(slice('function escHtml', '// === hf-preflight') + slice('async function loadModels', 'function copyOmpValue'), sandbox);
  await vm.runInContext('loadModels()', sandbox);
  assert.doesNotMatch(list.innerHTML, /<img|<b>/);
  assert.match(list.innerHTML, /data-key="x&quot;&gt;&lt;img/);
  assert.doesNotMatch(list.innerHTML, /copyOmpValue\(\x27/);
});
