#!/usr/bin/env node
'use strict';

// A Continue that escalates again keeps its request open until a human
// resolves it; the page must re-enable the buttons that human needs.
// Run: node --test scripts/test-session-ui.cjs
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { test } = require('node:test');

const html = fs.readFileSync(path.join(__dirname, '../src/escalation/templates/session.html'), 'utf8');
const script = html.slice(html.indexOf('<script>') + 8, html.lastIndexOf('</script>'))
  .replace(/\n\s*load\(\);\s*\n\s*setInterval\(load, 5000\);/, '\n');

test('a re-escalated continuation re-enables the buttons', async () => {
  const el = () => ({ textContent: '', style: {}, className: '', value: '' });
  const els = {};
  let release = null;
  let posts = 0;
  const buttons = [{ disabled: false }, { disabled: false }, { disabled: false }];
  let session = { id: 'abcdef123', task_id: 't', status: 'escalated', updated_at: '2026-12-13T10:00:01Z', iteration_count: 5, summary: '' };
  const sandbox = {
    location: { pathname: '/review/session/abcdef123' },
    document: {
      getElementById: id => (els[id] ||= el()),
      querySelectorAll: () => buttons,
    },
    fetch: async (url, opts) => {
      if (opts && opts.method === 'POST') {
        posts += 1;
        // The first request can be released later; the rest stay open.
        return new Promise(resolve => { if (!release) release = resolve; });
      }
      return { ok: true, json: async () => ({ ...session }) };
    },
    setTimeout: () => {},
  };
  vm.createContext(sandbox);
  vm.runInContext(script, sandbox);
  vm.runInContext('continueIterating()', sandbox);
  assert.equal(release, null, 'no Continue before the first load sets a baseline');
  await vm.runInContext('load()', sandbox);
  vm.runInContext('continueIterating()', sandbox);
  await new Promise(r => setImmediate(r));
  assert.ok(buttons.every(b => b.disabled), 'disabled while the continuation runs');
  await vm.runInContext('load()', sandbox);
  assert.ok(buttons.every(b => b.disabled), 'a poll before the continuation touched the session changes nothing');
  session = { ...session, status: 'escalated', updated_at: '2026-12-13T10:00:02Z' };
  await vm.runInContext('load()', sandbox);
  assert.ok(buttons.every(b => !b.disabled), 're-enabled after re-escalation');

  // A second Continue; the first request then completes late.
  vm.runInContext('continueIterating()', sandbox);
  await new Promise(r => setImmediate(r));
  release({ ok: true, json: async () => ({}) });
  await new Promise(r => setImmediate(r));
  session = { ...session, status: 'escalated', updated_at: '2026-12-13T10:00:03Z' };
  await vm.runInContext('load()', sandbox);
  assert.ok(buttons.every(b => !b.disabled), 'a stale response does not cancel the newer continuation');

  // A pending session cannot continue (its own escalation would unlock it).
  session = { ...session, status: 'pending', updated_at: '2026-12-13T10:00:04Z' };
  await vm.runInContext('load()', sandbox);
  const sent = posts;
  vm.runInContext('continueIterating()', sandbox);
  assert.equal(posts, sent, 'no Continue while the review is pending');

  // An older escalation delivered late does not unlock a running review.
  session = { ...session, status: 'escalated', updated_at: '2026-12-13T10:00:05Z' };
  await vm.runInContext('load()', sandbox);
  vm.runInContext('continueIterating()', sandbox);
  await new Promise(r => setImmediate(r));
  assert.equal(posts, sent + 1);
  session = { ...session, status: 'escalated', updated_at: '2026-12-13T10:00:02Z' };
  await vm.runInContext('load()', sandbox);
  assert.ok(buttons.every(b => b.disabled), 'an older revision is not a new escalation');

  // A re-escalation in the same millisecond as the baseline still counts.
  assert.ok(vm.runInContext("stampNs('2026-12-13T10:00:00.123900000+00:00') > stampNs('2026-12-13T10:00:00.123100000+00:00')", sandbox));
  assert.ok(vm.runInContext("stampNs('2026-12-13T10:00:01Z') > stampNs('2026-12-13T10:00:00.999999999Z')", sandbox));
});
