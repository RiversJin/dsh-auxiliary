import assert from 'node:assert/strict';
import test from 'node:test';
import { pruneColdToolResults, resolveColdTurn } from '../lib/cold-prune.js';

const HOUR = 60 * 60 * 1000;

function toolMessage(text, callId) {
  return {
    id: `message-${callId}`,
    role: 'user',
    source: { kind: 'tool', callId },
    content: [{
      type: 'tool-result',
      toolCallId: callId,
      content: [{ type: 'text', text }],
    }],
  };
}

function fixture(gapMs = 25 * HOUR) {
  const base = 1_700_000_000_000;
  const events = [];
  const add = (type, time, data, surface = false) => {
    const event = {
      type,
      seq: events.length,
      time,
      data,
      ...(surface ? { surfaceOp: 'append' } : {}),
    };
    events.push(event);
    return event;
  };
  add('turn/start', base, { turn: 1 });
  const old = add('tool/result', base + 1, { turn: 1, step: 1, message: toolMessage('A'.repeat(100), 'old') }, true);
  add('turn/end', base + 2, { turn: 1, reason: { kind: 'completed' } });
  add('turn/start', base + 3, { turn: 2 });
  const recentA = add('tool/result', base + 4, { turn: 2, step: 1, message: toolMessage('B'.repeat(100), 'recent-a') }, true);
  add('turn/end', base + 5, { turn: 2, reason: { kind: 'completed' } });
  add('turn/start', base + 6, { turn: 3 });
  const recentB = add('tool/result', base + 7, { turn: 3, step: 1, message: toolMessage('C'.repeat(100), 'recent-b') }, true);
  add('turn/end', base + 8, { turn: 3, reason: { kind: 'completed' } });
  add('turn/start', base + 8 + gapMs, { turn: 4 });

  const surface = { nodes: [old.seq, recentA.seq, recentB.seq] };
  const session = {
    events,
    surface,
    append(type, data, options) {
      const event = {
        type,
        seq: events.length,
        time: base + 8 + gapMs,
        data,
        ...(options ?? {}),
      };
      events.push(event);
      if (type === 'tool/result') {
        const replace = options.surfaceOp;
        const index = surface.nodes.indexOf(replace.start);
        surface.nodes.splice(index, replace.end - replace.start + 1, event.seq);
      }
      return event;
    },
  };
  return { session, old, recentA, recentB };
}

const pruner = {
  measureContent(blocks) {
    return blocks.reduce((total, block) => total + (block.type === 'text' ? [...block.text].length : 0), 0);
  },
  pruneContent(blocks) {
    const text = blocks.map((block) => block.type === 'text' ? block.text : '').join('');
    if (text.length <= 20) return null;
    return [{ type: 'text', text: `${text.slice(0, 5)}...${text.slice(-5)}` }];
  },
};

function estimate(message) {
  return message.content[0].content.reduce(
    (total, block) => total + (block.type === 'text' ? block.text.length : 0),
    0,
  );
}

const config = {
  enabled: true,
  idleMs: 24 * HOUR,
  protectRecentTurns: 2,
  minSavedTokens: 50,
};

test('24-hour boundary qualifies as a cold turn', () => {
  const { session } = fixture(24 * HOUR);
  const cold = resolveColdTurn(session.events, 2);
  assert.equal(cold?.idleMs, 24 * HOUR);
  assert.deepEqual([...cold.protectedTurns], [2, 3]);
});

test('cold prune keeps the latest two completed turns exact and is idempotent', () => {
  const { session, old, recentA, recentB } = fixture();
  const before = session.events.length;
  const result = pruneColdToolResults(session, pruner, estimate, config);

  assert.equal(result?.pruned, 1);
  assert.equal(result?.tokensSaved, 87);
  assert.equal(session.events.length, before + 2);
  assert.equal(session.events.at(-2).type, 'compaction/prune');
  assert.deepEqual(session.events.at(-2).data.shadowedSeqs, [old.seq]);
  assert.deepEqual(session.surface.nodes.slice(1), [recentA.seq, recentB.seq]);
  assert.match(session.events.at(-1).data.message.content[0].content[0].text, /^AAAAA\.\.\.AAAAA$/);

  const afterFirstPass = session.events.length;
  assert.equal(pruneColdToolResults(session, pruner, estimate, config), undefined);
  assert.equal(session.events.length, afterFirstPass);
});

test('short gaps and low savings are true no-ops', () => {
  const warm = fixture(23 * HOUR).session;
  assert.equal(pruneColdToolResults(warm, pruner, estimate, config), undefined);
  assert.equal(warm.events.length, 10);

  const small = fixture().session;
  assert.equal(pruneColdToolResults(small, pruner, estimate, { ...config, minSavedTokens: 1_000 }), undefined);
  assert.equal(small.events.length, 10);
});
