/**
 * Deterministic, model-free pruning for a conversation resumed after a long
 * idle gap. Only old tool-result bodies are rewritten; natural conversation,
 * tool calls, and a configurable number of recent completed turns stay exact.
 */
import type { ToolResultPruner } from '@deepseek-ai/dsh-compaction-tool-result-pruner';
import { freezeMessage, type ToolResultMessage } from '@deepseek-ai/dsh-llm';
import type { Session, SessionEvent } from '@deepseek-ai/dsh-session';
import type { ResolvedColdPruneConfig } from './config.js';

interface ColdTurn {
  readonly turn: number;
  readonly idleMs: number;
  readonly protectedTurns: ReadonlySet<number>;
}

interface PlannedReplacement {
  readonly event: Extract<SessionEvent, { type: 'tool/result' }>;
  readonly message: ToolResultMessage;
  readonly originalTokens: number;
  readonly replacementTokens: number;
  readonly charsRemoved: number;
}

export interface ColdPruneResult {
  readonly turn: number;
  readonly idleMs: number;
  readonly pruned: number;
  readonly charsRemoved: number;
  readonly tokensSaved: number;
}

/** Resolve the currently open turn and its gap from the previous completed turn. */
export function resolveColdTurn(
  events: readonly SessionEvent[],
  protectRecentTurns: number,
): ColdTurn | undefined {
  let startIndex = -1;
  for (let index = events.length - 1; index >= 0; index -= 1) {
    if (events[index]?.type === 'turn/start') {
      startIndex = index;
      break;
    }
  }
  if (startIndex < 0) return undefined;
  const start = events[startIndex];
  if (start?.type !== 'turn/start') return undefined;
  if (events.slice(startIndex + 1).some((event) => event.type === 'turn/end' && event.data.turn === start.data.turn)) {
    return undefined;
  }

  const completed: Array<Extract<SessionEvent, { type: 'turn/end' }>> = [];
  for (let index = 0; index < startIndex; index += 1) {
    const event = events[index];
    if (event?.type === 'turn/end') completed.push(event);
  }
  const previous = completed.at(-1);
  if (previous === undefined) return undefined;
  const protectedTurns = new Set(
    completed.slice(-protectRecentTurns).map((event) => event.data.turn),
  );
  return {
    turn: start.data.turn,
    idleMs: Math.max(0, start.time - previous.time),
    protectedTurns,
  };
}

/**
 * Plan and synchronously commit selected prune replacements. The token-savings
 * gate is evaluated before the first append, so a small cleanup is a true no-op.
 */
export function pruneColdToolResults(
  session: Session,
  pruner: Pick<ToolResultPruner, 'measureContent' | 'pruneContent'>,
  estimateMessage: (message: ToolResultMessage) => number,
  config: ResolvedColdPruneConfig,
): ColdPruneResult | undefined {
  if (!config.enabled) return undefined;
  const coldTurn = resolveColdTurn(session.events, config.protectRecentTurns);
  if (coldTurn === undefined || coldTurn.idleMs < config.idleMs) return undefined;

  const plan: PlannedReplacement[] = [];
  for (const seq of [...session.surface.nodes]) {
    const event = session.events[seq];
    if (event?.type !== 'tool/result' || coldTurn.protectedTurns.has(event.data.turn)) continue;
    const result = event.data.message.content[0];
    const content = pruner.pruneContent(result.content);
    if (content === null) continue;
    const message: ToolResultMessage = freezeMessage({
      ...event.data.message,
      content: [{ ...result, content }] as ToolResultMessage['content'],
    });
    const originalTokens = estimateMessage(event.data.message);
    const replacementTokens = estimateMessage(message);
    plan.push({
      event,
      message,
      originalTokens,
      replacementTokens,
      charsRemoved: pruner.measureContent(result.content) - pruner.measureContent(content),
    });
  }

  const tokensSaved = plan.reduce(
    (total, item) => total + Math.max(0, item.originalTokens - item.replacementTokens),
    0,
  );
  if (plan.length === 0 || tokensSaved < config.minSavedTokens) return undefined;

  let charsRemoved = 0;
  for (const item of plan) {
    const seq = item.event.seq;
    if (!session.surface.nodes.includes(seq)) {
      throw new Error(`cold tool-result prune: surface changed before replacing seq ${seq}`);
    }
    session.append('compaction/prune', {
      shadowedRange: { start: seq, end: seq },
      shadowedSeqs: [seq],
      shadowedTokenCount: item.originalTokens,
    });
    session.append('tool/result', {
      ...item.event.data,
      message: item.message,
    }, {
      surfaceOp: { op: 'replace', start: seq, end: seq },
      sourceEventSeqs: [seq],
    });
    charsRemoved += item.charsRemoved;
  }

  return {
    turn: coldTurn.turn,
    idleMs: coldTurn.idleMs,
    pruned: plan.length,
    charsRemoved,
    tokensSaved,
  };
}
