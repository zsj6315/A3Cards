import { canFollow, classify } from './combos';
import type { RoundState, Seat } from './round';

function combinations<T>(items: readonly T[], size: number): T[][] {
  if (size === 0) return [[]];
  if (items.length < size) return [];
  const [first, ...rest] = items;
  return [
    ...combinations(rest, size - 1).map((combo) => [first, ...combo]),
    ...combinations(rest, size),
  ];
}

/**
 * 纯规则判断：当前玩家是否有合法出牌。
 * 不包含任何 AI 策略，不关心“是否应该过牌”。
 */
export function hasLegalPlay(state: RoundState, seat: Seat): boolean {
  if (state.phase !== 'playing' || state.turn !== seat) return false;
  const hand = state.players[seat].hand;
  if (hand.length === 0) return false;

  if (!state.firstPlayMade) {
    return hand.some((card) => card.rank === '4' && card.suit === 'D');
  }

  const last = state.trick.lastPlay;
  if (!last) return true;
  if (last.combo.size > hand.length) return false;

  for (const cards of combinations(hand, last.combo.size)) {
    const combo = classify(cards);
    if (combo && canFollow(last.combo, combo)) return true;
  }
  return false;
}
