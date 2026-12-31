import {
  RANK_VALUE,
  SUIT_VALUE,
  type Card as GameCard,
  type ComboKind,
  type GameState,
  type Seat,
} from '../game';

export const SUIT_SYMBOL: Record<GameCard['suit'], '♠' | '♥' | '♦' | '♣'> = {
  S: '♠',
  H: '♥',
  D: '♦',
  C: '♣',
};

export const PLAYER_NAMES = ['你', '电脑 A', '电脑 B', '电脑 C'] as const;
export const HUMAN_SEAT: Seat = 0;
export const PRACTICE_TARGETS = [5, 15, 20, 25, 30] as const;
export const RESULT_DELAY_MS = 3000;
export const POSITIONS = ['bottom', 'right', 'top', 'left'] as const;

export type Position = typeof POSITIONS[number];
export type SortMode = 'rank' | 'suit';
export type HintState = 'empty' | 'ok' | 'bad';

export const PHASE_LABEL: Record<GameState['phase'], string> = {
  lobby: '准备开始',
  returning: '回牌',
  picking: '选回牌',
  playing: '出牌',
  roundOver: '本局结束',
  matchOver: '长局结束',
};

export const KIND_LABEL: Record<ComboKind, string> = {
  single: '单牌',
  pair: '一对',
  triple: '三张',
  straight: '顺子',
  flush: '同花',
  'full-house': '一铺',
  bomb: '炸弹',
  'straight-flush': '同花顺',
};

export function playerName(seat: Seat): string {
  return PLAYER_NAMES[seat];
}

export function randomSeed(): number {
  return Math.floor(Math.random() * 0x7fffffff);
}

/** 视角固定：座位 0 永远在下方。 */
export function seatPosition(seat: Seat): Position {
  return POSITIONS[seat];
}

export function currentActor(state: GameState): Seat | null {
  if (state.phase === 'playing') return state.round?.turn ?? null;
  if (state.phase === 'returning' && state.inter) {
    const entry = Object.entries(state.inter.pendingReturn)
      .find(([, count]) => count > 0);
    return entry ? (Number(entry[0]) as Seat) : null;
  }
  if (state.phase === 'picking' && state.inter) {
    return state.inter.pickSequence[state.inter.pickIndex] ?? null;
  }
  return null;
}

export function sortHand(hand: readonly GameCard[], mode: SortMode): GameCard[] {
  return [...hand].sort((a, b) => {
    if (mode === 'suit') {
      const suitDiff = SUIT_VALUE[b.suit] - SUIT_VALUE[a.suit];
      if (suitDiff !== 0) return suitDiff;
      return RANK_VALUE[b.rank] - RANK_VALUE[a.rank];
    }
    const rankDiff = RANK_VALUE[b.rank] - RANK_VALUE[a.rank];
    if (rankDiff !== 0) return rankDiff;
    return SUIT_VALUE[b.suit] - SUIT_VALUE[a.suit];
  });
}

function isIdentityCard(card: GameCard): boolean {
  return (
    (card.rank === 'A' && card.suit === 'S')
    || (card.rank === '3' && card.suit === 'S')
  );
}

function identityName(card: GameCard): string {
  return card.rank === 'A' ? '♠A' : '♠3';
}

/**
 * 只标注 ♠A / ♠3 的拥有者，具体到哪一张。
 * 自己的牌始终可见；电脑的牌只在被打出后显示；独食只显示已经打出的身份牌。
 */
export type IdentityTone =
  | 'own'
  | 'enemy'
  | 'solo-revealed'
  | 'solo-hidden'
  | 'unknown';

export interface IdentityView {
  readonly label: string;
  readonly tone: IdentityTone;
  readonly revealed: boolean;
}

export function identityView(game: GameState, seat: Seat): IdentityView {
  const round = game.round;
  if (!round) return { label: '?', tone: 'unknown', revealed: false };

  const cards = identityCards(game, seat, false);
  const seatGroup = round.teams.groups.find((group) => group.includes(seat))
    ?? [seat];
  const own = seatGroup.includes(HUMAN_SEAT);
  const knownSeats = new Map<string, Seat>();

  for (const card of round.players[HUMAN_SEAT].hand) {
    if (isIdentityCard(card)) knownSeats.set(card.id, HUMAN_SEAT);
  }
  for (const play of round.history) {
    for (const card of play.cards) {
      if (isIdentityCard(card)) knownSeats.set(card.id, play.player);
    }
  }

  const knownCount = knownSeats.size;
  const seatHasCard = [...knownSeats.values()].includes(seat);
  const soloSeat = round.teams.solo ? round.teams.soloSeat : undefined;
  const soloCards = soloSeat === undefined
    ? 0
    : [...knownSeats.values()].filter((holder) => holder === soloSeat).length;
  const soloSeatKnown = soloSeat !== undefined && (
    soloSeat === HUMAN_SEAT
    || round.revealedSolo
    || soloCards >= 2
  );
  const isSolo = soloSeat === seat;

  if (isSolo && soloSeatKnown) {
    return {
      label: '独',
      tone: round.revealedSolo ? 'solo-revealed' : 'solo-hidden',
      revealed: round.revealedSolo,
    };
  }

  const teamKnown = seat === HUMAN_SEAT
    || seatHasCard
    || soloSeatKnown
    || knownCount >= 2
    || Boolean(round.players[seat].finished);

  if (!teamKnown) {
    return { label: '?', tone: 'unknown', revealed: false };
  }

  const label = cards ?? '无';
  return {
    label,
    tone: own ? 'own' : 'enemy',
    revealed: false,
  };
}
export function identityCards(
  game: GameState,
  seat: Seat,
  showAll: boolean,
): string | null {
  const round = game.round;
  if (!round) return null;

  const isSolo = round.teams.solo && round.teams.soloSeat === seat;
  const own = (seat === HUMAN_SEAT || showAll) && !isSolo;
  const seen = new Set<string>();

  if (own) {
    for (const card of round.players[seat].hand) {
      if (isIdentityCard(card)) seen.add(identityName(card));
    }
  }

  for (const play of round.history) {
    if (play.player !== seat) continue;
    for (const card of play.cards) {
      if (isIdentityCard(card)) seen.add(identityName(card));
    }
  }


  return seen.size > 0 ? [...seen].sort().join(' + ') : null;
}








