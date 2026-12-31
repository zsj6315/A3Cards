import { compareCardsFull, sortByFullOrder, type Card } from './cards';
import type { RoundResult, Seat } from './round';

export interface TributePlan {
  readonly givers: Seat[];
  readonly receivers: Seat[];
  /** 每名输家给出的张数（公布后的值）。 */
  readonly x: number;
  readonly baseX: number;
  readonly revealedX: number;
  readonly revealed: boolean;
  readonly poolSize: number;
}

/** 只认主动公布；局中打出 ♠A/♠3 不算。 */
export function planTribute(result: RoundResult): TributePlan | null {
  const { places } = result;

  if (result.solo && result.soloSeat !== undefined && result.soloPlace !== undefined) {
    const solo = result.soloSeat;
    const opponents = places.filter((seat) => seat !== solo);
    const base = [2, 1, 3, 6][result.soloPlace - 1];
    const revealed = [3, 2, 6, 9][result.soloPlace - 1];
    if (base === undefined || revealed === undefined) return null;

    const x = result.revealed ? revealed : base;
    const soloWins = result.soloPlace === 1 || result.soloPlace === 2;
    const givers = soloWins ? opponents : [solo];
    const receivers = soloWins ? [solo] : opponents;

    return {
      givers,
      receivers,
      x,
      baseX: base,
      revealedX: revealed,
      revealed: result.revealed,
      poolSize: givers.length * x,
    };
  }

  const firstSeat = places[0];
  const firstGroup = result.groups.find((group) => group.includes(firstSeat));
  const otherGroup = result.groups.find((group) => group !== firstGroup);
  if (!firstGroup || !otherGroup) return null;

  const firstPlaces = firstGroup
    .map((seat) => places.indexOf(seat) + 1)
    .sort((a, b) => a - b);
  const key = firstPlaces.join(',');
  const x = key === '1,2' ? 2 : key === '1,3' ? 1 : 0;
  if (x === 0) return null;

  return {
    givers: [...otherGroup],
    receivers: [...firstGroup],
    x,
    baseX: x,
    revealedX: x,
    revealed: false,
    poolSize: otherGroup.length * x,
  };
}

export function isProtected(card: Card): boolean {
  return (
    (card.rank === 'A' && card.suit === 'S')
    || (card.rank === '3' && card.suit === 'S')
  );
}

export function isReturnForbidden(card: Card): boolean {
  return isProtected(card) || (card.rank === '4' && card.suit === 'D');
}

export interface CollectedTribute {
  readonly hands: Card[][];
  readonly given: Map<Seat, Card[]>;
  readonly pool: Card[];
}

export function collectTribute(
  hands: readonly (readonly Card[])[],
  plan: TributePlan,
): CollectedTribute {
  const nextHands = hands.map((hand) => [...hand]);
  const given = new Map<Seat, Card[]>();
  const pool: Card[] = [];

  for (const giver of plan.givers) {
    const eligible = nextHands[giver]
      .filter((card) => !isProtected(card))
      .sort(compareCardsFull)
      .reverse();
    const taken = eligible.slice(0, plan.x);
    const takenIds = new Set(taken.map((card) => card.id));
    nextHands[giver] = nextHands[giver].filter((card) => !takenIds.has(card.id));
    given.set(giver, taken);
    pool.push(...taken);
  }

  return { hands: nextHands, given, pool };
}

export interface DistributedTribute {
  readonly hands: Card[][];
  readonly received: Map<Seat, Card[]>;
}

export function distributeTribute(
  hands: readonly (readonly Card[])[],
  pool: readonly Card[],
  plan: TributePlan,
  result: RoundResult,
): DistributedTribute {
  const nextHands = hands.map((hand) => [...hand]);
  const remaining = sortByFullOrder(pool);
  const receivers = [...plan.receivers].sort(
    (a, b) => result.places.indexOf(a) - result.places.indexOf(b),
  );
  const received = new Map<Seat, Card[]>(
    receivers.map((seat) => [seat, []]),
  );

  const soloGiver = result.solo
    && result.soloSeat !== undefined
    && plan.givers.length === 1
    && plan.givers[0] === result.soloSeat
    && receivers.length === 3;
  if (soloGiver && remaining.length % receivers.length === 0) {
    const share = remaining.length / receivers.length;
    for (const receiver of receivers) {
      const taken: Card[] = [];
      for (let i = 0; i < share; i += 1) {
        taken.push((i % 2 === 0 ? remaining.pop() : remaining.shift()) as Card);
      }
      nextHands[receiver].push(...taken);
      received.get(receiver)?.push(...taken);
    }
    return { hands: nextHands, received };
  }

  const quota = plan.x >= 2 ? 2 : 1;
  let index = 0;

  while (remaining.length > 0 && receivers.length > 0) {
    const receiver = receivers[index % receivers.length];
    const taken: Card[] = [];
    if (quota === 2 && remaining.length >= 2) {
      taken.push(remaining.shift() as Card);
      taken.push(remaining.pop() as Card);
    } else {
      taken.push(remaining.pop() as Card);
    }
    nextHands[receiver].push(...taken);
    received.get(receiver)?.push(...taken);
    index += 1;
  }

  return { hands: nextHands, received };
}

export interface TributeApplication {
  readonly plan: TributePlan;
  readonly hands: Card[][];
  readonly given: Map<Seat, Card[]>;
  readonly received: Map<Seat, Card[]>;
}

export function applyTribute(
  hands: readonly (readonly Card[])[],
  result: RoundResult,
): TributeApplication | null {
  const plan = planTribute(result);
  if (!plan || plan.x === 0) return null;

  const collected = collectTribute(hands, plan);
  const distributed = distributeTribute(
    collected.hands,
    collected.pool,
    plan,
    result,
  );

  return {
    plan,
    hands: distributed.hands,
    given: collected.given,
    received: distributed.received,
  };
}

/** 回牌顺序：按各自贡牌中最大的一张降序。 */
export function makePickOrder(
  given: ReadonlyMap<Seat, readonly Card[]>,
): { order: Seat[]; counts: Map<Seat, number> } {
  const entries = [...given.entries()].map(([seat, cards]) => {
    const max = cards.length === 0
      ? null
      : cards.reduce((best, card) => (
          compareCardsFull(card, best) >= 0 ? card : best
        ));
    return { seat, count: cards.length, max };
  });

  entries.sort((a, b) => {
    if (a.max === null && b.max === null) return a.seat - b.seat;
    if (a.max === null) return 1;
    if (b.max === null) return -1;
    return compareCardsFull(b.max, a.max) || a.seat - b.seat;
  });

  return {
    order: entries.map((entry) => entry.seat),
    counts: new Map(entries.map((entry) => [entry.seat, entry.count])),
  };
}

/** 每轮按顺序各选一张，直到各自拿回自己给出的数量。 */
export function makePickSequence(
  order: readonly Seat[],
  counts: ReadonlyMap<Seat, number>,
): Seat[] {
  const max = Math.max(0, ...[...counts.values()]);
  const sequence: Seat[] = [];
  for (let round = 0; round < max; round += 1) {
    for (const seat of order) {
      if ((counts.get(seat) ?? 0) > round) sequence.push(seat);
    }
  }
  return sequence;
}



