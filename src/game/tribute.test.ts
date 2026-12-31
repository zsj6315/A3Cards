import { describe, expect, it } from 'vitest';
import type { RoundResult, Seat } from './round';
import {
  applyTribute,
  isProtected,
  isReturnForbidden,
  makePickOrder,
  makePickSequence,
  planTribute,
} from './tribute';
import { buildHands, cards } from './testSupport';

const ALL: Seat[] = [0, 1, 2, 3];

function teamResult(places: Seat[]): RoundResult {
  return {
    places,
    solo: false,
    revealed: false,
    groups: [[0, 1], [2, 3]],
  };
}

function soloResult(
  soloSeat: Seat,
  soloPlace: number,
  revealed = false,
): RoundResult {
  const opponents = ALL.filter((seat) => seat !== soloSeat);
  const places = [
    ...opponents.slice(0, soloPlace - 1),
    soloSeat,
    ...opponents.slice(soloPlace - 1),
  ];
  return {
    places,
    solo: true,
    soloSeat,
    soloPlace,
    revealed,
    groups: [[soloSeat], opponents],
  };
}

describe('tribute plan', () => {
  it('2v2 1,2: both losers give 2 to the first-place team', () => {
    const plan = planTribute(teamResult([0, 1, 2, 3]));
    expect(plan).toMatchObject({ x: 2, poolSize: 4 });
    expect(plan?.givers).toEqual([2, 3]);
    expect(plan?.receivers).toEqual([0, 1]);
  });

  it('2v2 1,3: both losers give 1', () => {
    const plan = planTribute(teamResult([0, 2, 1, 3]));
    expect(plan).toMatchObject({ x: 1, poolSize: 2 });
  });

  it('2v2 1,4: no tribute', () => {
    expect(planTribute(teamResult([0, 2, 3, 1]))).toBeNull();
  });

  it('solo 1st/2nd: opponents give 2/1 each', () => {
    expect(planTribute(soloResult(0, 1))).toMatchObject({
      x: 2,
      poolSize: 6,
      givers: [1, 2, 3],
      receivers: [0],
    });
    expect(planTribute(soloResult(0, 2))).toMatchObject({
      x: 1,
      poolSize: 3,
    });
  });

  it('solo 3rd/4th: solo gives 3/6', () => {
    expect(planTribute(soloResult(0, 3))).toMatchObject({
      x: 3,
      poolSize: 3,
      givers: [0],
      receivers: [1, 2, 3],
    });
    expect(planTribute(soloResult(0, 4))).toMatchObject({
      x: 6,
      poolSize: 6,
    });
  });

  it('uses revealed values for the next tribute after a revealed solo', () => {
    expect(planTribute(soloResult(0, 1, true))).toMatchObject({ x: 3, revealed: true });
    expect(planTribute(soloResult(0, 2, true))).toMatchObject({ x: 2, revealed: true });
    expect(planTribute(soloResult(0, 3, true))).toMatchObject({ x: 6, revealed: true });
    expect(planTribute(soloResult(0, 4, true))).toMatchObject({ x: 9, revealed: true });
  });
});

describe('tribute application', () => {
  it('collects the largest non-identity cards and distributes 1 each', () => {
    const hands = buildHands([
      [],
      ['D-4'],
      ['S-A'],
      ['S-3'],
    ]);
    const app = applyTribute(hands, teamResult([0, 2, 1, 3]));

    expect(app).not.toBeNull();
    expect(app?.plan.x).toBe(1);
    expect(app?.given.get(2)).toHaveLength(1);
    expect(app?.given.get(3)).toHaveLength(1);
    expect(app?.given.get(2)?.every((card) => !isProtected(card))).toBe(true);
    expect(app?.given.get(3)?.every((card) => !isProtected(card))).toBe(true);

    expect(app?.received.get(0)).toHaveLength(1);
    expect(app?.received.get(1)).toHaveLength(1);
    expect(app?.hands[0]).toHaveLength(14);
    expect(app?.hands[1]).toHaveLength(14);
    expect(app?.hands[2]).toHaveLength(12);
    expect(app?.hands[3]).toHaveLength(12);
    expect(app?.hands.flat()).toHaveLength(52);
  });

  it('solo 1st: each opponent gives 2, so the solo receives 6', () => {
    const hands = buildHands([
      ['S-A', 'S-3'],
      [],
      [],
      [],
    ]);
    const app = applyTribute(hands, soloResult(0, 1));

    expect(app?.plan.x).toBe(2);
    expect(app?.given.get(1)).toHaveLength(2);
    expect(app?.given.get(2)).toHaveLength(2);
    expect(app?.given.get(3)).toHaveLength(2);
    expect(app?.received.get(0)).toHaveLength(6);
    expect(app?.hands[0]).toHaveLength(19);
    expect(app?.hands[1]).toHaveLength(11);
    expect(app?.hands[2]).toHaveLength(11);
    expect(app?.hands[3]).toHaveLength(11);
  });

  it('solo 3rd: gives 3, each opponent gets 1', () => {
    const hands = buildHands([
      ['S-A', 'S-3'],
      [],
      [],
      [],
    ]);
    const app = applyTribute(hands, soloResult(0, 3));

    expect(app?.plan.x).toBe(3);
    expect(app?.given.get(0)).toHaveLength(3);
    expect(app?.given.get(0)?.every((card) => !isProtected(card))).toBe(true);
    expect(app?.received.get(1)).toHaveLength(1);
    expect(app?.received.get(2)).toHaveLength(1);
    expect(app?.received.get(3)).toHaveLength(1);
    expect(app?.hands[0]).toHaveLength(10);
    expect(app?.hands.flat()).toHaveLength(52);
  });

  it('solo 4th: gives 6, each opponent gets 2', () => {
    const hands = buildHands([
      ['S-A', 'S-3'],
      [],
      [],
      [],
    ]);
    const app = applyTribute(hands, soloResult(0, 4));

    expect(app?.plan.x).toBe(6);
    expect(app?.given.get(0)).toHaveLength(6);
    expect(app?.received.get(1)).toHaveLength(2);
    expect(app?.received.get(2)).toHaveLength(2);
    expect(app?.received.get(3)).toHaveLength(2);
    expect(app?.hands[0]).toHaveLength(7);
    expect(app?.hands.flat()).toHaveLength(52);
  });

  it('revealed solo 4th: gives 9, each opponent gets 3', () => {
    const hands = buildHands([
      ['S-A', 'S-3'],
      [],
      [],
      [],
    ]);
    const app = applyTribute(hands, soloResult(0, 4, true));

    expect(app?.plan.x).toBe(9);
    expect(app?.given.get(0)).toHaveLength(9);
    expect(app?.received.get(1)).toHaveLength(3);
    expect(app?.received.get(2)).toHaveLength(3);
    expect(app?.received.get(3)).toHaveLength(3);
    expect(app?.hands[0]).toHaveLength(4);
    expect(app?.hands.flat()).toHaveLength(52);
  });

  it('a revealed solo uses revealed values for the next tribute', () => {
    const hands = buildHands([
      ['S-A', 'S-3'],
      [],
      [],
      [],
    ]);
    const app = applyTribute(hands, soloResult(0, 1, true));

    expect(app?.plan.x).toBe(3);
    expect(app?.given.get(1)).toHaveLength(3);
    expect(app?.given.get(2)).toHaveLength(3);
    expect(app?.given.get(3)).toHaveLength(3);
    expect(app?.received.get(0)).toHaveLength(9);
    expect(app?.hands[0]).toHaveLength(22);
    expect(app?.hands[1]).toHaveLength(10);
    expect(app?.hands[2]).toHaveLength(10);
    expect(app?.hands[3]).toHaveLength(10);
  });
});

describe('return order', () => {
  it('sorts givers by their largest tribute card, descending', () => {
    const given = new Map<Seat, ReturnType<typeof cards>>([
      [2, cards('S-K')],
      [3, cards('S-A')],
    ]);
    const { order, counts } = makePickOrder(given);
    expect(order).toEqual([3, 2]);
    expect(counts.get(2)).toBe(1);
    expect(makePickSequence(order, counts)).toEqual([3, 2]);
  });

  it('gives each loser back the number they gave', () => {
    const given = new Map<Seat, ReturnType<typeof cards>>([
      [2, cards('S-K', 'H-5')],
      [3, cards('S-A')],
    ]);
    const { order, counts } = makePickOrder(given);
    expect(order).toEqual([3, 2]);
    expect(makePickSequence(order, counts)).toEqual([3, 2, 2]);
  });

  it('forbids ♦4, ♠A and ♠3 as returns', () => {
    expect(isReturnForbidden(cards('D-4')[0])).toBe(true);
    expect(isReturnForbidden(cards('S-A')[0])).toBe(true);
    expect(isReturnForbidden(cards('S-3')[0])).toBe(true);
    expect(isReturnForbidden(cards('C-4')[0])).toBe(false);
    expect(isReturnForbidden(cards('H-A')[0])).toBe(false);
  });
});



