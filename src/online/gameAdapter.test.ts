import { describe, expect, it } from 'vitest';
import type { Card, Combo } from '../game';
import { toGameState } from './gameAdapter';
import type { GameView, PlayerView, RoundView } from './types';

const spadeAce: Card = { id: 'SA', rank: 'A', suit: 'S' };
const singleAce: Combo = {
  kind: 'single',
  cards: [spadeAce],
  size: 1,
  rep: spadeAce,
  classRank: 0,
};

function players(): PlayerView[] {
  return ([0, 1, 2, 3] as const).map((seat): PlayerView => ({
    seat,
    name: `座位 ${seat + 1}`,
    handCount: 13,
    showHand: null,
    finished: false,
    place: null,
    score: 0,
    isAI: false,
    connected: true,
    isYou: seat === 0,
    identity: { label: '?', tone: 'unknown', revealed: false },
  }));
}

function round(overrides: Partial<RoundView> = {}): RoundView {
  return {
    turn: 0,
    phase: 'playing',
    firstPlayMade: false,
    revealedSolo: false,
    revealedSoloSeat: null,
    historyLength: 0,
    history: [],
    finishOrder: [],
    trick: { leader: 0, lastPlayer: null, passes: 0, lastPlay: null },
    result: null,
    ...overrides,
  };
}

function view(overrides: Partial<GameView> = {}): GameView {
  return {
    roomCode: 'ABCDEF',
    roomStatus: 'playing',
    phase: 'playing',
    target: 15,
    scores: [0, 0, 0, 0],
    roundNumber: 1,
    viewerSeat: 0,
    actor: 0,
    hand: [],
    players: players(),
    round: round(),
    inter: null,
    deadline: null,
    lastPass: null,
    lastPick: null,
    returnInfo: null,
    pickHoldUntil: null,
    tribute: null,
    nextRound: null,
    setup: null,
    canReveal: false,
    standings: null,
    ...overrides,
  };
}

describe('toGameState', () => {
  it('保留已出牌历史，供在线提示 AI 推断身份', () => {
    const state = toGameState(view({
      round: round({
        history: [{ player: 1, cards: [spadeAce], combo: singleAce }],
        historyLength: 1,
      }),
    }));

    expect(state.round?.history).toEqual([
      { player: 1, cards: [spadeAce], combo: singleAce },
    ]);
  });

  it('公布独食后恢复独食座位，供在线提示 AI 使用', () => {
    const state = toGameState(view({
      round: round({ revealedSolo: true, revealedSoloSeat: 2 }),
    }));

    expect(state.round?.teams).toMatchObject({ solo: true, soloSeat: 2 });
  });
});
